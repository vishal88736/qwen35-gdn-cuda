"""Backbone-only fused GDN prefill scan + GatedRMSNorm + H_128 + INT8 g128 epilogue.

Leaves Part 1 standalone `gdn_prefill.py` untouched. Uses BT=16, BV=64 (2 sequential
64-col halves per head CTA) so smem stays at 33.6 KB (2 CTAs/SM on sm_89) and uses the
Sylvester Hadamard decomposition [y0, y1] @ H_128 = [(y0@H_64)+(y1@H_64), (y0@H_64)-(y1@H_64)].
"""
import ctypes
import torch
import triton
import triton.language as tl

from gdnbench.cuda import ptr, stream
from gdn_prefill import _gdn_kkt_kernel, _get_num_sms, _solve_lib


def make_h64_sign_bf16(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Exact +-1 Sylvester Hadamard matrix H_64 (8 KB in bf16; 1/sqrt(128) folded into scale)."""
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    for _ in range(6):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h.to(dtype).contiguous()


def should_use_fused_gdn_q8(B: int, T: int, device: torch.device) -> bool:
    return T >= 512 or (T >= 64 and (B * 16 >= _get_num_sms(device) * 2))


@triton.jit
def _gdn_scan_gated_q8_bt16_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    packed_ptr, norm_w_ptr, h64_ptr,
    oq_ptr, osc_ptr, S_out_ptr,
    T, NT,
    stride_qkv_b, stride_qkv_t,
    stride_pk_b, stride_pk_t,
    stride_oq_b, stride_oq_t,
    stride_os_b, stride_os_t,
    z_off: tl.constexpr,
    eps,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // H
    h = bh - b * H

    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v0 = tl.arange(0, BV)
    offs_v1 = BV + tl.arange(0, BV)
    lower = t_idx[:, None] >= t_idx[None, :]
    INV_SQRT_D: tl.constexpr = 0.08838834764831845

    q_base = b * stride_qkv_b + h * D
    k_base = q_base + H * D
    v0_base = q_base + 2 * H * D + offs_v0[None, :]
    v1_base = q_base + 2 * H * D + offs_v1[None, :]
    z0_base = b * stride_pk_b + z_off + h * D + offs_v0[None, :]
    z1_base = b * stride_pk_b + z_off + h * D + offs_v1[None, :]
    oq0_base = b * stride_oq_b + h * D + offs_v0[None, :]
    oq1_base = b * stride_oq_b + h * D + offs_v1[None, :]
    os_base = b * stride_os_b + h

    w0 = tl.load(norm_w_ptr + offs_v0)
    w1 = tl.load(norm_w_ptr + offs_v1)
    h64 = tl.load(h64_ptr + offs_v0[:, None] * BV + offs_v0[None, :])

    S0 = tl.zeros([D, BV], dtype=tl.float32)
    S1 = tl.zeros([D, BV], dtype=tl.float32)

    for cid_t in range(0, NT):
        cid = bh * NT + cid_t
        offs_t = cid_t * BT + t_idx
        mask_t = offs_t < T
        row_t = offs_t[:, None] * stride_qkv_t
        row_pk = offs_t[:, None] * stride_pk_t

        gc = tl.load(gc_ptr + cid * BT + t_idx)
        beta = tl.load(beta_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])

        e_gc = tl.math.exp2(gc)
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)
        beta_bf = beta.to(tl.bfloat16)
        e_gc_bf = e_gc.to(tl.bfloat16)

        kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)

        S0_bf = S0.to(tl.bfloat16)
        v0 = tl.load(qkv_ptr + v0_base + row_t, mask=mask_t[:, None], other=0.0)
        u0 = tl.dot(M, v0 * beta_bf[:, None], out_dtype=tl.float32)
        vn0_bf = (u0 - tl.dot(w, S0_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        S1_bf = S1.to(tl.bfloat16)
        v1 = tl.load(qkv_ptr + v1_base + row_t, mask=mask_t[:, None], other=0.0)
        u1 = tl.dot(M, v1 * beta_bf[:, None], out_dtype=tl.float32)
        vn1_bf = (u1 - tl.dot(w, S1_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)
        qk = tl.dot(q_bf, tl.trans(k_bf), out_dtype=tl.float32)
        diff = tl.where(lower, gc[:, None] - gc[None, :], -float("inf"))
        attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)
        qd = q_bf * e_gc_bf[:, None]

        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])
        S0 = tl.dot(kd_t, vn0_bf, acc=S0 * cd, out_dtype=tl.float32)
        S1 = tl.dot(kd_t, vn1_bf, acc=S1 * cd, out_dtype=tl.float32)

        o0 = tl.dot(qd, S0_bf, out_dtype=tl.float32)
        o0f = tl.dot(attn, vn0_bf, acc=o0, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
        o1 = tl.dot(qd, S1_bf, out_dtype=tl.float32)
        o1f = tl.dot(attn, vn1_bf, acc=o1, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)

        ss = tl.sum(o0f * o0f + o1f * o1f, axis=1, keep_dims=True)
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)

        z0 = tl.load(packed_ptr + z0_base + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
        y0 = o0f * inv_rms * w0[None, :] * (z0 * tl.sigmoid(z0))
        z1 = tl.load(packed_ptr + z1_base + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
        y1 = o1f * inv_rms * w1[None, :] * (z1 * tl.sigmoid(z1))

        t0 = tl.dot(y0.to(tl.bfloat16), h64, out_dtype=tl.float32)
        t1 = tl.dot(y1.to(tl.bfloat16), h64, out_dtype=tl.float32)
        r0 = t0 + t1
        r1 = t0 - t1

        amax = tl.maximum(tl.max(tl.maximum(tl.abs(r0), tl.abs(r1)), axis=1), 1e-12)
        sc = amax * (INV_SQRT_D / 127.0)
        inv_sc = (127.0 / amax)[:, None]
        q0 = tl.clamp(tl.extra.cuda.libdevice.rint(r0 * inv_sc), -127.0, 127.0).to(tl.int8)
        q1 = tl.clamp(tl.extra.cuda.libdevice.rint(r1 * inv_sc), -127.0, 127.0).to(tl.int8)

        tl.store(oq_ptr + oq0_base + offs_t[:, None] * stride_oq_t, q0, mask=mask_t[:, None])
        tl.store(oq_ptr + oq1_base + offs_t[:, None] * stride_oq_t, q1, mask=mask_t[:, None])
        tl.store(osc_ptr + os_base + offs_t * stride_os_t, sc, mask=mask_t)

    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v0[None, :], S0.to(S_out_ptr.dtype.element_ty))
    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v1[None, :], S1.to(S_out_ptr.dtype.element_ty))


def gdn_prefill_fused_gated_q8(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    gdn_packed: torch.Tensor,
    norm_w: torch.Tensor,
    h64_sign_bf: torch.Tensor,
    out_q: torch.Tensor,
    out_sc: torch.Tensor,
    S_out: torch.Tensor,
    z_off: int,
    eps: float,
) -> None:
    """Fused GDN prefill -> GatedRMSNorm -> H_128 -> INT8 g128 (zero [B,T,2048] BF16 round-trip)."""
    B, T, _ = qkv.shape
    H = 16
    D = 128
    # When B*H <= num_sms (1 CTA/SM regardless), BT=32 w8 s3 (93.3 KB smem, 4 spills)
    # cuts sequential chunk steps in half and beats BT=16 w4 s2 by ~1.20x on B=1,T=4096.
    if B * H <= _get_num_sms(qkv.device):
        BT, kkt_nw, scan_nw, scan_ns = 32, 2, 8, 3
    else:
        BT, kkt_nw, scan_nw, scan_ns = 16, 1, 4, 2
    NT = triton.cdiv(T, BT)
    n_chunks = B * H * NT

    A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)

    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt_bias,
        A, gc, beta,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        a.stride(0), a.stride(1),
        H=H, D=D, BT=BT,
        num_warps=kkt_nw, num_stages=2,
    )

    if BT == 32:
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_32_bf16_launch failed with CUDA error {err}")
    else:
        err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_16_bf16_launch failed with CUDA error {err}")

    pk_stride_t = gdn_packed.stride(0)
    oq_stride_t = out_q.stride(0)
    os_stride_t = out_sc.stride(0)
    _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
        qkv, A, gc, beta,
        gdn_packed, norm_w, h64_sign_bf,
        out_q, out_sc, S_out,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        T * pk_stride_t, pk_stride_t,
        T * oq_stride_t, oq_stride_t,
        T * os_stride_t, os_stride_t,
        z_off=z_off, eps=eps,
        H=H, D=D, BT=BT, BV=64,
        num_warps=scan_nw, num_stages=scan_ns,
    )
