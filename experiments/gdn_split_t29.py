"""2-pass exact associative Split-T GDN prefill -> GatedRMSNorm -> H_128 -> INT8 g128.

Eliminates low-SM occupancy on B=1, T=4096 (16 CTAs on 20-SM RTX 4050 / 58-SM L4).
- Pass 1: column-split (P * B * H, 2) computes exact per-segment affine map
    S_end[:, j] = A_p @ S_in[:, j] + B_p[:, j]
  with identical [128, 64]x2 register footprint to the 1-pass kernel (zero spills).
- Pass 1.5: tiny sequential scan over P segments (P <= 8) computes exact S_seg[p] and S_out.
- Pass 2: (P * B * H,) runs fused scan + GatedRMSNorm + H_64 + INT8 g128 from S_seg[p].
"""
import ctypes
import torch
import triton
import triton.language as tl

from gdnbench.cuda import ptr, stream
from gdn_prefill import _gdn_kkt_kernel, _get_num_sms, _solve_lib


def choose_split_p(B: int, T: int, device: torch.device) -> int:
    if T < 1024:
        return 1
    sms = _get_num_sms(device)
    # Only split when B * H < sms * 2 (2 CTAs/SM target).
    if B * 16 >= sms * 2:
        return 1
    # Target ~4 * sms CTAs in Pass 2 (and 2x in Pass 1).
    p = 1
    while p < 8 and B * 16 * p < sms * 2 and (T // (p * 2)) >= 512:
        p *= 2
    return p


@triton.jit
def _gdn_splitt_pass1_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    A_seg_ptr, B_seg_ptr,
    T, NT, SEG_CHUNKS, P,
    stride_qkv_b, stride_qkv_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    pbh = tl.program_id(0)
    col_tile = tl.program_id(1)
    bh = pbh // P
    seg = pbh - bh * P
    b = bh // H
    h = bh - b * H

    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_c = col_tile * BV + tl.arange(0, BV)

    c_start = seg * SEG_CHUNKS
    c_end = tl.minimum(c_start + SEG_CHUNKS, NT)

    k_base = b * stride_qkv_b + H * D + h * D
    v_base = b * stride_qkv_b + 2 * H * D + h * D + offs_c[None, :]

    # Segment 0 only needs B_seg (since S_in[0] == 0), skip A_seg math completely!
    need_a = seg > 0
    A_p = tl.where(offs_d[:, None] == offs_c[None, :], 1.0, 0.0).to(tl.float32)
    B_p = tl.zeros([D, BV], dtype=tl.float32)

    for cid_t in range(c_start, c_end):
        cid = bh * NT + cid_t
        offs_t = cid_t * BT + t_idx
        mask_t = offs_t < T
        row_t = offs_t[:, None] * stride_qkv_t

        gc = tl.load(gc_ptr + cid * BT + t_idx)
        beta = tl.load(beta_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])

        e_gc = tl.math.exp2(gc)
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)
        beta_bf = beta.to(tl.bfloat16)

        kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)
        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])

        v = tl.load(qkv_ptr + v_base + row_t, mask=mask_t[:, None], other=0.0)
        u = tl.dot(M, v * beta_bf[:, None], out_dtype=tl.float32)
        vn_bf = (u - tl.dot(w, B_p.to(tl.bfloat16), out_dtype=tl.float32)).to(tl.bfloat16)
        B_p = tl.dot(kd_t, vn_bf, acc=B_p * cd, out_dtype=tl.float32)

        if need_a:
            wa_bf = (-tl.dot(w, A_p.to(tl.bfloat16), out_dtype=tl.float32)).to(tl.bfloat16)
            A_p = tl.dot(kd_t, wa_bf, acc=A_p * cd, out_dtype=tl.float32)

    out_off = pbh * (D * D) + offs_d[:, None] * D + offs_c[None, :]
    tl.store(B_seg_ptr + out_off, B_p)
    if need_a:
        tl.store(A_seg_ptr + out_off, A_p)


@triton.jit
def _gdn_splitt_pass2_gated_q8_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    packed_ptr, norm_w_ptr, h64_ptr,
    S_seg_ptr, oq_ptr, osc_ptr,
    T, NT, SEG_CHUNKS, P,
    stride_qkv_b, stride_qkv_t,
    stride_pk_b, stride_pk_t,
    stride_oq_b, stride_oq_t,
    stride_os_b, stride_os_t,
    z_off: tl.constexpr,
    eps,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    pbh = tl.program_id(0)
    bh = pbh // P
    seg = pbh - bh * P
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

    if seg == 0:
        S0 = tl.zeros([D, BV], dtype=tl.float32)
        S1 = tl.zeros([D, BV], dtype=tl.float32)
    else:
        sb = S_seg_ptr + pbh * (D * D)
        S0 = tl.load(sb + offs_d[:, None] * D + offs_v0[None, :])
        S1 = tl.load(sb + offs_d[:, None] * D + offs_v1[None, :])

    c_start = seg * SEG_CHUNKS
    c_end = tl.minimum(c_start + SEG_CHUNKS, NT)

    for cid_t in range(c_start, c_end):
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


def gdn_prefill_splitt_gated_q8(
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
    P: int = 4,
) -> None:
    B, T, _ = qkv.shape
    H, D, BT = 16, 128, 16
    NT = triton.cdiv(T, BT)
    n_chunks = B * H * NT
    seg_chunks = triton.cdiv(NT, P)

    A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)

    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt_bias, A, gc, beta, T, NT,
        qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
        H=H, D=D, BT=BT, num_warps=1, num_stages=2,
    )
    err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
    if err != 0:
        raise RuntimeError(f"solve_tril_16_bf16_launch failed: {err}")

    BH = B * H
    A_seg = torch.empty((BH, P, D, D), device=qkv.device, dtype=torch.float32)
    B_seg = torch.empty((BH, P, D, D), device=qkv.device, dtype=torch.float32)
    _gdn_splitt_pass1_kernel[(BH * P, 2)](
        qkv, A, gc, beta, A_seg, B_seg, T, NT, seg_chunks, P,
        qkv.stride(0), qkv.stride(1), H=H, D=D, BT=BT, BV=64, num_warps=4, num_stages=2,
    )

    # Pass 1.5: tiny sequential affine state scan over P segments (all BH heads in parallel).
    S_seg = torch.empty((BH, P, D, D), device=qkv.device, dtype=torch.float32)
    S_cur = B_seg[:, 0]
    if P > 1:
        S_seg[:, 1].copy_(S_cur)
    for seg in range(1, P - 1):
        S_cur = torch.bmm(A_seg[:, seg], S_cur) + B_seg[:, seg]
        S_seg[:, seg + 1].copy_(S_cur)
    if P > 1:
        S_final = torch.bmm(A_seg[:, P - 1], S_cur) + B_seg[:, P - 1]
    else:
        S_final = S_cur
    S_out.view(BH, D, D).copy_(S_final.to(S_out.dtype))

    pk_stride_t = gdn_packed.stride(0)
    oq_stride_t = out_q.stride(0)
    os_stride_t = out_sc.stride(0)
    _gdn_splitt_pass2_gated_q8_kernel[(BH * P,)](
        qkv, A, gc, beta, gdn_packed, norm_w, h64_sign_bf, S_seg, out_q, out_sc,
        T, NT, seg_chunks, P,
        qkv.stride(0), qkv.stride(1),
        T * pk_stride_t, pk_stride_t,
        T * oq_stride_t, oq_stride_t,
        T * os_stride_t, os_stride_t,
        z_off=z_off, eps=eps, H=H, D=D, BT=BT, BV=64, num_warps=4, num_stages=2,
    )
