"""Stage 33 GDN prefill fused gated-RMSNorm + H_128 + INT8 g128 epilogue.

Extends Stage 30 with:
1. `fla_vn_bt64`: FLA 3-pass BT=64 where `_fla_h_vn_kernel` overwrites `u_ptr` in-place
   with `vn_bf` and marks `w_ptr` evict_first, eliminating BOTH `tl.dot(w, S_bf)` matmuls
   and the entire 16.8 MB `w` read from `_fla_o_vn_gated_q8_kernel` (bit-identical math to
   Stage 30 `fla_bt64`, working set drops ~92 -> ~75 MB inside L40S's 96 MB L2!).
   Supports configurable `BV_h` (16 -> 128 CTAs on B=1, 1 wave on 142-SM L40S; 32 -> 64 CTAs).
2. `splitt_p8`: Adaptive Split-T BT=32 with `P <= 8` (128 CTAs on B=1 for 142-SM L40S,
   48 CTAs on 58-SM L4, only ~25 MB scratch at B=1 T=4096, also handles T=16384!).
3. Safe arbitrary-(B, T) triggers so 8x512 stays on 1-pass BT=32 w8 s3 and 1x16384 uses Split-T.
"""
import ctypes
import os
import torch
import triton
import triton.language as tl

from gdnbench.cuda import ptr, stream
from gdn_prefill import _gdn_kkt_kernel, _get_num_sms, _solve_lib

# Controlled per-build via module constant edited during build time (no process globals mutation).
_S33_MODE = "hybrid_fla16_splitt8"  # one of: "orig", "fla_vn_bv16", "fla_vn_bv32", "splitt_p8", "splitt_p4", "hybrid_fla16_splitt8"
_S33_FORCE_LOCAL = False


def make_h64_sign_bf16(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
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


@triton.jit
def _splitt_p1_single_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    A_seg_ptr, B_seg_ptr,
    T, NT, SEG_CHUNKS, P,
    stride_qkv_b, stride_qkv_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    pbh = tl.program_id(0)
    col_tile = tl.program_id(1)
    is_a = tl.program_id(2)
    bh = pbh // P
    seg = pbh - bh * P
    if is_a == 1 and seg == 0:
        return
    b = bh // H
    h = bh - b * H
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_c = col_tile * BV + tl.arange(0, BV)
    c_start = seg * SEG_CHUNKS
    c_end = tl.minimum(c_start + SEG_CHUNKS, NT)
    k_base = b * stride_qkv_b + H * D + h * D
    v_base = b * stride_qkv_b + 2 * H * D + h * D + offs_c[None, :]
    if is_a == 1:
        S = tl.where(offs_d[:, None] == offs_c[None, :], 1.0, 0.0).to(tl.float32)
    else:
        S = tl.zeros([D, BV], dtype=tl.float32)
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
        kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)
        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])
        if is_a == 1:
            wa_bf = (-tl.dot(w, S.to(tl.bfloat16), out_dtype=tl.float32)).to(tl.bfloat16)
            S = tl.dot(kd_t, wa_bf, acc=S * cd, out_dtype=tl.float32)
        else:
            v = tl.load(qkv_ptr + v_base + row_t, mask=mask_t[:, None], other=0.0)
            u = tl.dot(M, v * beta.to(tl.bfloat16)[:, None], out_dtype=tl.float32)
            vn_bf = (u - tl.dot(w, S.to(tl.bfloat16), out_dtype=tl.float32)).to(tl.bfloat16)
            S = tl.dot(kd_t, vn_bf, acc=S * cd, out_dtype=tl.float32)
    out_off = pbh * (D * D) + offs_d[:, None] * D + offs_c[None, :]
    if is_a == 1:
        tl.store(A_seg_ptr + out_off, S)
    else:
        tl.store(B_seg_ptr + out_off, S)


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
    z_off: tl.constexpr, eps,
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


@triton.jit
def _fla_wu_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr, w_ptr, u_ptr, k_norm_ptr,
    T, NT, stride_qkv_b, stride_qkv_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
):
    cid_t = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    cid = bh * NT + cid_t
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_t = cid_t * BT + t_idx
    mask_t = offs_t < T
    row_t = offs_t[:, None] * stride_qkv_t
    gc = tl.load(gc_ptr + cid * BT + t_idx)
    beta = tl.load(beta_ptr + cid * BT + t_idx)
    M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])
    e_gc = tl.math.exp2(gc)
    k_base = b * stride_qkv_b + H * D + h * D
    v_base = b * stride_qkv_b + 2 * H * D + h * D
    kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
    k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
    v = tl.load(qkv_ptr + v_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0)
    w = tl.dot(M, k_bf * (beta * e_gc).to(tl.bfloat16)[:, None], out_dtype=tl.float32).to(tl.bfloat16)
    u = tl.dot(M, v * beta.to(tl.bfloat16)[:, None], out_dtype=tl.float32).to(tl.bfloat16)
    base = cid * (BT * D) + t_idx[:, None] * D + offs_d[None, :]
    tl.store(k_norm_ptr + base, k_bf)
    tl.store(w_ptr + base, w)
    tl.store(u_ptr + base, u)


@triton.jit
def _fla_h_vn_kernel(
    k_norm_ptr, w_ptr, u_vn_ptr, gc_ptr, h_out_ptr, S_out_ptr, NT,
    D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    bh = tl.program_id(0)
    vt = tl.program_id(1)
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v = vt * BV + tl.arange(0, BV)
    S = tl.zeros([D, BV], dtype=tl.float32)
    for cid_t in range(0, NT):
        cid = bh * NT + cid_t
        S_bf = S.to(tl.bfloat16)
        tl.store(h_out_ptr + cid * (D * D) + offs_d[:, None] * D + offs_v[None, :], S_bf)
        gc = tl.load(gc_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)
        base_k = cid * (BT * D) + t_idx[:, None] * D + offs_d[None, :]
        base_v = cid * (BT * D) + t_idx[:, None] * D + offs_v[None, :]
        k_bf = tl.load(k_norm_ptr + base_k)
        w = tl.load(w_ptr + base_k, eviction_policy="evict_first")
        u = tl.load(u_vn_ptr + base_v).to(tl.float32)
        vn_bf = (u - tl.dot(w, S_bf, out_dtype=tl.float32)).to(tl.bfloat16)
        # Overwrite u_vn_ptr in-place with vn_bf: zero extra memory, frees 16.8 MB w + 2 matmuls in pass 3!
        tl.store(u_vn_ptr + base_v, vn_bf)
        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])
        S = tl.dot(kd_t, vn_bf, acc=S * cd, out_dtype=tl.float32)
    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v[None, :], S.to(S_out_ptr.dtype.element_ty))


@triton.jit
def _fla_o_vn_gated_q8_kernel(
    qkv_ptr, k_norm_ptr, vn_ptr, h_ptr, gc_ptr,
    packed_ptr, norm_w_ptr, h64_ptr, oq_ptr, osc_ptr,
    T, NT,
    stride_qkv_b, stride_qkv_t, stride_pk_b, stride_pk_t,
    stride_oq_b, stride_oq_t, stride_os_b, stride_os_t,
    z_off: tl.constexpr, eps,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    cid_t = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    cid = bh * NT + cid_t
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v0 = tl.arange(0, BV)
    offs_v1 = BV + tl.arange(0, BV)
    offs_t = cid_t * BT + t_idx
    mask_t = offs_t < T
    row_t = offs_t[:, None] * stride_qkv_t
    row_pk = offs_t[:, None] * stride_pk_t
    lower = t_idx[:, None] >= t_idx[None, :]
    INV_SQRT_D: tl.constexpr = 0.08838834764831845
    gc = tl.load(gc_ptr + cid * BT + t_idx)
    e_gc_bf = tl.math.exp2(gc).to(tl.bfloat16)
    q_base = b * stride_qkv_b + h * D
    qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
    q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)
    qd = q_bf * e_gc_bf[:, None]
    base_k = cid * (BT * D) + t_idx[:, None] * D + offs_d[None, :]
    k_bf = tl.load(k_norm_ptr + base_k, eviction_policy="evict_first")
    qk = tl.dot(q_bf, tl.trans(k_bf), out_dtype=tl.float32)
    diff = tl.where(lower, gc[:, None] - gc[None, :], -float("inf"))
    attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)
    hb = h_ptr + cid * (D * D)
    S0_bf = tl.load(hb + offs_d[:, None] * D + offs_v0[None, :], eviction_policy="evict_first")
    vn0_bf = tl.load(vn_ptr + cid * (BT * D) + t_idx[:, None] * D + offs_v0[None, :], eviction_policy="evict_first")
    o0 = tl.dot(qd, S0_bf, out_dtype=tl.float32)
    o0f = tl.dot(attn, vn0_bf, acc=o0, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
    S1_bf = tl.load(hb + offs_d[:, None] * D + offs_v1[None, :], eviction_policy="evict_first")
    vn1_bf = tl.load(vn_ptr + cid * (BT * D) + t_idx[:, None] * D + offs_v1[None, :], eviction_policy="evict_first")
    o1 = tl.dot(qd, S1_bf, out_dtype=tl.float32)
    o1f = tl.dot(attn, vn1_bf, acc=o1, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
    ss = tl.sum(o0f * o0f + o1f * o1f, axis=1, keep_dims=True)
    inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
    w0 = tl.load(norm_w_ptr + offs_v0)
    w1 = tl.load(norm_w_ptr + offs_v1)
    z0 = tl.load(packed_ptr + b * stride_pk_b + z_off + h * D + offs_v0[None, :] + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
    y0 = o0f * inv_rms * w0[None, :] * (z0 * tl.sigmoid(z0))
    z1 = tl.load(packed_ptr + b * stride_pk_b + z_off + h * D + offs_v1[None, :] + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
    y1 = o1f * inv_rms * w1[None, :] * (z1 * tl.sigmoid(z1))
    h64 = tl.load(h64_ptr + offs_v0[:, None] * BV + offs_v0[None, :])
    t0 = tl.dot(y0.to(tl.bfloat16), h64, out_dtype=tl.float32)
    t1 = tl.dot(y1.to(tl.bfloat16), h64, out_dtype=tl.float32)
    r0 = t0 + t1
    r1 = t0 - t1
    amax = tl.maximum(tl.max(tl.maximum(tl.abs(r0), tl.abs(r1)), axis=1), 1e-12)
    sc = amax * (INV_SQRT_D / 127.0)
    inv_sc = (127.0 / amax)[:, None]
    q0 = tl.clamp(tl.extra.cuda.libdevice.rint(r0 * inv_sc), -127.0, 127.0).to(tl.int8)
    q1 = tl.clamp(tl.extra.cuda.libdevice.rint(r1 * inv_sc), -127.0, 127.0).to(tl.int8)
    tl.store(oq_ptr + b * stride_oq_b + h * D + offs_v0[None, :] + offs_t[:, None] * stride_oq_t, q0, mask=mask_t[:, None])
    tl.store(oq_ptr + b * stride_oq_b + h * D + offs_v1[None, :] + offs_t[:, None] * stride_oq_t, q1, mask=mask_t[:, None])
    tl.store(osc_ptr + b * stride_os_b + h + offs_t * stride_os_t, sc, mask=mask_t)


_L2_MB_CACHE = {}


def _get_l2_mb(device: torch.device) -> float:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    v = _L2_MB_CACHE.get(idx)
    if v is None:
        v = torch.cuda.get_device_properties(idx).L2_cache_size / (1024.0 * 1024.0)
        _L2_MB_CACHE[idx] = v
    return v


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
    B, T, _ = qkv.shape
    H = 16
    D = 128
    num_sms = _get_num_sms(qkv.device)
    l2_mb = _get_l2_mb(qkv.device)
    pk_stride_t = gdn_packed.stride(0)
    oq_stride_t = out_q.stride(0)
    os_stride_t = out_sc.stride(0)

    mode = _S33_MODE
    use_fla = False
    bv_h = 32
    split_p = 1

    if mode in ("fla_vn_bv16", "fla_vn_bv32", "hybrid_fla16_splitt8"):
        bv_h = 16 if mode in ("fla_vn_bv16", "hybrid_fla16_splitt8") else 32
        # FLA BT=64 with vn-in-place needs ~75 MB L2 at B*T=4096 (fits L40S 96 MB, not L4 48 MB).
        cond_wide = (num_sms >= 48 and l2_mb >= 64.0 and B * H <= num_sms // 2 and T >= 2048 and B * T <= 4096)
        cond_force = (_S33_FORCE_LOCAL and B * H <= num_sms and T >= 512)
        if cond_wide or cond_force:
            use_fla = True
        elif mode == "hybrid_fla16_splitt8" and num_sms >= 48 and T >= 4096 and B * H <= num_sms // 2:
            split_p = min(8, max(1, num_sms // (B * H)))
    elif mode in ("splitt_p8", "splitt_p4"):
        p_cap = 8 if mode == "splitt_p8" else 4
        if num_sms >= 48 and T >= 2048 and B * H <= num_sms // 2:
            split_p = min(p_cap, max(1, num_sms // (B * H)))
        elif _S33_FORCE_LOCAL and B * H <= num_sms and T >= 512:
            split_p = p_cap

    if use_fla:
        BT = 64
        NT = triton.cdiv(T, BT)
        n_chunks = B * H * NT
        A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
        gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
        beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
        _gdn_kkt_kernel[(NT, B * H)](
            qkv, a, b, A_log, dt_bias, A, gc, beta, T, NT,
            qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
            H=H, D=D, BT=BT, num_warps=2, num_stages=2,
        )
        err = _solve_lib.solve_tril_64_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_64_bf16_launch failed with CUDA error {err}")
        kn = torch.empty((n_chunks, BT, D), device=qkv.device, dtype=torch.bfloat16)
        wb = torch.empty((n_chunks, BT, D), device=qkv.device, dtype=torch.bfloat16)
        ub = torch.empty((n_chunks, BT, D), device=qkv.device, dtype=torch.bfloat16)
        hb = torch.empty((n_chunks, D, D), device=qkv.device, dtype=torch.bfloat16)
        _fla_wu_kernel[(NT, B * H)](
            qkv, A, gc, beta, wb, ub, kn, T, NT,
            qkv.stride(0), qkv.stride(1), H=H, D=D, BT=BT, num_warps=4, num_stages=2,
        )
        _fla_h_vn_kernel[(B * H, D // bv_h)](
            kn, wb, ub, gc, hb, S_out, NT, D=D, BT=BT, BV=bv_h,
            num_warps=4, num_stages=1,
        )
        _fla_o_vn_gated_q8_kernel[(NT, B * H)](
            qkv, kn, ub, hb, gc, gdn_packed, norm_w, h64_sign_bf, out_q, out_sc,
            T, NT, qkv.stride(0), qkv.stride(1), T * pk_stride_t, pk_stride_t,
            T * oq_stride_t, oq_stride_t, T * os_stride_t, os_stride_t,
            z_off=z_off, eps=eps, H=H, D=D, BT=BT, BV=64, num_warps=4, num_stages=1,
        )
        return

    if split_p >= 2:
        BT = 32
        NT = triton.cdiv(T, BT)
        if split_p > NT:
            split_p = NT
    if split_p >= 2:
        seg_chunks = triton.cdiv(NT, split_p)
        n_chunks = B * H * NT
        A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
        gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
        beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
        _gdn_kkt_kernel[(NT, B * H)](
            qkv, a, b, A_log, dt_bias, A, gc, beta, T, NT,
            qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
            H=H, D=D, BT=BT, num_warps=2, num_stages=2,
        )
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_32_bf16_launch failed with CUDA error {err}")
        As = torch.empty((B * H, split_p, D, D), device=qkv.device, dtype=torch.float32)
        Bs = torch.empty((B * H, split_p, D, D), device=qkv.device, dtype=torch.float32)
        Ss = torch.zeros((B * H, split_p, D, D), device=qkv.device, dtype=torch.float32)
        _splitt_p1_single_kernel[(B * H * split_p, 4, 2)](
            qkv, A, gc, beta, As, Bs, T, NT, seg_chunks, split_p,
            qkv.stride(0), qkv.stride(1), H=H, D=D, BT=BT, BV=32, num_warps=4, num_stages=2,
        )
        S_cur = Bs[:, 0]
        Ss[:, 1].copy_(S_cur)
        for seg in range(1, split_p - 1):
            S_cur = torch.bmm(As[:, seg], S_cur) + Bs[:, seg]
            Ss[:, seg + 1].copy_(S_cur)
        S_out.view(B * H, D, D).copy_((torch.bmm(As[:, split_p - 1], S_cur) + Bs[:, split_p - 1]).to(S_out.dtype))
        _gdn_splitt_pass2_gated_q8_kernel[(B * H * split_p,)](
            qkv, A, gc, beta, gdn_packed, norm_w, h64_sign_bf, Ss, out_q, out_sc,
            T, NT, seg_chunks, split_p, qkv.stride(0), qkv.stride(1),
            T * pk_stride_t, pk_stride_t, T * oq_stride_t, oq_stride_t,
            T * os_stride_t, os_stride_t, z_off=z_off, eps=eps,
            H=H, D=D, BT=BT, BV=64, num_warps=8, num_stages=2,
        )
        return

    if B * H <= num_sms:
        BT, kkt_nw, scan_nw, scan_ns = 32, 2, 8, 3
    else:
        BT, kkt_nw, scan_nw, scan_ns = 16, 1, 4, 2
    NT = triton.cdiv(T, BT)
    n_chunks = B * H * NT
    A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt_bias, A, gc, beta, T, NT,
        qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
        H=H, D=D, BT=BT, num_warps=kkt_nw, num_stages=2,
    )
    if BT == 32:
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_32_bf16_launch failed with CUDA error {err}")
    else:
        err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_16_bf16_launch failed with CUDA error {err}")
    _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
        qkv, A, gc, beta, gdn_packed, norm_w, h64_sign_bf, out_q, out_sc, S_out,
        T, NT, qkv.stride(0), qkv.stride(1),
        T * pk_stride_t, pk_stride_t, T * oq_stride_t, oq_stride_t,
        T * os_stride_t, os_stride_t, z_off=z_off, eps=eps,
        H=H, D=D, BT=BT, BV=64, num_warps=scan_nw, num_stages=scan_ns,
    )
