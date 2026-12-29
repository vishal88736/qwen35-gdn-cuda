"""58-SM L4 benchmark comparing 1-pass BT=16/32 vs Split-T P=4/8 vs 3-pass FLA chunk_h."""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

CAND_DIR = sys.argv[1] if len(sys.argv) > 1 else "/root/candidates/stage29_w4_dn_fp12"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "/tmp/l4_splitt.json"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(CAND_DIR).resolve()))

from gdnbench.cuda import ptr, stream
from gdn_prefill import _gdn_kkt_kernel, _solve_lib
from gdn_fused_epilogue import _gdn_scan_gated_q8_bt16_kernel, make_h64_sign_bf16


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
def _fla_h_kernel(
    k_norm_ptr, w_ptr, u_ptr, gc_ptr, h_out_ptr, S_out_ptr, NT,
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
        w = tl.load(w_ptr + base_k)
        u = tl.load(u_ptr + base_v).to(tl.float32)
        vn_bf = (u - tl.dot(w, S_bf, out_dtype=tl.float32)).to(tl.bfloat16)
        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])
        S = tl.dot(kd_t, vn_bf, acc=S * cd, out_dtype=tl.float32)
    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v[None, :], S.to(S_out_ptr.dtype.element_ty))


@triton.jit
def _fla_o_gated_q8_kernel(
    qkv_ptr, k_norm_ptr, w_ptr, u_ptr, h_ptr, gc_ptr,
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
    k_bf = tl.load(k_norm_ptr + base_k)
    w = tl.load(w_ptr + base_k)
    qk = tl.dot(q_bf, tl.trans(k_bf), out_dtype=tl.float32)
    diff = tl.where(lower, gc[:, None] - gc[None, :], -float("inf"))
    attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)
    hb = h_ptr + cid * (D * D)
    S0_bf = tl.load(hb + offs_d[:, None] * D + offs_v0[None, :])
    u0 = tl.load(u_ptr + cid * (BT * D) + t_idx[:, None] * D + offs_v0[None, :]).to(tl.float32)
    vn0_bf = (u0 - tl.dot(w, S0_bf, out_dtype=tl.float32)).to(tl.bfloat16)
    o0 = tl.dot(qd, S0_bf, out_dtype=tl.float32)
    o0f = tl.dot(attn, vn0_bf, acc=o0, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
    S1_bf = tl.load(hb + offs_d[:, None] * D + offs_v1[None, :])
    u1 = tl.load(u_ptr + cid * (BT * D) + t_idx[:, None] * D + offs_v1[None, :]).to(tl.float32)
    vn1_bf = (u1 - tl.dot(w, S1_bf, out_dtype=tl.float32)).to(tl.bfloat16)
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


def bench(fns: dict, warmup=3, reps=10):
    keys = list(fns.keys())
    ts = {k: [] for k in keys}
    for it in range(warmup + reps):
        order = keys if it % 2 == 0 else list(reversed(keys))
        for k in order:
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            e0.record(); fns[k](); e1.record(); e1.synchronize()
            if it >= warmup:
                ts[k].append(e0.elapsed_time(e1))
    return {k: median(v) for k, v in ts.items()}


def main():
    H, D = 16, 128
    h64 = make_h64_sign_bf16(torch.device("cuda"))
    nw = torch.ones(128, device="cuda")
    report = {"sms": torch.cuda.get_device_properties(0).multi_processor_count, "shapes": {}, "parity": {}}

    for B, T in ((1, 4096), (1, 16384), (2, 4096), (8, 512)):
        g = torch.Generator(device="cuda").manual_seed(7 + B + T)
        qkv = (torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
        a = (torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
        b = (torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
        A_log = torch.full((16,), -4.0, device="cuda")
        dt = (torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2).contiguous()
        pk = (torch.randn(B * T, 8192, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
        oq = torch.empty(B * T, 2048, device="cuda", dtype=torch.int8)
        osc = torch.empty(B * T, 16, device="cuda")
        S_out = torch.empty(B, H, D, D, device="cuda", dtype=torch.float16)

        def make_1pass(bt, knw, snw, sns):
            def fn():
                NT = triton.cdiv(T, bt)
                nc = B * H * NT
                A = torch.empty((nc, bt, bt), device="cuda", dtype=torch.bfloat16)
                gc = torch.empty((nc, bt), device="cuda")
                be = torch.empty((nc, bt), device="cuda")
                _gdn_kkt_kernel[(NT, B * H)](qkv, a, b, A_log, dt, A, gc, be, T, NT, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1), H=H, D=D, BT=bt, num_warps=knw, num_stages=2)
                if bt == 32:
                    assert _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream()) == 0
                else:
                    assert _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream()) == 0
                _gdn_scan_gated_q8_bt16_kernel[(B * H,)](qkv, A, gc, be, pk, nw, h64, oq, osc, S_out, T, NT, qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16, z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64, num_warps=snw, num_stages=sns)
            return fn

        def make_splitt(P, bt=16, p2_nw=4, p2_ns=2):
            NT = triton.cdiv(T, bt)
            nc = B * H * NT
            sc = triton.cdiv(NT, P)
            def fn():
                A = torch.empty((nc, bt, bt), device="cuda", dtype=torch.bfloat16)
                gc = torch.empty((nc, bt), device="cuda")
                be = torch.empty((nc, bt), device="cuda")
                As = torch.empty((B * H, P, D, D), device="cuda")
                Bs = torch.empty((B * H, P, D, D), device="cuda")
                Ss = torch.zeros((B * H, P, D, D), device="cuda")
                _gdn_kkt_kernel[(NT, B * H)](qkv, a, b, A_log, dt, A, gc, be, T, NT, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1), H=H, D=D, BT=bt, num_warps=2 if bt >= 32 else 1, num_stages=2)
                if bt == 32:
                    assert _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream()) == 0
                else:
                    assert _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream()) == 0
                _splitt_p1_single_kernel[(B * H * P, 4, 2)](qkv, A, gc, be, As, Bs, T, NT, sc, P, qkv.stride(0), qkv.stride(1), H=H, D=D, BT=bt, BV=32, num_warps=4, num_stages=2)
                S_cur = Bs[:, 0]
                Ss[:, 1].copy_(S_cur)
                for seg in range(1, P - 1):
                    S_cur = torch.bmm(As[:, seg], S_cur) + Bs[:, seg]
                    Ss[:, seg + 1].copy_(S_cur)
                S_out.view(B * H, D, D).copy_((torch.bmm(As[:, P - 1], S_cur) + Bs[:, P - 1]).to(torch.float16))
                _gdn_splitt_pass2_gated_q8_kernel[(B * H * P,)](qkv, A, gc, be, pk, nw, h64, Ss, oq, osc, T, NT, sc, P, qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16, z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64, num_warps=p2_nw, num_stages=p2_ns)
            return fn

        def make_fla(bt, bv_h):
            NT = triton.cdiv(T, bt)
            nc = B * H * NT
            def fn():
                A = torch.empty((nc, bt, bt), device="cuda", dtype=torch.bfloat16)
                gc = torch.empty((nc, bt), device="cuda")
                be = torch.empty((nc, bt), device="cuda")
                _gdn_kkt_kernel[(NT, B * H)](qkv, a, b, A_log, dt, A, gc, be, T, NT, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1), H=H, D=D, BT=bt, num_warps=2 if bt >= 32 else 1, num_stages=2)
                if bt == 64:
                    assert _solve_lib.solve_tril_64_bf16_launch(ptr(A), ctypes.c_int64(nc), stream()) == 0
                elif bt == 32:
                    assert _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream()) == 0
                else:
                    assert _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream()) == 0
                kn = torch.empty((nc, bt, D), device="cuda", dtype=torch.bfloat16)
                wb = torch.empty((nc, bt, D), device="cuda", dtype=torch.bfloat16)
                ub = torch.empty((nc, bt, D), device="cuda", dtype=torch.bfloat16)
                hb = torch.empty((nc, D, D), device="cuda", dtype=torch.bfloat16)
                _fla_wu_kernel[(NT, B * H)](qkv, A, gc, be, wb, ub, kn, T, NT, qkv.stride(0), qkv.stride(1), H=H, D=D, BT=bt, num_warps=4, num_stages=2)
                _fla_h_kernel[(B * H, D // bv_h)](kn, wb, ub, gc, hb, S_out, NT, D=D, BT=bt, BV=bv_h, num_warps=4, num_stages=2 if bt <= 32 else 1)
                _fla_o_gated_q8_kernel[(NT, B * H)](qkv, kn, wb, ub, hb, gc, pk, nw, h64, oq, osc, T, NT, qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16, z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64, num_warps=4, num_stages=2 if bt <= 32 else 1)
            return fn

        fns = {
            "1pass_bt16_w4s2": make_1pass(16, 1, 4, 2),
            "1pass_bt32_w8s3": make_1pass(32, 2, 8, 3),
        }
        if T >= 4096:
            fns["splitt_p4_bt16"] = make_splitt(4, 16, 4, 2)
            fns["splitt_p8_bt16"] = make_splitt(8, 16, 4, 2)
            fns["splitt_p4_bt32"] = make_splitt(4, 32, 8, 2)
        for bt, bv_h in ((16, 32), (32, 32), (32, 64), (64, 32), (64, 64)):
            fns[f"fla_bt{bt}_bv{bv_h}"] = make_fla(bt, bv_h)

        # Warmup & check parity on (1, 4096)
        valid_fns = {}
        ref_y, ref_S = None, None
        for nm, fn in fns.items():
            try:
                fn(); torch.cuda.synchronize()
                valid_fns[nm] = fn
                if (B, T) == (1, 4096):
                    y = (oq.float().view(-1, 16, 128) * osc.unsqueeze(-1)).view(-1, 2048).clone()
                    S = S_out.float().clone()
                    if ref_y is None:
                        ref_y, ref_S = y, S
                    else:
                        report["parity"][nm] = {
                            "y_rel": float((y - ref_y).norm() / ref_y.norm().clamp_min(1e-6)),
                            "S_rel": float((S - ref_S).norm() / ref_S.norm().clamp_min(1e-6)),
                        }
            except Exception as e:
                print(f"  skip {nm} on {B}x{T}: {e}", flush=True)

        res = bench(valid_fns, warmup=3, reps=8)
        report["shapes"][f"{B}x{T}"] = res
        base = res["1pass_bt16_w4s2"]
        print(f"\n=== L4 GDN Prefill B={B}, T={T} (base 1pass_bt16_w4s2={base:.4f} ms) ===", flush=True)
        for nm, ms in sorted(res.items(), key=lambda x: x[1]):
            print(f"  {nm:18s} {ms:.4f} ms  18L={ms*18:5.2f} ms  vs_bt16={(base-ms)*18:+6.2f} ms  ({base/ms:.4f}x)", flush=True)
        del qkv, a, b, pk, oq, osc, S_out
        torch.cuda.empty_cache()

    Path(OUT_PATH).write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved Split-T/FLA L4 benchmark to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
