"""Focused Stage 36 Priority-2 microbench on RTX 4050:
1. Fused 4-tap causal conv1d+SiLU inside GDN prefill (_gdn_kkt + _gdn_scan_gated_q8),
   eliminating qkv_c [N, 6144] bf16 buffer and 18 conv1d_prefill_strided launches.
   Compares exact parity & paired speed vs Stage 34 conv1d + gdn_fe on 1x4096 and 8x512.
2. Direct g128-activation x per-row-weight INT8 GEMM (w_dn N=1024, K=3584, ADD_RES=True),
   eliminating h128_q8_to_row_i8_3584_kernel (24 launches, 704 MB HBM at N=4096).
   Compares exact parity & paired speed vs Stage 34 h3584 + w8a8_i8_row_gemm on M=4096 and M=8192.
"""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path.cwd()))
from gdnbench import load_dims, load_submission
from gdnbench.cuda import ptr, stream
from gdnbench.weights import load_weights

S34_DIR = Path("experiments/stage34_candidate")
OUT_PATH = Path("experiments/results/stage36/bench_p2_4050.json")


@triton.jit
def _load_conv4_silu_bf16(
    x_ptr, col_base, offs_t, T, stride_t,
    w0, w1, w2, w3, offs_d,
):
    t3 = offs_t
    t2 = offs_t - 1
    t1 = offs_t - 2
    t0 = offs_t - 3
    m3 = (t3 >= 0) & (t3 < T)
    m2 = (t2 >= 0) & (t2 < T)
    m1 = (t1 >= 0) & (t1 < T)
    m0 = (t0 >= 0) & (t0 < T)
    # Clamp indices to avoid huge negative offset wrap (still strictly masked)
    c3 = tl.where(m3, t3, 0)[:, None] * stride_t
    c2 = tl.where(m2, t2, 0)[:, None] * stride_t
    c1 = tl.where(m1, t1, 0)[:, None] * stride_t
    c0 = tl.where(m0, t0, 0)[:, None] * stride_t
    base = x_ptr + col_base + offs_d[None, :]
    x0 = tl.load(base + c0, mask=m0[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(base + c1, mask=m1[:, None], other=0.0).to(tl.float32)
    x2 = tl.load(base + c2, mask=m2[:, None], other=0.0).to(tl.float32)
    x3 = tl.load(base + c3, mask=m3[:, None], other=0.0).to(tl.float32)
    acc = x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]
    return (acc * tl.sigmoid(acc)).to(tl.bfloat16)


@triton.jit
def _gdn_kkt_conv_kernel(
    pk_ptr, cw_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
    A_ptr, gc_ptr, beta_ptr,
    T, NT,
    stride_pk_b, stride_pk_t,
    stride_ab_b, stride_ab_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
):
    cid_t = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    cid = bh * NT + cid_t

    offs_t = cid_t * BT + tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    mask_t = offs_t < T
    LOG2E: tl.constexpr = 1.4426950408889634

    ab_base = b * stride_ab_b + h
    a_val = tl.load(a_ptr + ab_base + offs_t * stride_ab_t, mask=mask_t, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + ab_base + offs_t * stride_ab_t, mask=mask_t, other=0.0).to(tl.float32)
    A_log_h = tl.load(A_log_ptr + h).to(tl.float32)
    dt_h = tl.load(dt_bias_ptr + h).to(tl.float32)

    x_sp = a_val + dt_h
    sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
    g = tl.where(mask_t, -tl.exp(A_log_h) * sp, 0.0)
    beta = tl.where(mask_t, tl.sigmoid(b_val), 0.0)
    gc = tl.cumsum(g, axis=0) * LOG2E

    t_idx = tl.arange(0, BT)
    tl.store(gc_ptr + cid * BT + t_idx, gc)
    tl.store(beta_ptr + cid * BT + t_idx, beta)

    k_ch = H * D + h * D + offs_d
    wk0 = tl.load(cw_ptr + k_ch * 4 + 0).to(tl.float32)
    wk1 = tl.load(cw_ptr + k_ch * 4 + 1).to(tl.float32)
    wk2 = tl.load(cw_ptr + k_ch * 4 + 2).to(tl.float32)
    wk3 = tl.load(cw_ptr + k_ch * 4 + 3).to(tl.float32)
    k = _load_conv4_silu_bf16(
        pk_ptr, b * stride_pk_b + H * D + h * D, offs_t, T, stride_pk_t,
        wk0, wk1, wk2, wk3, offs_d,
    ).to(tl.float32)
    k = tl.where(mask_t[:, None], k, 0.0)
    k_bf = (k * tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)

    kk = tl.dot(k_bf, tl.trans(k_bf), out_dtype=tl.float32)
    strict_lower = t_idx[:, None] > t_idx[None, :]
    diff = tl.where(strict_lower, gc[:, None] - gc[None, :], -float("inf"))
    A = tl.where(strict_lower, kk * beta[:, None] * tl.math.exp2(diff), 0.0)
    tl.store(A_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :], A.to(tl.bfloat16))


@triton.jit
def _gdn_scan_conv_gated_q8_kernel(
    packed_ptr, cw_ptr, cs_ptr,
    M_ptr, gc_ptr, beta_ptr,
    norm_w_ptr, h64_ptr,
    oq_ptr, osc_ptr, S_out_ptr,
    T, NT,
    stride_pk_b, stride_pk_t,
    stride_oq_b, stride_oq_t,
    stride_os_b, stride_os_t,
    z_off: tl.constexpr, eps,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // H
    h = bh - b * H
    C: tl.constexpr = 3 * H * D

    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v0 = tl.arange(0, BV)
    offs_v1 = BV + tl.arange(0, BV)
    lower = t_idx[:, None] >= t_idx[None, :]
    INV_SQRT_D: tl.constexpr = 0.08838834764831845

    q_col = h * D
    k_col = H * D + h * D
    v0_col = 2 * H * D + h * D
    v1_col = 2 * H * D + h * D + BV
    b_pk = b * stride_pk_b
    z0_base = b_pk + z_off + h * D + offs_v0[None, :]
    z1_base = b_pk + z_off + h * D + offs_v1[None, :]
    oq0_base = b * stride_oq_b + h * D + offs_v0[None, :]
    oq1_base = b * stride_oq_b + h * D + offs_v1[None, :]
    os_base = b * stride_os_b + h

    # Load conv weights once per head
    wq0 = tl.load(cw_ptr + (q_col + offs_d) * 4 + 0).to(tl.float32)
    wq1 = tl.load(cw_ptr + (q_col + offs_d) * 4 + 1).to(tl.float32)
    wq2 = tl.load(cw_ptr + (q_col + offs_d) * 4 + 2).to(tl.float32)
    wq3 = tl.load(cw_ptr + (q_col + offs_d) * 4 + 3).to(tl.float32)
    wk0 = tl.load(cw_ptr + (k_col + offs_d) * 4 + 0).to(tl.float32)
    wk1 = tl.load(cw_ptr + (k_col + offs_d) * 4 + 1).to(tl.float32)
    wk2 = tl.load(cw_ptr + (k_col + offs_d) * 4 + 2).to(tl.float32)
    wk3 = tl.load(cw_ptr + (k_col + offs_d) * 4 + 3).to(tl.float32)
    wv00 = tl.load(cw_ptr + (v0_col + offs_v0) * 4 + 0).to(tl.float32)
    wv01 = tl.load(cw_ptr + (v0_col + offs_v0) * 4 + 1).to(tl.float32)
    wv02 = tl.load(cw_ptr + (v0_col + offs_v0) * 4 + 2).to(tl.float32)
    wv03 = tl.load(cw_ptr + (v0_col + offs_v0) * 4 + 3).to(tl.float32)
    wv10 = tl.load(cw_ptr + (v1_col + offs_v0) * 4 + 0).to(tl.float32)
    wv11 = tl.load(cw_ptr + (v1_col + offs_v0) * 4 + 1).to(tl.float32)
    wv12 = tl.load(cw_ptr + (v1_col + offs_v0) * 4 + 2).to(tl.float32)
    wv13 = tl.load(cw_ptr + (v1_col + offs_v0) * 4 + 3).to(tl.float32)

    w0 = tl.load(norm_w_ptr + offs_v0)
    w1 = tl.load(norm_w_ptr + offs_v1)
    h64 = tl.load(h64_ptr + offs_v0[:, None] * BV + offs_v0[None, :])

    S0 = tl.zeros([D, BV], dtype=tl.float32)
    S1 = tl.zeros([D, BV], dtype=tl.float32)

    for cid_t in range(0, NT):
        cid = bh * NT + cid_t
        offs_t = cid_t * BT + t_idx
        mask_t = offs_t < T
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

        kf = _load_conv4_silu_bf16(packed_ptr, b_pk + k_col, offs_t, T, stride_pk_t, wk0, wk1, wk2, wk3, offs_d).to(tl.float32)
        kf = tl.where(mask_t[:, None], kf, 0.0)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)

        S0_bf = S0.to(tl.bfloat16)
        v0 = _load_conv4_silu_bf16(packed_ptr, b_pk + v0_col, offs_t, T, stride_pk_t, wv00, wv01, wv02, wv03, offs_v0)
        v0 = tl.where(mask_t[:, None], v0, 0.0)
        u0 = tl.dot(M, v0 * beta_bf[:, None], out_dtype=tl.float32)
        vn0_bf = (u0 - tl.dot(w, S0_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        S1_bf = S1.to(tl.bfloat16)
        v1 = _load_conv4_silu_bf16(packed_ptr, b_pk + v1_col, offs_t, T, stride_pk_t, wv10, wv11, wv12, wv13, offs_v0)
        v1 = tl.where(mask_t[:, None], v1, 0.0)
        u1 = tl.dot(M, v1 * beta_bf[:, None], out_dtype=tl.float32)
        vn1_bf = (u1 - tl.dot(w, S1_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        qf = _load_conv4_silu_bf16(packed_ptr, b_pk + q_col, offs_t, T, stride_pk_t, wq0, wq1, wq2, wq3, offs_d).to(tl.float32)
        qf = tl.where(mask_t[:, None], qf, 0.0)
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

    # Save exact raw unconvolved last-4 rows into conv_state [B, C, 4]
    ks = tl.arange(0, 4)
    t_cs = T - 4 + ks
    m_cs = t_cs >= 0
    t_cl = tl.where(m_cs, t_cs, 0)
    cs_b = b * C * 4
    # q, k, v [128] each -> transposed [D, 4]
    sq = tl.load(packed_ptr + b_pk + q_col + t_cl[None, :] * stride_pk_t + offs_d[:, None], mask=m_cs[None, :], other=0.0)
    tl.store(cs_ptr + cs_b + (q_col + offs_d[:, None]) * 4 + ks[None, :], sq)
    sk = tl.load(packed_ptr + b_pk + k_col + t_cl[None, :] * stride_pk_t + offs_d[:, None], mask=m_cs[None, :], other=0.0)
    tl.store(cs_ptr + cs_b + (k_col + offs_d[:, None]) * 4 + ks[None, :], sk)
    sv0 = tl.load(packed_ptr + b_pk + v0_col + t_cl[None, :] * stride_pk_t + offs_v0[:, None], mask=m_cs[None, :], other=0.0)
    tl.store(cs_ptr + cs_b + (v0_col + offs_v0[:, None]) * 4 + ks[None, :], sv0)
    sv1 = tl.load(packed_ptr + b_pk + v1_col + t_cl[None, :] * stride_pk_t + offs_v0[:, None], mask=m_cs[None, :], other=0.0)
    tl.store(cs_ptr + cs_b + (v1_col + offs_v0[:, None]) * 4 + ks[None, :], sv1)

    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v0[None, :], S0.to(S_out_ptr.dtype.element_ty))
    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v1[None, :], S1.to(S_out_ptr.dtype.element_ty))


# Direct g128 activation x per-row weight INT8 GEMM (eliminates h128_q8_to_row_i8_3584!)
@triton.jit
def _w8a8_ag128_brow_gemm_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_sam, stride_sak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False,
    EVEN_MN: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_grp = GROUP_M * num_n
    gid = pid // num_grp
    first_m = gid * GROUP_M
    gsz = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsz)
    pid_n = (pid % num_grp) // gsz

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
    if EVEN_MN:
        a_p = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_p = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
        sa_p = sa_ptr + offs_m * stride_sam
        for _ in range(0, n_k):
            a = tl.load(a_p)
            b = tl.load(b_p)
            sa = tl.load(sa_p)
            p = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
            acc += p * sa[:, None]
            a_p += BK * stride_ak
            b_p += BK * stride_bk
            sa_p += stride_sak
        sb = tl.load(sb_ptr + offs_n)
        out = acc * sb[None, :]
        co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if ADD_RES:
            out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co).to(tl.float32)
        tl.store(c_ptr + co, out.to(tl.bfloat16))
    else:
        mm = offs_m < M
        mn = offs_n < N
        for kg in range(0, n_k):
            k = kg * BK + offs_k
            a = tl.load(a_ptr + offs_m[:, None] * stride_am + k[None, :] * stride_ak, mask=mm[:, None], other=0)
            b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k[:, None] * stride_bk, mask=mn[None, :], other=0)
            sa = tl.load(sa_ptr + offs_m * stride_sam + kg * stride_sak, mask=mm, other=0.0)
            p = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
            acc += p * sa[:, None]
        sb = tl.load(sb_ptr + offs_n, mask=mn, other=0.0)
        out = acc * sb[None, :]
        co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        cm = mm[:, None] & mn[None, :]
        if ADD_RES:
            out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co, mask=cm, other=0.0).to(tl.float32)
        tl.store(c_ptr + co, out.to(tl.bfloat16), mask=cm)


def bench_pair(fn_r, fn_c, warmup=4, reps=15):
    tr, tc = [], []
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for it in range(warmup + reps):
        for who in (("r", "c") if it % 2 == 0 else ("c", "r")):
            e0.record()
            (fn_r if who == "r" else fn_c)()
            e1.record()
            e1.synchronize()
            if it >= warmup:
                (tr if who == "r" else tc).append(e0.elapsed_time(e1))
    mr, mc = median(tr), median(tc)
    return mr, mc, mr / mc, sum(c < r for r, c in zip(tr, tc))


@torch.no_grad()
def main():
    dims = load_dims()
    weights = load_weights()
    m = load_submission(str(S34_DIR)).backbone(weights, dims)
    del weights
    bb = sys.modules[m.__class__.__module__]
    bk, i8r = bb._bk_lib, bb._i8r_lib
    solve_lib = bb.gdn_prefill_fused_gated_q8.__globals__["_solve_lib"]
    L0 = m.layers[0]
    s = stream()
    res = {"conv_gdn": {}, "no_h3584": {}}

    print("=== 1. Fused Conv1D+GDN prefill vs separate conv1d + gdn_fe ===", flush=True)
    for B, T in ((1, 4096), (8, 512)):
        N = B * T
        pk = torch.randn((N, 8192), device="cuda", dtype=torch.bfloat16) * 0.5
        qkv_c = torch.empty((B, T, 6144), device="cuda", dtype=torch.bfloat16)
        a_buf = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16) * 0.2
        b_buf = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16) * 0.2
        cs_r = torch.empty((B, 6144, 4), device="cuda", dtype=torch.bfloat16)
        cs_c = torch.empty((B, 6144, 4), device="cuda", dtype=torch.bfloat16)
        yq_r = torch.empty((N, 2048), device="cuda", dtype=torch.int8)
        ys_r = torch.empty((N, 16), device="cuda", dtype=torch.float32)
        S_r = torch.empty((B, 16, 128, 128), device="cuda", dtype=torch.float16)
        yq_c = torch.empty((N, 2048), device="cuda", dtype=torch.int8)
        ys_c = torch.empty((N, 16), device="cuda", dtype=torch.float32)
        S_c = torch.empty((B, 16, 128, 128), device="cuda", dtype=torch.float16)

        def run_ref():
            st = stream()
            bk.conv1d_prefill_strided_launch(ptr(pk), ptr(L0["conv_w"]), ptr(qkv_c), ptr(cs_r), B, T, 6144, 8192, st)
            bb.gdn_prefill_fused_gated_q8(qkv_c, a_buf, b_buf, L0["A_log"], L0["dt_bias"], pk, L0["norm_w"], m.h64_sign_bf, yq_r, ys_r, S_r, 6144, m.eps)

        def run_fused(bt=32, kkt_nw=2, scan_nw=8, scan_ns=2):
            NT = triton.cdiv(T, bt)
            nc = B * 16 * NT
            A = torch.empty((nc, bt, bt), device=pk.device, dtype=torch.bfloat16)
            gc = torch.empty((nc, bt), device=pk.device, dtype=torch.float32)
            beta = torch.empty((nc, bt), device=pk.device, dtype=torch.float32)
            _gdn_kkt_conv_kernel[(NT, B * 16)](
                pk, L0["conv_w"], a_buf, b_buf, L0["A_log"], L0["dt_bias"], A, gc, beta,
                T, NT, T * 8192, 8192, a_buf.stride(0), a_buf.stride(1),
                H=16, D=128, BT=bt, num_warps=kkt_nw, num_stages=2,
            )
            st = stream()
            if bt == 32:
                solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), st)
            else:
                solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), st)
            _gdn_scan_conv_gated_q8_kernel[(B * 16,)](
                pk, L0["conv_w"], cs_c, A, gc, beta, L0["norm_w"], m.h64_sign_bf, yq_c, ys_c, S_c,
                T, NT, T * 8192, 8192, T * 2048, 2048, T * 16, 16,
                z_off=6144, eps=m.eps, H=16, D=128, BT=bt, BV=64,
                num_warps=scan_nw, num_stages=scan_ns,
            )

        bt, knw, snw, sns = (32, 2, 8, 1) if B * 16 <= 20 else (16, 1, 4, 1)
        run_ref()
        sns_ok = None
        for ns_try in (2, 1):
            try:
                run_fused(bt, knw, snw, ns_try)
                sns_ok = ns_try
                break
            except Exception as ex:
                print(f"  ns={ns_try} failed: {ex}", flush=True)
        assert sns_ok is not None
        torch.cuda.synchronize()
        q_diff = (yq_r.float() - yq_c.float()).abs().max().item()
        s_diff = (S_r.float() - S_c.float()).abs().max().item()
        cs_diff = (cs_r.float() - cs_c.float()).abs().max().item()
        yr = yq_r.float().view(N, 16, 128) * ys_r.unsqueeze(-1)
        yc = yq_c.float().view(N, 16, 128) * ys_c.unsqueeze(-1)
        rel_y = ((yr - yc).norm() / yr.norm()).item()
        rel_s = ((S_r.float() - S_c.float()).norm() / S_r.float().norm()).item()
        mr, mc, sp, wins = bench_pair(run_ref, lambda: run_fused(bt, knw, snw, sns_ok), warmup=4, reps=15)
        res["conv_gdn"][f"{B}x{T}"] = dict(
            bt=bt, ns=sns_ok, ref_ms=round(mr, 4), cand_ms=round(mc, 4), sp=round(sp, 4), wins=wins,
            saved_18l_ms=round((mr - mc) * 18, 3), rel_y=round(rel_y, 7), rel_s=round(rel_s, 7), cs_max=cs_diff,
            q_max=q_diff, s_max=s_diff,
        )
        print(f"  {B}x{T} (bt={bt},ns={sns_ok}): {mr:.4f} -> {mc:.4f} ms  sp={sp:.4f}x  wins={wins}/15  18L_save={(mr-mc)*18:.2f} ms  rel_y={rel_y:.2e} rel_s={rel_s:.2e} cs_diff={cs_diff}", flush=True)

        # Also test ns=1/2 variants quickly for BT=32 or BT=16
        if bt == 32:
            for nw_t, ns_t in ((4, 1), (8, 1)):
                try:
                    mr2, mc2, sp2, w2 = bench_pair(run_ref, lambda nw_t=nw_t, ns_t=ns_t: run_fused(32, 2, nw_t, ns_t), warmup=3, reps=11)
                    print(f"    alt bt=32 w={nw_t} s={ns_t}: {mr2:.4f} -> {mc2:.4f} ms sp={sp2:.4f}x wins={w2}/11", flush=True)
                except Exception as ex:
                    print(f"    alt bt=32 w={nw_t} s={ns_t} FAIL: {ex}", flush=True)
        else:
            for nw_t, ns_t in ((4, 1), (8, 1)):
                try:
                    mr2, mc2, sp2, w2 = bench_pair(run_ref, lambda nw_t=nw_t, ns_t=ns_t: run_fused(16, 1, nw_t, ns_t), warmup=3, reps=11)
                    print(f"    alt bt=16 w={nw_t} s={ns_t}: {mr2:.4f} -> {mc2:.4f} ms sp={sp2:.4f}x wins={w2}/11", flush=True)
                except Exception as ex:
                    print(f"    alt bt=16 w={nw_t} s={ns_t} FAIL: {ex}", flush=True)

    print("\n=== 2. Direct a_g128 x w_row (eliminating h128_q8_to_row_i8_3584) ===", flush=True)
    for M in (4096, 8192):
        N, K = 1024, 3584
        mq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        msc = (torch.rand((M, 28), device="cuda", dtype=torch.float32) * 0.05 + 1e-4)
        mrq = torch.empty((M, K), device="cuda", dtype=torch.int8)
        mrsc = torch.empty((M,), device="cuda", dtype=torch.float32)
        wq = L0["w_dn_rq"]
        wsc = L0["w_dn_rsc"]
        h_ref = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
        h_c = h_ref.clone()

        def ref_h35():
            st = stream()
            i8r.h128_q8_to_row_i8_3584_launch(ptr(mq), ptr(msc), ptr(mrq), ptr(mrsc), ctypes.c_int64(M), st)
            bb.w8a8_i8_row_gemm(mrq, mrsc, wq, wsc, h_ref, add_res=True)

        # Parity check vs exact float32 matmul of (mq*msc) @ (wq*wsc)^T + h_init
        h_init = h_ref.clone()
        h_ref.copy_(h_init)
        ref_h35()
        out_r = h_ref - h_init
        for bm, bn, nw, ns in ((128, 64, 4, 3), (64, 128, 4, 3), (64, 128, 8, 3), (128, 64, 4, 2)):
            def cand_h35(bm=bm, bn=bn, nw=nw, ns=ns):
                grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                _w8a8_ag128_brow_gemm_kernel[grid](
                    mq, msc, wq, wsc, h_c, M, N, K,
                    mq.stride(0), mq.stride(1), msc.stride(0), msc.stride(1),
                    wq.stride(0), wq.stride(1), h_c.stride(0), h_c.stride(1),
                    BM=bm, BN=bn, BK=128, ADD_RES=True, EVEN_MN=(M % bm == 0 and N % bn == 0),
                    num_warps=nw, num_stages=ns,
                )
            h_c.copy_(h_init)
            cand_h35()
            torch.cuda.synchronize()
            out_c = h_c - h_init
            ref_fp = ((mq.float().view(M, 28, 128) * msc.unsqueeze(-1)).view(M, K) @ (wq.float() * wsc.unsqueeze(-1)).t())
            rel_r = ((out_r.float() - ref_fp).norm() / ref_fp.norm()).item()
            rel_c = ((out_c.float() - ref_fp).norm() / ref_fp.norm()).item()
            mr, mc, sp, wins = bench_pair(ref_h35, cand_h35, warmup=4, reps=15)
            res["no_h3584"][f"M{M}_{bm}x{bn}_w{nw}_s{ns}"] = dict(
                ref_ms=round(mr, 4), cand_ms=round(mc, 4), sp=round(sp, 4), wins=wins,
                saved_24l_ms=round((mr - mc) * 24, 3), rel_ref=round(rel_r, 6), rel_cand=round(rel_c, 6),
            )
            print(f"  M={M} {bm}x{bn}_w{nw}_s{ns}: {mr:.4f} -> {mc:.4f} ms  sp={sp:.4f}x  wins={wins}/15  24L_save={(mr-mc)*24:.2f} ms  rel_vs_fp(s34={rel_r:.5f}, cand={rel_c:.5f})", flush=True)

    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n[done] saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
