"""Microbench Tensor-Core shift-matrix fused Conv1D+GDN prefill on RTX 4050.

Key idea: Instead of 4x tl.load per tensor (which blew smem to 247 KB and forced ns=1),
load x_cur [BT, D] ONCE per chunk, keep x_prev [BT, D] in registers from the previous
chunk, and compute the 4-tap causal stencil via 3 tiny [BT, BT] shift-matrix tl.dots
(S_k = delta_{i - j == k}, H_k = delta_{i + BT - j == k}) — 1 load, zero extra DRAM,
keeps num_stages=2/3 inside 101 KB smem!

Exact same math: silu(w0*x[t-3] + w1*x[t-2] + w2*x[t-1] + w3*x[t]).to(bf16).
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
OUT_PATH = Path("experiments/results/stage36/bench_conv_shift_4050.json")


@triton.jit
def _conv4_shift_bf16(x_cur, x_prev, w0, w1, w2, w3, idx_i, idx_j):
    # Strictly causal shifts within x_cur: S_d[i, j] = 1 iff (i - j) == d
    # Wrap-around shifts from x_prev:     H_d[i, j] = 1 iff (i - j) == d - BT (i.e. j == i + BT - d)
    BT: tl.constexpr = x_cur.shape[0]
    diff = idx_i[:, None] - idx_j[None, :]
    s1 = (diff == 1).to(tl.bfloat16)
    s2 = (diff == 2).to(tl.bfloat16)
    s3 = (diff == 3).to(tl.bfloat16)
    h1 = (diff == 1 - BT).to(tl.bfloat16)
    h2 = (diff == 2 - BT).to(tl.bfloat16)
    h3 = (diff == 3 - BT).to(tl.bfloat16)
    t1 = tl.dot(s1, x_cur, out_dtype=tl.float32) + tl.dot(h1, x_prev, out_dtype=tl.float32)
    t2 = tl.dot(s2, x_cur, out_dtype=tl.float32) + tl.dot(h2, x_prev, out_dtype=tl.float32)
    t3 = tl.dot(s3, x_cur, out_dtype=tl.float32) + tl.dot(h3, x_prev, out_dtype=tl.float32)
    acc = x_cur.to(tl.float32) * w3[None, :] + t1 * w2[None, :] + t2 * w1[None, :] + t3 * w0[None, :]
    return (acc * tl.sigmoid(acc)).to(tl.bfloat16)


@triton.jit
def _gdn_kkt_shift_kernel(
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
    t_idx = tl.arange(0, BT)
    offs_t = cid_t * BT + t_idx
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
    tl.store(gc_ptr + cid * BT + t_idx, gc)
    tl.store(beta_ptr + cid * BT + t_idx, beta)

    k_ch = H * D + h * D + offs_d
    wk0 = tl.load(cw_ptr + k_ch * 4 + 0).to(tl.float32)
    wk1 = tl.load(cw_ptr + k_ch * 4 + 1).to(tl.float32)
    wk2 = tl.load(cw_ptr + k_ch * 4 + 2).to(tl.float32)
    wk3 = tl.load(cw_ptr + k_ch * 4 + 3).to(tl.float32)

    k_base = pk_ptr + b * stride_pk_b + H * D + h * D + offs_d[None, :]
    k_cur = tl.load(k_base + offs_t[:, None] * stride_pk_t, mask=mask_t[:, None], other=0.0)
    # Only 3 boundary rows from prev chunk! (Or zeros if cid_t == 0)
    tp = cid_t * BT - 3 + t_idx
    mp = (tp >= 0) & (t_idx < 3) & (tp < T)
    t_cl = tl.where(mp, tp, 0)
    k_p3 = tl.load(k_base + t_cl[:, None] * stride_pk_t, mask=mp[:, None], other=0.0)
    # Wait: for _conv4_shift_bf16, place the 3 prev rows at indices BT-3, BT-2, BT-1!
    t_prev = cid_t * BT - BT + t_idx
    mp_f = (t_prev >= 0) & (t_idx >= BT - 3) & (t_prev < T)
    k_prev = tl.load(k_base + tl.where(mp_f, t_prev, 0)[:, None] * stride_pk_t, mask=mp_f[:, None], other=0.0)

    k = _conv4_shift_bf16(k_cur, k_prev, wk0, wk1, wk2, wk3, t_idx, t_idx).to(tl.float32)
    k = tl.where(mask_t[:, None], k, 0.0)
    k_bf = (k * tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)

    kk = tl.dot(k_bf, tl.trans(k_bf), out_dtype=tl.float32)
    strict_lower = t_idx[:, None] > t_idx[None, :]
    diff = tl.where(strict_lower, gc[:, None] - gc[None, :], -float("inf"))
    A = tl.where(strict_lower, kk * beta[:, None] * tl.math.exp2(diff), 0.0)
    tl.store(A_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :], A.to(tl.bfloat16))


@triton.jit
def _gdn_scan_shift_gated_q8_kernel(
    pk_ptr, cw_ptr, cs_ptr,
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
    q_base = pk_ptr + b_pk + q_col + offs_d[None, :]
    k_base = pk_ptr + b_pk + k_col + offs_d[None, :]
    v0_base = pk_ptr + b_pk + v0_col + offs_v0[None, :]
    v1_base = pk_ptr + b_pk + v1_col + offs_v0[None, :]
    z0_base = pk_ptr + b_pk + z_off + h * D + offs_v0[None, :]
    z1_base = pk_ptr + b_pk + z_off + h * D + offs_v1[None, :]
    oq0_base = b * stride_oq_b + h * D + offs_v0[None, :]
    oq1_base = b * stride_oq_b + h * D + offs_v1[None, :]
    os_base = b * stride_os_b + h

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
    qp = tl.zeros([BT, D], dtype=tl.bfloat16)
    kp = tl.zeros([BT, D], dtype=tl.bfloat16)
    v0p = tl.zeros([BT, BV], dtype=tl.bfloat16)
    v1p = tl.zeros([BT, BV], dtype=tl.bfloat16)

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

        kc = tl.load(k_base + row_pk, mask=mask_t[:, None], other=0.0)
        kf = _conv4_shift_bf16(kc, kp, wk0, wk1, wk2, wk3, t_idx, t_idx).to(tl.float32)
        kp = kc
        kf = tl.where(mask_t[:, None], kf, 0.0)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)

        S0_bf = S0.to(tl.bfloat16)
        v0c = tl.load(v0_base + row_pk, mask=mask_t[:, None], other=0.0)
        v0 = _conv4_shift_bf16(v0c, v0p, wv00, wv01, wv02, wv03, t_idx, t_idx)
        v0p = v0c
        v0 = tl.where(mask_t[:, None], v0, 0.0)
        u0 = tl.dot(M, v0 * beta_bf[:, None], out_dtype=tl.float32)
        vn0_bf = (u0 - tl.dot(w, S0_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        S1_bf = S1.to(tl.bfloat16)
        v1c = tl.load(v1_base + row_pk, mask=mask_t[:, None], other=0.0)
        v1 = _conv4_shift_bf16(v1c, v1p, wv10, wv11, wv12, wv13, t_idx, t_idx)
        v1p = v1c
        v1 = tl.where(mask_t[:, None], v1, 0.0)
        u1 = tl.dot(M, v1 * beta_bf[:, None], out_dtype=tl.float32)
        vn1_bf = (u1 - tl.dot(w, S1_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        qc = tl.load(q_base + row_pk, mask=mask_t[:, None], other=0.0)
        qf = _conv4_shift_bf16(qc, qp, wq0, wq1, wq2, wq3, t_idx, t_idx).to(tl.float32)
        qp = qc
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
        z0 = tl.load(z0_base + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
        y0 = o0f * inv_rms * w0[None, :] * (z0 * tl.sigmoid(z0))
        z1 = tl.load(z1_base + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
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

    ks = tl.arange(0, 4)
    t_cs = T - 4 + ks
    m_cs = t_cs >= 0
    t_cl = tl.where(m_cs, t_cs, 0)
    cs_b = b * C * 4
    sq = tl.load(pk_ptr + b_pk + q_col + t_cl[None, :] * stride_pk_t + offs_d[:, None], mask=m_cs[None, :], other=0.0)
    tl.store(cs_ptr + cs_b + (q_col + offs_d[:, None]) * 4 + ks[None, :], sq)
    sk = tl.load(pk_ptr + b_pk + k_col + t_cl[None, :] * stride_pk_t + offs_d[:, None], mask=m_cs[None, :], other=0.0)
    tl.store(cs_ptr + cs_b + (k_col + offs_d[:, None]) * 4 + ks[None, :], sk)
    sv0 = tl.load(pk_ptr + b_pk + v0_col + t_cl[None, :] * stride_pk_t + offs_v0[:, None], mask=m_cs[None, :], other=0.0)
    tl.store(cs_ptr + cs_b + (v0_col + offs_v0[:, None]) * 4 + ks[None, :], sv0)
    sv1 = tl.load(pk_ptr + b_pk + v1_col + t_cl[None, :] * stride_pk_t + offs_v0[:, None], mask=m_cs[None, :], other=0.0)
    tl.store(cs_ptr + cs_b + (v1_col + offs_v0[:, None]) * 4 + ks[None, :], sv1)

    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v0[None, :], S0.to(S_out_ptr.dtype.element_ty))
    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v1[None, :], S1.to(S_out_ptr.dtype.element_ty))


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
    bk = bb._bk_lib
    solve_lib = bb.gdn_prefill_fused_gated_q8.__globals__["_solve_lib"]
    L0 = m.layers[0]
    res = {}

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

        def run_cand(bt, knw, snw, sns):
            NT = triton.cdiv(T, bt)
            nc = B * 16 * NT
            A = torch.empty((nc, bt, bt), device=pk.device, dtype=torch.bfloat16)
            gc = torch.empty((nc, bt), device=pk.device, dtype=torch.float32)
            beta = torch.empty((nc, bt), device=pk.device, dtype=torch.float32)
            _gdn_kkt_shift_kernel[(NT, B * 16)](
                pk, L0["conv_w"], a_buf, b_buf, L0["A_log"], L0["dt_bias"], A, gc, beta,
                T, NT, T * 8192, 8192, a_buf.stride(0), a_buf.stride(1),
                H=16, D=128, BT=bt, num_warps=knw, num_stages=2,
            )
            st = stream()
            if bt == 32:
                solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), st)
            else:
                solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), st)
            _gdn_scan_shift_gated_q8_kernel[(B * 16,)](
                pk, L0["conv_w"], cs_c, A, gc, beta, L0["norm_w"], m.h64_sign_bf, yq_c, ys_c, S_c,
                T, NT, T * 8192, 8192, T * 2048, 2048, T * 16, 16,
                z_off=6144, eps=m.eps, H=16, D=128, BT=bt, BV=64,
                num_warps=snw, num_stages=sns,
            )

        run_ref()
        cfgs = [(32, 2, 8, 2), (32, 2, 8, 3), (32, 2, 4, 2), (16, 1, 4, 2), (16, 1, 4, 3)] if B == 1 else [(16, 1, 4, 2), (16, 1, 4, 3), (16, 1, 4, 1)]
        row = {}
        print(f"\n=== {B}x{T} shift-dot fused conv1d+GDN ===", flush=True)
        for bt, knw, snw, sns in cfgs:
            try:
                run_cand(bt, knw, snw, sns)
                torch.cuda.synchronize()
                yr = yq_r.float().view(N, 16, 128) * ys_r.unsqueeze(-1)
                yc = yq_c.float().view(N, 16, 128) * ys_c.unsqueeze(-1)
                rel_y = ((yr - yc).norm() / yr.norm()).item()
                rel_s = ((S_r.float() - S_c.float()).norm() / S_r.float().norm()).item()
                cs_d = (cs_r.float() - cs_c.float()).abs().max().item()
                mr, mc, sp, w = bench_pair(run_ref, lambda bt=bt, knw=knw, snw=snw, sns=sns: run_cand(bt, knw, snw, sns), warmup=4, reps=15)
                row[f"bt{bt}_w{snw}_s{sns}"] = dict(ref_ms=round(mr, 4), cand_ms=round(mc, 4), sp=round(sp, 4), wins=w, save_18l_ms=round((mr - mc) * 18, 2), rel_y=round(rel_y, 6), rel_s=round(rel_s, 6), cs_max=cs_d)
                print(f"  bt={bt} w={snw} s={sns}: {mr:.4f} -> {mc:.4f} ms  sp={sp:.4f}x  wins={w}/15  18L_save={(mr-mc)*18:.2f} ms  rel_y={rel_y:.2e} rel_s={rel_s:.2e} cs={cs_d}", flush=True)
            except Exception as ex:
                print(f"  bt={bt} w={snw} s={sns} FAIL: {str(ex)[:120]}", flush=True)
        res[f"{B}x{T}"] = row

    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n[done] saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
