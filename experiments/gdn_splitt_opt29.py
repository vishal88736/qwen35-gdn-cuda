"""Test zero-spill Split-T Pass 1 (separate A_p / B_p, BV=32) + Pass 2 tuning + BT=16 3-pass FlashLinearAttention chunk_h on B=1, T=4096!"""
import ctypes
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
sys.path.insert(0, str(Path("experiments").resolve()))
from gdnbench.cuda import ptr, stream
from gdn_prefill import _gdn_kkt_kernel, _solve_lib
from gdn_fused_epilogue import gdn_prefill_fused_gated_q8, make_h64_sign_bf16
from gdn_split_t29 import _gdn_splitt_pass2_gated_q8_kernel

# Zero-spill Pass 1: each CTA computes ONLY A_p [128, BV] (mode==1) OR ONLY B_p [128, BV] (mode==0).
@triton.jit
def _splitt_p1_single_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    A_seg_ptr, B_seg_ptr,
    T, NT, SEG_CHUNKS, P,
    stride_qkv_b, stride_qkv_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    pbh = tl.program_id(0)
    col_tile = tl.program_id(1)   # 0 .. D//BV - 1
    is_a = tl.program_id(2)       # 0 = B_p, 1 = A_p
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


# 3-pass FlashLinearAttention chunk-parallel (ZERO A_p, ZERO redundant state scan math!):
# Pass 1 (fully chunk-parallel): w = M@(k*beta*exp(gc)), u = M@(v*beta) [stored bf16]
# Pass 2 (sequential, BV=32 -> 64 CTAs on 4050 / 128 CTAs? No, BV=32 -> 64 CTAs on B=1!):
#   ONLY S = cd*S + kd_t@(u - w@S) -> emits h[cid] bf16 [D, BV] (stored) & vn[cid] bf16 [BT, BV] (or recompute vn in Pass 3!)
# Pass 3 (fully chunk-parallel NT*BH CTAs!): o = q@h + attn@vn -> GatedRMSNorm -> H64 -> INT8 g128!
@triton.jit
def _fla_wu_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    w_ptr, u_ptr, k_norm_ptr,
    T, NT,
    stride_qkv_b, stride_qkv_t,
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
    k_norm_ptr, w_ptr, u_ptr, gc_ptr,
    h_out_ptr, S_out_ptr,
    NT,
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
    packed_ptr, norm_w_ptr, h64_ptr,
    oq_ptr, osc_ptr,
    T, NT,
    stride_qkv_b, stride_qkv_t,
    stride_pk_b, stride_pk_t,
    stride_oq_b, stride_oq_t,
    stride_os_b, stride_os_t,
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


def run_fla_3pass(qkv, a, b, A_log, dt, pk, nw, h64, oq, osc, S_out, bt=64, bv_h=32):
    B, T, _ = qkv.shape
    H, D = 16, 128
    NT = triton.cdiv(T, bt)
    nc = B * H * NT
    A = torch.empty((nc, bt, bt), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((nc, bt), device=qkv.device, dtype=torch.float32)
    be = torch.empty((nc, bt), device=qkv.device, dtype=torch.float32)
    _gdn_kkt_kernel[(NT, B * H)](qkv, a, b, A_log, dt, A, gc, be, T, NT, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1), H=H, D=D, BT=bt, num_warps=2 if bt >= 32 else 1, num_stages=2)
    if bt == 64:
        err = _solve_lib.solve_tril_64_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
    elif bt == 32:
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
    else:
        err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
    assert err == 0
    k_norm = torch.empty((nc, bt, D), device=qkv.device, dtype=torch.bfloat16)
    w_buf = torch.empty((nc, bt, D), device=qkv.device, dtype=torch.bfloat16)
    u_buf = torch.empty((nc, bt, D), device=qkv.device, dtype=torch.bfloat16)
    h_buf = torch.empty((nc, D, D), device=qkv.device, dtype=torch.bfloat16)
    _fla_wu_kernel[(NT, B * H)](qkv, A, gc, be, w_buf, u_buf, k_norm, T, NT, qkv.stride(0), qkv.stride(1), H=H, D=D, BT=bt, num_warps=4, num_stages=2)
    _fla_h_kernel[(B * H, D // bv_h)](k_norm, w_buf, u_buf, gc, h_buf, S_out, NT, D=D, BT=bt, BV=bv_h, num_warps=4, num_stages=2 if bt <= 32 else 1)
    _fla_o_gated_q8_kernel[(NT, B * H)](qkv, k_norm, w_buf, u_buf, h_buf, gc, pk, nw, h64, oq, osc, T, NT, qkv.stride(0), qkv.stride(1), T * pk.stride(0), pk.stride(0), T * oq.stride(0), oq.stride(0), T * osc.stride(0), osc.stride(0), z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64, num_warps=4, num_stages=2 if bt <= 32 else 1)


def paired(fns: dict, warmup=3, reps=10):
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

B, T, H, D = 1, 4096, 16, 128
g = torch.Generator(device="cuda").manual_seed(7)
qkv = (torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
a = (torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
b = (torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
A_log = torch.full((16,), -4.0, device="cuda")
dt = (torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2).contiguous()
pk = (torch.randn(B * T, 8192, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
nw = torch.ones(128, device="cuda")
h64 = make_h64_sign_bf16(torch.device("cuda"))
oq_r = torch.empty(T, 2048, device="cuda", dtype=torch.int8)
os_r = torch.empty(T, 16, device="cuda")
S_r = torch.empty(B, H, D, D, device="cuda", dtype=torch.float16)
gdn_prefill_fused_gated_q8(qkv, a, b, A_log, dt, pk, nw, h64, oq_r, os_r, S_r, 6144, 1e-6)
y_r = (oq_r.float().view(-1, 16, 128) * os_r.unsqueeze(-1)).view(-1, 2048)

for bt, bv_h in ((16, 32), (32, 32), (32, 64), (64, 32), (64, 64)):
    oq = torch.empty_like(oq_r); os_ = torch.empty_like(os_r); S = torch.empty_like(S_r)
    run_fla_3pass(qkv, a, b, A_log, dt, pk, nw, h64, oq, os_, S, bt=bt, bv_h=bv_h)
    y = (oq.float().view(-1, 16, 128) * os_.unsqueeze(-1)).view(-1, 2048)
    print(f"FLA parity BT={bt} BV_h={bv_h}: y_rel={((y-y_r).norm()/y_r.norm()).item():.6f}  S_rel={((S.float()-S_r.float()).norm()/S_r.float().norm()).item():.6f}", flush=True)

# Benchmark 1-pass vs Split-T zero-spill vs FLA 3-pass (BT=16/32/64)
P = 4; BT = 16; NT = T // BT; nc = B * H * NT; sc = NT // P
A_ = torch.empty(nc, BT, BT, device="cuda", dtype=torch.bfloat16)
gc_ = torch.empty(nc, BT, device="cuda")
be_ = torch.empty(nc, BT, device="cuda")
As = torch.empty(B * H, P, D, D, device="cuda")
Bs = torch.empty(B * H, P, D, D, device="cuda")
Ss = torch.zeros(B * H, P, D, D, device="cuda")
def run_st_zspill():
    _gdn_kkt_kernel[(NT, B * H)](qkv, a, b, A_log, dt, A_, gc_, be_, T, NT, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1), H=H, D=D, BT=BT, num_warps=1, num_stages=2)
    _solve_lib.solve_tril_16_bf16_launch(ptr(A_), ctypes.c_int64(nc), stream())
    _splitt_p1_single_kernel[(B * H * P, 4, 2)](qkv, A_, gc_, be_, As, Bs, T, NT, sc, P, qkv.stride(0), qkv.stride(1), H=H, D=D, BT=BT, BV=32, num_warps=4, num_stages=2)
    S_cur = Bs[:, 0]
    Ss[:, 1].copy_(S_cur)
    for seg in range(1, P - 1):
        S_cur = torch.bmm(As[:, seg], S_cur) + Bs[:, seg]
        Ss[:, seg + 1].copy_(S_cur)
    S_r.view(B * H, D, D).copy_((torch.bmm(As[:, P - 1], S_cur) + Bs[:, P - 1]).to(torch.float16))
    _gdn_splitt_pass2_gated_q8_kernel[(B * H * P,)](qkv, A_, gc_, be_, pk, nw, h64, Ss, oq_r, os_r, T, NT, sc, P, qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16, z_off=6144, eps=1e-6, H=H, D=D, BT=BT, BV=64, num_warps=4, num_stages=1)

# Also check Split-T Pass 1 registers/spills
k_p1 = _splitt_p1_single_kernel[(B * H * P, 4, 2)](qkv, A_, gc_, be_, As, Bs, T, NT, sc, P, qkv.stride(0), qkv.stride(1), H=H, D=D, BT=BT, BV=32, num_warps=4, num_stages=2)
print(f"Split-T zero-spill P1: regs={k_p1.n_regs} spills={k_p1.n_spills}", flush=True)

res = paired({
    "1pass_bt16": lambda: gdn_prefill_fused_gated_q8(qkv, a, b, A_log, dt, pk, nw, h64, oq_r, os_r, S_r, 6144, 1e-6),
    "splitt_p4_bv32": run_st_zspill,
    "fla_bt16_bv32": lambda: run_fla_3pass(qkv, a, b, A_log, dt, pk, nw, h64, oq_r, os_r, S_r, bt=16, bv_h=32),
    "fla_bt32_bv32": lambda: run_fla_3pass(qkv, a, b, A_log, dt, pk, nw, h64, oq_r, os_r, S_r, bt=32, bv_h=32),
    "fla_bt32_bv64": lambda: run_fla_3pass(qkv, a, b, A_log, dt, pk, nw, h64, oq_r, os_r, S_r, bt=32, bv_h=64),
    "fla_bt64_bv32": lambda: run_fla_3pass(qkv, a, b, A_log, dt, pk, nw, h64, oq_r, os_r, S_r, bt=64, bv_h=32),
    "fla_bt64_bv64": lambda: run_fla_3pass(qkv, a, b, A_log, dt, pk, nw, h64, oq_r, os_r, S_r, bt=64, bv_h=64),
}, warmup=3, reps=10)
print("\n=== B=1, T=4096 GDN prefill interleaved (ms; x18) ===", flush=True)
for k, v in sorted(res.items(), key=lambda x: x[1]):
    print(f"  {k:16s}  {v:.4f} ms   (18L={v*18:.2f} ms, vs 1pass={(res['1pass_bt16']-v)*18:+.2f} ms)", flush=True)
