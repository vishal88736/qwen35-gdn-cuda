"""Diagnose M=32 W8A16 bandwidth gap (171 GB/s on LM head vs 71-112 GB/s on body)
and fix test 6 (kkt_solve_16_bf16_launch int64 args)."""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from gdnbench.cuda import load_cuda, ptr, stream
from quant_gemm import _w8a16_g128_gemm_kernel, _w8a8_g128_gemm_kernel, _w8a8_g128_mlp_swiglu_h128_q8_kernel
from gdn_fused_epilogue import gdn_prefill_fused_gated_q8, make_h64_sign_bf16, _gdn_scan_gated_q8_bt16_kernel

_bk = load_cuda(["experiments/.build/compact21/backbone_kernels.cu"], name="bk_m32p")
_bk.w8g128_gemm_a16_launch.restype = ctypes.c_int
_bk.rmsnorm_1024_q8_g128_launch.restype = ctypes.c_int
_ks = load_cuda(["experiments/kkt_solve25.cu"], name="ks_m32p")
_ks.kkt_solve_16_bf16_launch.restype = ctypes.c_int

flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)

def bench(fn, warmup=3, reps=12, do_flush=True):
    ts = []
    for it in range(warmup + reps):
        if do_flush:
            flush.zero_()
        e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        e0.record(); fn(); e1.record(); e1.synchronize()
        if it >= warmup:
            ts.append(e0.elapsed_time(e1))
    return median(ts)

@triton.jit
def _w8a16_splitk_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_wsn, stride_wsk, stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    n_k_tot = K // BK
    k_per = n_k_tot // SK
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(pid_k * k_per, (pid_k + 1) * k_per):
        k_offs = kg * BK + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk, mask=mask_n[None, :], other=0)
        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0)
        w_bf = (w.to(tl.float32) * ws[None, :]).to(tl.bfloat16)
        acc += tl.dot(x, w_bf, out_dtype=tl.float32)
    if SK == 1:
        tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])
    else:
        tl.atomic_add(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc, mask=mask_m[:, None] & mask_n[None, :])

@triton.jit
def _w8a16_rowmaj_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_wsn, stride_wsk, stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Load w as [BN, BK] (coalesced along K!) and transpose in smem/regs inside tl.dot(x, tl.trans(w_bf))
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(0, K // BK):
        k_offs = kg * BK + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0)
        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0)
        w_bf = (w.to(tl.float32) * ws[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w_bf), out_dtype=tl.float32)
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])

@triton.jit
def _w8a16_rowmaj_bk64_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_wsn, stride_wsk, stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # BK=64 with group-128 scale (kg >> 1)
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, 64)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(0, K // 64):
        k_offs = kg * 64 + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0)
        ws = tl.load(ws_ptr + offs_n * stride_wsn + (kg >> 1) * stride_wsk, mask=mask_n, other=0.0)
        w_bf = (w.to(tl.float32) * ws[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w_bf), out_dtype=tl.float32)
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])

print("=== M=32 W8A16: colmaj vs rowmaj vs splitK vs w8a8 vs no-flush ===", flush=True)
shapes = [
    (248320, 1024, 1),
    (8192, 1024, 18),
    (7168, 1024, 24),
    (5120, 1024, 6),
    (1024, 3584, 24),
    (1024, 2048, 24),
]
totals = {}
for N, K, cnt in shapes:
    M = 32
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.2
    xq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    xsc = torch.rand(M, K // 128, device="cuda", dtype=torch.float32) * 0.02
    wq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wsc = torch.rand(N, K // 128, device="cuda", dtype=torch.float32) * 0.02
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    out_f32 = torch.zeros(M, N, device="cuda", dtype=torch.float32)
    bytes_w = N * K + N * (K // 128) * 4 + M * (K + N) * 2

    def c_orig(do_flush=True):
        bn = 32 if N > 65536 else 64
        ns = 3 if (N > 65536 or K > 1024) else 2
        g = (triton.cdiv(N, bn), 1)
        return bench(lambda: _w8a16_g128_gemm_kernel[g](x, wq, wsc, out, M, N, K, x.stride(0), x.stride(1), wq.stride(0), wq.stride(1), wsc.stride(0), wsc.stride(1), out.stride(0), out.stride(1), BM=32, BN=bn, BK=128, num_warps=4, num_stages=ns), do_flush=do_flush)

    def c_rm(bn, nw, ns, do_flush=True):
        g = (triton.cdiv(N, bn), 1)
        return bench(lambda: _w8a16_rowmaj_kernel[g](x, wq, wsc, out, M, N, K, x.stride(0), x.stride(1), wq.stride(0), wq.stride(1), wsc.stride(0), wsc.stride(1), out.stride(0), out.stride(1), BM=32, BN=bn, BK=128, num_warps=nw, num_stages=ns), do_flush=do_flush)

    def c_rm64(bn, nw, ns):
        g = (triton.cdiv(N, bn), 1)
        return bench(lambda: _w8a16_rowmaj_bk64_kernel[g](x, wq, wsc, out, M, N, K, x.stride(0), x.stride(1), wq.stride(0), wq.stride(1), wsc.stride(0), wsc.stride(1), out.stride(0), out.stride(1), BM=32, BN=bn, num_warps=nw, num_stages=ns), do_flush=True)

    def c_w8a8(bn, nw, ns, do_flush=True):
        g = (triton.cdiv(N, bn),)
        return bench(lambda: _w8a8_g128_gemm_kernel[g](xq, xsc, wq, wsc, out, M, N, K, xq.stride(0), xq.stride(1), xsc.stride(0), xsc.stride(1), wq.stride(0), wq.stride(1), wsc.stride(0), wsc.stride(1), out.stride(0), out.stride(1), BM=32, BN=bn, BK=128, ADD_RES=False, GROUP_M=8, num_warps=nw, num_stages=ns), do_flush=do_flush)

    def c_sk(bn, sk, nw, ns):
        g = (triton.cdiv(N, bn), sk)
        return bench(lambda: (out_f32.zero_(), _w8a16_splitk_kernel[g](x, wq, wsc, out_f32, M, N, K, x.stride(0), x.stride(1), wq.stride(0), wq.stride(1), wsc.stride(0), wsc.stride(1), out_f32.stride(0), out_f32.stride(1), BM=32, BN=bn, BK=128, SK=sk, num_warps=nw, num_stages=ns)), do_flush=True)

    t_orig_nf = c_orig(False)
    t_orig_f = c_orig(True)
    t_rm32 = c_rm(32, 4, 3)
    t_rm64_s2 = c_rm(64, 4, 2)
    t_rm64_s3 = c_rm(64, 4, 3)
    t_rm64_w8 = c_rm(64, 8, 3)
    t_rm64_k64 = c_rm64(64, 4, 3)
    t_w8a8_32 = c_w8a8(32, 2, 3)
    t_w8a8_64 = c_w8a8(64, 4, 3)
    t_w8a8_nf = c_w8a8(64, 4, 3, False)
    row = {
        "orig_nf": t_orig_nf, "orig_f": t_orig_f,
        "rm32_s3": t_rm32, "rm64_s2": t_rm64_s2, "rm64_s3": t_rm64_s3, "rm64_w8": t_rm64_w8, "rm64_k64": t_rm64_k64,
        "w8a8_32": t_w8a8_32, "w8a8_64": t_w8a8_64, "w8a8_nf": t_w8a8_nf,
    }
    if K >= 2048:
        row["sk2_32"] = c_sk(32, 2, 4, 3)
        row["sk2_64"] = c_sk(64, 2, 4, 3)
    print(f"N={N:6d} K={K:4d} (min={bytes_w/1e9/0.171:.4f}): " + " ".join(f"{k}={v:.4f}" for k, v in row.items()), flush=True)
    for k, v in row.items():
        totals[k] = totals.get(k, 0.0) + v * cnt
print("TOTAL/step (ms):", {k: round(v, 3) for k, v in totals.items()}, flush=True)

print("=== Test 6 (FIXED int64 args): GDN fused_bt16 orig_kkt+solve vs kkt_solve16 ===", flush=True)
h64 = make_h64_sign_bf16(torch.device("cuda"))
for B, T in [(1, 4096), (8, 512), (2, 2048)]:
    qkv = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16) * 0.2
    a = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    A_log = torch.randn(16, device="cuda", dtype=torch.float32) * 0.2 - 1.0
    dt_bias = torch.randn(16, device="cuda", dtype=torch.float32) * 0.2
    pk = torch.randn(B * T, 8192, device="cuda", dtype=torch.bfloat16) * 0.2
    nw_t = torch.ones(128, device="cuda", dtype=torch.float32)
    oq = torch.empty(B * T, 2048, device="cuda", dtype=torch.int8)
    osc = torch.empty(B * T, 16, device="cuda", dtype=torch.float32)
    S_out = torch.empty(B, 16, 128, 128, device="cuda", dtype=torch.float32)
    NT = triton.cdiv(T, 16)
    n_chunks = B * 16 * NT
    def run_fused_kkt():
        M_ = torch.empty((n_chunks, 16, 16), device="cuda", dtype=torch.bfloat16)
        gc = torch.empty((n_chunks, 16), device="cuda", dtype=torch.float32)
        be = torch.empty((n_chunks, 16), device="cuda", dtype=torch.float32)
        err = _ks.kkt_solve_16_bf16_launch(
            ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias),
            ptr(M_), ptr(gc), ptr(be),
            ctypes.c_int(T), ctypes.c_int(NT),
            ctypes.c_int64(qkv.stride(0)), ctypes.c_int64(qkv.stride(1)),
            ctypes.c_int64(a.stride(0)), ctypes.c_int64(a.stride(1)),
            ctypes.c_int64(n_chunks), stream(),
        )
        assert err == 0, err
        _gdn_scan_gated_q8_bt16_kernel[(B * 16,)](
            qkv, M_, gc, be, pk, nw_t, h64, oq, osc, S_out, T, NT,
            qkv.stride(0), qkv.stride(1), T * pk.stride(0), pk.stride(0),
            T * oq.stride(0), oq.stride(0), T * osc.stride(0), osc.stride(0),
            z_off=6144, eps=1e-6, H=16, D=128, BT=16, BV=64, num_warps=4, num_stages=2,
        )
    t_o = bench(lambda: gdn_prefill_fused_gated_q8(qkv, a, b, A_log, dt_bias, pk, nw_t, h64, oq, osc, S_out, 6144, 1e-6), do_flush=False)
    t_f = bench(run_fused_kkt, do_flush=False)
    print(f"  B={B} T={T:4d}: orig={t_o:.4f}  fus_kkt={t_f:.4f}  save18={(t_o - t_f)*18:+.3f}ms", flush=True)
