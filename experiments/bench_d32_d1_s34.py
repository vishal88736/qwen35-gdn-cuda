"""Microbench Stage 34 ideas for d32 (SPLIT_K on w8a16_rowmaj) and d1 (WARPS=2/4/8 on w8g128)."""
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path.cwd() / "experiments/.build/s32/s32_cand_e8_nt"))
from gdnbench.cuda import load_cuda, ptr, stream
from quant_gemm import _w8a16_g128_rowmaj_kernel


def tbench(fn, warmup=5, reps=20):
    flush = torch.empty((64 * 1024 * 1024,), device="cuda", dtype=torch.int8)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        flush.zero_()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return median(ts)


@triton.jit
def _w8a16_g128_rowmaj_sk_kernel(
    x_ptr, w_ptr, ws_ptr, partial_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_wsn, stride_wsk,
    stride_ps, stride_pm, stride_pn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    n_k = K // BK
    k_per_s = (n_k + SPLIT_K - 1) // SPLIT_K
    k0 = pid_s * k_per_s
    k1 = tl.minimum(k0 + k_per_s, n_k)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(k0, k1):
        k_offs = kg * BK + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0, eviction_policy="evict_first")
        w_bf = (w.to(tl.float32) * ws[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w_bf), out_dtype=tl.float32)
    tl.store(
        partial_ptr + pid_s * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _sk_reduce_bf16_kernel(p_ptr, out_ptr, M, N, SPLIT_K: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    on = pn * BN + tl.arange(0, BN)
    mn = on < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(p_ptr + s * (M * N) + pm * N + on, mask=mn, other=0.0)
    tl.store(out_ptr + pm * N + on, acc.to(tl.bfloat16), mask=mn)


def bench_w8a16_sk():
    out = {}
    for M, N, K in [(32, 1024, 3584), (32, 1024, 2048)]:
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        w = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        ws = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
        o = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        row = {}
        for bn, nw, ns in [(64, 4, 3), (16, 2, 3)]:
            g = (triton.cdiv(N, bn), triton.cdiv(M, 32))
            row[f"nosk_32x{bn}_w{nw}"] = round(tbench(lambda: _w8a16_g128_rowmaj_kernel[g](
                x, w, ws, o, M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                ws.stride(0), ws.stride(1), o.stride(0), o.stride(1), BM=32, BN=bn, BK=128, num_warps=nw, num_stages=ns,
            )), 4)
        for sk in (2, 4):
            part = torch.empty((sk, M, N), device="cuda", dtype=torch.float32)
            for bn, nw in [(32, 4), (16, 2)]:
                g = (triton.cdiv(N, bn), sk, triton.cdiv(M, 32))
                rg = (M, triton.cdiv(N, 128))
                row[f"sk{sk}_32x{bn}_w{nw}"] = round(tbench(lambda: (
                    _w8a16_g128_rowmaj_sk_kernel[g](
                        x, w, ws, part, M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                        ws.stride(0), ws.stride(1), M * N, N, 1, BM=32, BN=bn, BK=128, SPLIT_K=sk, num_warps=nw, num_stages=3,
                    ),
                    _sk_reduce_bf16_kernel[rg](part, o, M, N, SPLIT_K=sk, BN=128, num_warps=4),
                )), 4)
        out[f"{M}x{N}x{K}"] = row
        print(f"d32_sk {M}x{N}x{K}: {row}", flush=True)
    return out


if __name__ == "__main__":
    res = bench_w8a16_sk()
    Path("experiments/results/stage34/bench_d32_sk.json").write_text(json.dumps(res, indent=2))
