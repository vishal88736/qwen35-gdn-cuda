"""Microbench B=32 W8A16/W8A8 GEMMs (focus on N=1024 SM starvation on 142-SM L40S) + M=4096 prefill."""
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path("experiments/.build/s32/s32_cand_e8_nt")))
from quant_gemm import _w8a16_g128_rowmaj_kernel, _w8a8_g128_gemm_kernel


@triton.jit
def _w8a16_rowmaj_splitk_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_wsn, stride_wsk,
    stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVICT_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    n_k = K // BK
    k_per = tl.cdiv(n_k, SPLIT_K)
    k0 = pid_k * k_per
    k1 = tl.minimum(k0 + k_per, n_k)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(k0, k1):
        k_offs = kg * BK + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
        if EVICT_W:
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
            ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0)
            ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0)
        w_bf = (w.to(tl.float32) * ws[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w_bf), out_dtype=tl.float32)
    if SPLIT_K == 1:
        tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])
    else:
        tl.atomic_add(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc, mask=mask_m[:, None] & mask_n[None, :])


def bench(fn, warmup=10, reps=40):
    flush = torch.empty((32 * 1024 * 1024,), device="cuda", dtype=torch.int8)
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


def main():
    shapes = [(32, 1024, 3584), (32, 1024, 2048), (32, 7168, 1024), (32, 8192, 1024), (32, 5120, 1024)]
    out_data = {}
    for M, N, K in shapes:
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        w = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        ws = torch.randn((N, K // 128), device="cuda", dtype=torch.float32).abs() * 0.01
        o_bf = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        o_f32 = torch.zeros((M, N), device="cuda", dtype=torch.float32)
        aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        asc = torch.randn((M, K // 128), device="cuda", dtype=torch.float32).abs() * 0.01

        rows = {}
        print(f"\n=== M={M} N={N} K={K} ===", flush=True)
        for lbl, bn, nw, ns, sk, ev in [
            ("orig_32x64_w4s3", 64, 4, 3, 1, False),
            ("ev_32x64_w4s3", 64, 4, 3, 1, True),
            ("ev_32x32_w4s3", 32, 4, 3, 1, True),
            ("ev_32x32_w2s3", 32, 2, 3, 1, True),
            ("ev_32x16_w2s3", 16, 2, 3, 1, True),
            ("ev_32x32_sk2", 32, 4, 3, 2, True),
            ("ev_32x64_sk2", 64, 4, 3, 2, True),
            ("ev_32x64_sk4", 64, 4, 3, 4, True),
        ]:
            grid = (triton.cdiv(N, bn), sk, triton.cdiv(M, 32))
            if sk == 1:
                fn = lambda: _w8a16_rowmaj_splitk_kernel[grid](
                    x, w, ws, o_bf, M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                    ws.stride(0), ws.stride(1), o_bf.stride(0), o_bf.stride(1),
                    BM=32, BN=bn, BK=128, SPLIT_K=1, EVICT_W=ev, num_warps=nw, num_stages=ns,
                )
            else:
                fn = lambda: (o_f32.zero_(), _w8a16_rowmaj_splitk_kernel[grid](
                    x, w, ws, o_f32, M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                    ws.stride(0), ws.stride(1), o_f32.stride(0), o_f32.stride(1),
                    BM=32, BN=bn, BK=128, SPLIT_K=sk, EVICT_W=ev, num_warps=nw, num_stages=ns,
                ))
            ms = bench(fn)
            rows[lbl] = round(ms, 4)
            print(f"  {lbl:18s} {ms:.4f} ms  ctas={grid[0]*grid[1]*grid[2]}", flush=True)

        for lbl, bm, bn, nw, ns in [
            ("w8a8_32x32_w2s3", 32, 32, 2, 3),
            ("w8a8_32x64_w4s3", 32, 64, 4, 3),
            ("w8a8_32x16_w2s3", 32, 16, 2, 3),
        ]:
            grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
            fn = lambda: _w8a8_g128_gemm_kernel[grid](
                aq, asc, w, ws, o_bf, M, N, K,
                aq.stride(0), aq.stride(1), asc.stride(0), asc.stride(1),
                w.stride(0), w.stride(1), ws.stride(0), ws.stride(1),
                o_bf.stride(0), o_bf.stride(1),
                BM=bm, BN=bn, BK=128, ADD_RES=False, num_warps=nw, num_stages=ns,
            )
            ms = bench(fn)
            rows[lbl] = round(ms, 4)
            print(f"  {lbl:18s} {ms:.4f} ms  ctas={grid[0]}", flush=True)
        out_data[f"{M}x{N}x{K}"] = rows
    Path("experiments/results/stage33/bench_d32.json").write_text(json.dumps(out_data, indent=2))


if __name__ == "__main__":
    main()
