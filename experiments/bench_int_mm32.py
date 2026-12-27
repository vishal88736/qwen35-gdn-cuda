"""Benchmark Triton per-row INT8 vs chunked torch._int_mm + epilogue at M=4096 and M=32768."""
import json
import statistics as st
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, "my_submission")
from quant_gemm import w8a8_g128_gemm
from bench_prefill_gemm32 import _i8_row_gemm_kernel


def bench(fn, reps=15, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return st.median(ts)


@triton.jit
def _scale_res_i32_to_bf16_kernel(
    x_ptr, sa_ptr, sb_ptr, out_ptr,
    M, N,
    stride_xm, stride_om,
    ADD_RES: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = offs_n < N
    sa = tl.load(sa_ptr + pid_m)
    sb = tl.load(sb_ptr + offs_n, mask=mn, other=0.0)
    x = tl.load(x_ptr + pid_m.to(tl.int64) * stride_xm + offs_n, mask=mn, other=0).to(tl.float32)
    y = x * (sa * sb)
    oo = pid_m.to(tl.int64) * stride_om + offs_n
    if ADD_RES:
        y = y.to(tl.bfloat16).to(tl.float32) + tl.load(out_ptr + oo, mask=mn, other=0.0).to(tl.float32)
    tl.store(out_ptr + oo, y.to(tl.bfloat16), mask=mn)


def int_mm_scaled(aq, sa_r, bq_t, sb_r, out, tmp_i32, chunk=0, add_res=False):
    M, K = aq.shape
    N = bq_t.shape[1]
    if chunk <= 0 or chunk >= M:
        torch._int_mm(aq, bq_t, out=tmp_i32[:M])
        _scale_res_i32_to_bf16_kernel[(M, triton.cdiv(N, 512))](
            tmp_i32, sa_r, sb_r, out, M, N, N, N, ADD_RES=add_res, BLOCK_N=512, num_warps=4,
        )
    else:
        for i in range(0, M, chunk):
            j = min(i + chunk, M)
            torch._int_mm(aq[i:j], bq_t, out=tmp_i32[:j - i])
            _scale_res_i32_to_bf16_kernel[(j - i, triton.cdiv(N, 512))](
                tmp_i32, sa_r[i:j], sb_r, out[i:j], j - i, N, N, N, ADD_RES=add_res, BLOCK_N=512, num_warps=4,
            )


def main():
    rep = {}
    for M in (4096, 32768):
        shapes = [(M, 8192, 1024), (M, 7168, 1024), (M, 2048, 2048), (M, 5120, 1024), (M, 1024, 3584)]
        rep[f"M{M}"] = {}
        for M_, N, K in shapes:
            aq = torch.randint(-127, 127, (M_, K), device="cuda", dtype=torch.int8)
            bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
            bq_t = bq.t()  # [K, N] col-major, stride=(1, K)
            sa_g = torch.rand((M_, K // 128), device="cuda", dtype=torch.float32) * 0.01
            sb_g = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
            sa_r = torch.rand((M_,), device="cuda", dtype=torch.float32) * 0.01
            sb_r = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
            out = torch.empty((M_, N), device="cuda", dtype=torch.bfloat16)

            t_g128 = bench(lambda: w8a8_g128_gemm(aq, sa_g, bq, sb_g, out))
            g = (triton.cdiv(M_, 128) * triton.cdiv(N, 128),)
            t_i8r = bench(lambda: _i8_row_gemm_kernel[g](aq, sa_r, bq, sb_r, out, M_, N, K, K, 1, K, 1, N, 1, BM=128, BN=128, BK=128, num_warps=8, num_stages=3))
            # Check _int_mm with chunks sized to L2 (512, 1024, 2048, 4096)
            res = dict(g128=round(t_g128, 3), i8_row_128=round(t_i8r, 3))
            for ch in (512, 1024, 2048, 4096):
                if ch > M_:
                    continue
                try:
                    tmp = torch.empty((ch, N), device="cuda", dtype=torch.int32)
                    t_im = bench(lambda: int_mm_scaled(aq, sa_r, bq_t, sb_r, out, tmp, chunk=ch))
                    res[f"int_mm_c{ch}"] = round(t_im, 3)
                    del tmp
                except Exception as ex:
                    res[f"int_mm_c{ch}"] = f"ERR:{ex}"
            torch.cuda.empty_cache()
            rep[f"M{M}"][f"{N}x{K}"] = res
            print(f"M={M_} {N}x{K}: {res}", flush=True)
    Path("experiments/results/stage32/int_mm_bench.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
