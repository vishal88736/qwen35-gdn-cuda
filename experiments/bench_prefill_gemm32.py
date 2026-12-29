"""Microbenchmark prefill W8A8 g128 vs per-row INT8 vs per-row FP8 E4M3 & cuBLASLt _scaled_mm."""
import json
import statistics as st
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, "my_submission")
from quant_gemm import w8a8_g128_gemm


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
def _i8_row_gemm_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False,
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
    mm = offs_m < M
    mn = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for kg in range(0, K // BK):
        k = kg * BK + offs_k
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + k[None, :] * stride_ak, mask=mm[:, None], other=0)
        b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k[:, None] * stride_bk, mask=mn[None, :], other=0)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
    sa = tl.load(sa_ptr + offs_m, mask=mm, other=0.0)
    sb = tl.load(sb_ptr + offs_n, mask=mn, other=0.0)
    out = acc.to(tl.float32) * (sa[:, None] * sb[None, :])
    co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    cm = mm[:, None] & mn[None, :]
    if ADD_RES:
        out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co, mask=cm, other=0.0).to(tl.float32)
    tl.store(c_ptr + co, out.to(tl.bfloat16), mask=cm)


@triton.jit
def _fp8_row_gemm_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False,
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
    mm = offs_m < M
    mn = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(0, K // BK):
        k = kg * BK + offs_k
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + k[None, :] * stride_ak, mask=mm[:, None], other=0.0)
        b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k[:, None] * stride_bk, mask=mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
    sa = tl.load(sa_ptr + offs_m, mask=mm, other=0.0)
    sb = tl.load(sb_ptr + offs_n, mask=mn, other=0.0)
    out = acc * (sa[:, None] * sb[None, :])
    co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    cm = mm[:, None] & mn[None, :]
    if ADD_RES:
        out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co, mask=cm, other=0.0).to(tl.float32)
    tl.store(c_ptr + co, out.to(tl.bfloat16), mask=cm)


def main():
    M = 32768
    shapes = [(M, 8192, 1024), (M, 2048, 2048), (M, 5120, 1024), (M, 1024, 3584)]
    rep = {}
    for M, N, K in shapes:
        aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        sa_g = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
        sb_g = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
        sa_r = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
        sb_r = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
        af = torch.randn((M, K), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        bf = torch.randn((N, K), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

        t_g128 = bench(lambda: w8a8_g128_gemm(aq, sa_g, bq, sb_g, out))
        best_i8 = None
        for bm, bn, bk, nw, ns in [(128, 128, 128, 8, 3), (128, 128, 64, 8, 4), (128, 256, 64, 8, 3), (256, 128, 64, 8, 3)]:
            try:
                g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                t = bench(lambda: _i8_row_gemm_kernel[g](aq, sa_r, bq, sb_r, out, M, N, K, K, 1, K, 1, N, 1, BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=ns))
                if best_i8 is None or t < best_i8[0]:
                    best_i8 = (t, f"{bm}x{bn}x{bk}_w{nw}_s{ns}")
            except Exception as ex:
                print("i8 err", bm, bn, bk, ex)
        best_f8 = None
        for bm, bn, bk, nw, ns in [(128, 128, 128, 8, 3), (128, 128, 64, 8, 4), (128, 256, 64, 8, 3)]:
            try:
                g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                t = bench(lambda: _fp8_row_gemm_kernel[g](af, sa_r, bf, sb_r, out, M, N, K, K, 1, K, 1, N, 1, BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=ns))
                if best_f8 is None or t < best_f8[0]:
                    best_f8 = (t, f"{bm}x{bn}x{bk}_w{nw}_s{ns}")
            except Exception as ex:
                print("f8 err", bm, bn, bk, ex)
        t_smm = None
        try:
            sa_col = sa_r[:, None].contiguous()
            sb_row = sb_r[None, :].contiguous()
            bt = bf.t()
            t_smm = bench(lambda: torch._scaled_mm(af, bt, scale_a=sa_col, scale_b=sb_row, out_dtype=torch.bfloat16, out=out))
        except Exception as ex:
            print("scaled_mm err", ex)
        # Also test _int_mm (if available)
        t_imm = None
        try:
            t_imm = bench(lambda: torch._int_mm(aq, bq.t()))
        except Exception as ex:
            print("_int_mm err", ex)
        key = f"{M}x{N}x{K}"
        rep[key] = dict(w8a8_g128=round(t_g128, 3), i8_row=best_i8, fp8_row=best_f8, scaled_mm=round(t_smm, 3) if t_smm else None, int_mm=round(t_imm, 3) if t_imm else None)
        print(key, rep[key], flush=True)
    Path("experiments/results/stage32/prefill_gemm_bench.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
