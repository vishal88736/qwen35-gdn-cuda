"""Benchmark prefill GEMM options for M=4096 (p1 1x4096, p8 8x512) and M=32768 (8x4096).

Tests:
1. Current Triton w8a8_g128_gemm (baseline)
2. Tuned Triton w8a8_g128 tiles (BM/BN/nw/ns/GROUP_M, evict_first, two-group unroll)
3. Dequant W8g128->BF16 + cuBLAS torch.mm (zero A8 activation quant error!)
4. cuBLAS torch._int_mm + fused epilogue (L2-chunked)
5. Fused MLP gate+up+SwiGLU+H128+Q8 tuning
"""
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path.cwd() / "experiments/.build/s32/s32_cand_e8_nt"))
from quant_gemm import _w8a8_g128_gemm_kernel, w8a8_g128_gemm, _w8a8_g128_mlp_swiglu_h128_q8_kernel


def bench(fn, warmup=5, reps=15):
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
    return median(ts)


@triton.jit
def _deq_g128_i8_bf16_kernel(wq_ptr, ws_ptr, out_ptr, N, K, NG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tot = N * K
    m = offs < tot
    g = offs >> 7
    w = tl.load(wq_ptr + offs, mask=m, other=0).to(tl.float32)
    s = tl.load(ws_ptr + g, mask=m, other=0.0)
    tl.store(out_ptr + offs, (w * s).to(tl.bfloat16), mask=m)


@triton.jit
def _w8a8_g128_gemm_ev_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_sam, stride_sak,
    stride_bn, stride_bk,
    stride_sbn, stride_sbk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
    EVICT_B: tl.constexpr = False,
    SPLIT_N_LOOP: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
    for kg in range(0, n_k):
        k_offs = kg * BK + offs_k
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + k_offs[None, :] * stride_ak, mask=mask_m[:, None], other=0)
        if EVICT_B:
            b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k_offs[:, None] * stride_bk, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
        else:
            b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k_offs[:, None] * stride_bk, mask=mask_n[None, :], other=0)
        sa = tl.load(sa_ptr + offs_m * stride_sam + kg * stride_sak, mask=mask_m, other=0.0)
        sb = tl.load(sb_ptr + offs_n * stride_sbn + kg * stride_sbk, mask=mask_n, other=0.0)
        p = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
        acc += p * (sa[:, None] * sb[None, :])

    c_offs = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = mask_m[:, None] & mask_n[None, :]
    if ADD_RES:
        res = tl.load(c_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc = acc.to(tl.bfloat16).to(tl.float32) + res
    tl.store(c_ptr + c_offs, acc.to(tl.bfloat16), mask=c_mask)


@triton.jit
def _w8a8_g128_k2_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_sam, stride_sak,
    stride_bn, stride_bk,
    stride_sbn, stride_sbk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr,
    ADD_RES: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
):
    """Experimental: scale A and B in INT32? No, keep exact g128 scaling, test EVEN_MN + BK=128 + preload sa/sb."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, 128)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // 128
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
    sa_ptrs = sa_ptr + offs_m * stride_sam
    sb_ptrs = sb_ptr + offs_n * stride_sbn
    for kg in range(0, n_k):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        sa = tl.load(sa_ptrs)
        sb = tl.load(sb_ptrs)
        p = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
        acc += p * (sa[:, None] * sb[None, :])
        a_ptrs += 128 * stride_ak
        b_ptrs += 128 * stride_bk
        sa_ptrs += stride_sak
        sb_ptrs += stride_sbk
    c_offs = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if ADD_RES:
        res = tl.load(c_ptr + c_offs).to(tl.float32)
        acc = acc.to(tl.bfloat16).to(tl.float32) + res
    tl.store(c_ptr + c_offs, acc.to(tl.bfloat16))


@triton.jit
def _scale_res_i32_bf16(x_ptr, sa_ptr, sb_ptr, out_ptr, M, N, ADD_RES: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    on = pn * BN + tl.arange(0, BN)
    mn = on < N
    sa = tl.load(sa_ptr + pm)
    sb = tl.load(sb_ptr + on, mask=mn, other=0.0)
    x = tl.load(x_ptr + pm.to(tl.int64) * N + on, mask=mn, other=0).to(tl.float32)
    y = x * (sa * sb)
    oo = pm.to(tl.int64) * N + on
    if ADD_RES:
        y = y.to(tl.bfloat16).to(tl.float32) + tl.load(out_ptr + oo, mask=mn, other=0.0).to(tl.float32)
    tl.store(out_ptr + oo, y.to(tl.bfloat16), mask=mn)


def main():
    out = {}
    M = 4096
    shapes = [(8192, 1024, False), (5120, 1024, False), (2048, 2048, True), (1024, 3584, True)]
    for N, K, add_res in shapes:
        aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        sa = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
        bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        sb = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
        # prefill scale layout
        sb_p = sb.t().contiguous().t()
        abf = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
        wbf = torch.empty((N, K), device="cuda", dtype=torch.bfloat16)
        c = torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
        row = {}
        row["cur_g128"] = round(bench(lambda: w8a8_g128_gemm(aq, sa, bq, sb_p, c, add_res=add_res)), 4)

        # Pure BF16 cuBLAS (no dequant) and dequant + cuBLAS
        if add_res:
            row["bf16_mm_only"] = round(bench(lambda: torch.addmm(c, abf, wbf.t(), out=c)), 4)
            row["deq_bf16_mm"] = round(bench(lambda: (
                _deq_g128_i8_bf16_kernel[(triton.cdiv(N * K, 1024),)](bq, sb, wbf, N, K, NG=K // 128, BLOCK=1024, num_warps=4),
                torch.addmm(c, abf, wbf.t(), out=c),
            )), 4)
        else:
            row["bf16_mm_only"] = round(bench(lambda: torch.mm(abf, wbf.t(), out=c)), 4)
            row["deq_bf16_mm"] = round(bench(lambda: (
                _deq_g128_i8_bf16_kernel[(triton.cdiv(N * K, 1024),)](bq, sb, wbf, N, K, NG=K // 128, BLOCK=1024, num_warps=4),
                torch.mm(abf, wbf.t(), out=c),
            )), 4)

        # Fast unmasked g128
        for bm, bn, nw, ns in [(64, 128, 4, 3), (64, 128, 4, 4), (128, 64, 4, 3), (128, 128, 8, 3), (128, 128, 8, 2), (128, 128, 4, 3), (64, 64, 4, 4), (64, 256, 8, 2)]:
            try:
                g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                t = bench(lambda: _w8a8_g128_k2_kernel[g](
                    aq, sa, bq, sb_p, c, M, N, K,
                    aq.stride(0), aq.stride(1), sa.stride(0), sa.stride(1),
                    bq.stride(0), bq.stride(1), sb_p.stride(0), sb_p.stride(1),
                    c.stride(0), c.stride(1), BM=bm, BN=bn, ADD_RES=add_res, num_warps=nw, num_stages=ns,
                ), warmup=3, reps=10)
                row[f"k2_{bm}x{bn}_w{nw}s{ns}"] = round(t, 4)
            except Exception as ex:
                row[f"k2_{bm}x{bn}_w{nw}s{ns}"] = f"E"

        # torch._int_mm chunked=512 / 1024
        bq_t = bq.t()
        sar = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
        sbr = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
        tmp = torch.empty((1024, N), device="cuda", dtype=torch.int32)
        row["int_mm_c1024_only"] = round(bench(lambda: [torch._int_mm(aq[i:i+1024], bq_t, out=tmp) for i in range(0, M, 1024)]), 4)
        row["int_mm_c1024_ep"] = round(bench(lambda: [
            (torch._int_mm(aq[i:i+1024], bq_t, out=tmp),
             _scale_res_i32_bf16[(1024, triton.cdiv(N, 512))](tmp, sar[i:i+1024], sbr, c[i:i+1024], 1024, N, ADD_RES=add_res, BN=512, num_warps=4))
            for i in range(0, M, 1024)
        ]), 4)
        out[f"M{M}_{N}x{K}_r{int(add_res)}"] = row
        best = min((v, k) for k, v in row.items() if isinstance(v, (int, float)))
        print(f"M={M} {N}x{K} r={int(add_res)}  cur={row['cur_g128']:.4f}  bf16={row['bf16_mm_only']:.4f}  deq+bf16={row['deq_bf16_mm']:.4f}  imm_only={row['int_mm_c1024_only']:.4f}  imm+ep={row['int_mm_c1024_ep']:.4f}  best={best[1]}:{best[0]:.4f}", flush=True)
    Path("experiments/results/stage34/bench_prefill_gemm.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
