"""Test mathematically exact Triton W8A16 optimizations at M=32:
1) eviction_policy='evict_first' on w_q and w_sc loads
2) factor ws[None, :] out of tl.dot(x, w.to(tl.bfloat16)) (4x fewer FP32 muls + less reg pressure!)
"""
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

@triton.jit
def _w8a16_opt_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_wsn, stride_wsk, stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVICT: tl.constexpr, FACTOR_WS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
    for kg in range(0, n_k):
        k_offs = kg * BK + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
        if EVICT:
            w = tl.load(w_ptr + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
            ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptr + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk, mask=mask_n[None, :], other=0)
            ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0)
        if FACTOR_WS:
            p = tl.dot(x, w.to(tl.bfloat16), out_dtype=tl.float32)
            acc += p * ws[None, :]
        else:
            w_bf = (w.to(tl.float32) * ws[None, :]).to(tl.bfloat16)
            acc += tl.dot(x, w_bf, out_dtype=tl.float32)
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])

flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
shapes = [(248320, 1024, 1), (8192, 1024, 18), (7168, 1024, 24), (5120, 1024, 6), (1024, 3584, 24), (1024, 2048, 24)]
report = {}
totals = {k: 0.0 for k in ("orig", "evict", "factor", "both", "both_w2", "both_128", "both_64w8")}
for N, K, count in shapes:
    g = torch.Generator(device="cuda").manual_seed(77 + N + K)
    x = torch.randn(32, K, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    wq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8, generator=g)
    wsc = torch.rand(N, K // 128, device="cuda", dtype=torch.float32, generator=g) * 0.02 + 1e-4
    out = torch.empty(32, N, device="cuda", dtype=torch.bfloat16)
    base_bn = 32 if N > 65536 else 64
    base_ns = 3 if (N > 65536 or K > 1024) else 2
    variants = {
        "orig": (32, base_bn, 4, base_ns, False, False),
        "evict": (32, base_bn, 4, base_ns, True, False),
        "factor": (32, base_bn, 4, base_ns, False, True),
        "both": (32, base_bn, 4, base_ns, True, True),
        "both_w2": (32, 64, 2, 2, True, True),
        "both_128": (32, 128, 4, 2, True, True),
        "both_64w8": (32, 64, 8, 2, True, True),
    }
    ref = None
    row = {}
    for nm, (BM, BN, nw, ns, ev, fac) in variants.items():
        grid = (triton.cdiv(N, BN), triton.cdiv(32, BM))
        def run():
            return _w8a16_opt_kernel[grid](
                x, wq, wsc, out, 32, N, K,
                x.stride(0), x.stride(1), wq.stride(0), wq.stride(1),
                wsc.stride(0), wsc.stride(1), out.stride(0), out.stride(1),
                BM=BM, BN=BN, BK=128, EVICT=ev, FACTOR_WS=fac, num_warps=nw, num_stages=ns,
            )
        comp = run()
        torch.cuda.synchronize()
        if ref is None: ref = out.clone()
        else:
            rel = ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
            assert rel < 1e-2, (N, K, nm, rel)
        ms = []
        for it in range(10):
            flush.zero_()
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            e0.record(); run(); e1.record(); e1.synchronize()
            if it >= 2: ms.append(e0.elapsed_time(e1))
        bytes_rw = N * K + N * (K // 128) * 4 + 32 * K * 2 + 32 * N * 2
        row[nm] = {"med": median(ms), "gb_s": (bytes_rw / 1e9) / (median(ms) / 1e3), "regs": comp.n_regs, "spills": comp.n_spills}
        totals[nm] += median(ms) * count
    print(f"N={N:6d} K={K:4d}: " + " | ".join(f"{k}:{row[k]['med']:.4f}({row[k]['gb_s']:.0f})" for k in ("orig", "evict", "factor", "both", "both_w2", "both_128", "both_64w8")), flush=True)
    report[f"{N}x{K}"] = row
print("TOTAL/step:", {k: round(v, 3) for k, v in totals.items()}, flush=True)
print("TOTAL*32:", {k: round(v * 32, 2) for k, v in totals.items()}, flush=True)
Path("experiments/results/w8a16_m32_opt.json").write_text(json.dumps(report, indent=2) + "\n")
