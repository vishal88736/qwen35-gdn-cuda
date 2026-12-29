"""Sweep Triton W8A16 g128 tiles at M=32 (decode_b32_ctx256 — 25% of dev geomean!)."""
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from quant_gemm import _w8a16_g128_gemm_kernel

flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
shapes = [
    (248320, 1024, 1),   # LM head
    (8192, 1024, 18),    # GDN qkvz
    (7168, 1024, 24),    # MLP gate+up
    (5120, 1024, 6),     # Attn qkv
    (1024, 3584, 24),    # MLP down
    (1024, 2048, 24),    # GDN out + Attn o
]
cfgs = [
    (32, 32, 4, 2), (32, 32, 4, 3), (32, 32, 2, 3), (32, 32, 2, 2), (32, 32, 4, 4),
    (32, 64, 4, 2), (32, 64, 4, 3), (32, 64, 8, 2), (32, 64, 2, 2), (32, 64, 2, 3),
    (32, 128, 4, 2), (32, 128, 4, 3), (32, 128, 8, 2), (32, 128, 8, 3),
    (32, 16, 2, 2), (32, 16, 2, 3), (32, 16, 4, 2),
    (16, 32, 2, 3), (16, 64, 4, 2), (16, 64, 4, 3), (16, 128, 4, 2),
]

report = {}
tot_cur = 0.0
tot_best = 0.0
for N, K, count in shapes:
    x = torch.randn(32, K, device="cuda", dtype=torch.bfloat16)
    wq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wsc = torch.rand(N, K // 128, device="cuda", dtype=torch.float32) * 0.02 + 1e-4
    out = torch.empty(32, N, device="cuda", dtype=torch.bfloat16)
    cur_key = "32x32_w4_s3" if N > 65536 else (f"32x64_w4_s{2 if K == 1024 else 3}")
    res = {}
    for BM, BN, nw, ns in cfgs:
        grid = (triton.cdiv(N, BN), triton.cdiv(32, BM))
        def run():
            return _w8a16_g128_gemm_kernel[grid](
                x, wq, wsc, out, 32, N, K,
                x.stride(0), x.stride(1), wq.stride(0), wq.stride(1),
                wsc.stride(0), wsc.stride(1), out.stride(0), out.stride(1),
                BM=BM, BN=BN, BK=128, num_warps=nw, num_stages=ns,
            )
        try:
            comp = run()
            torch.cuda.synchronize()
            ms = []
            for it in range(10):
                flush.zero_()
                e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                e0.record(); run(); e1.record(); e1.synchronize()
                if it >= 2: ms.append(e0.elapsed_time(e1))
            bytes_rw = N * K + N * (K // 128) * 4 + 32 * K * 2 + 32 * N * 2
            res[f"{BM}x{BN}_w{nw}_s{ns}"] = {
                "med": median(ms), "gb_s": (bytes_rw / 1e9) / (median(ms) / 1e3),
                "regs": comp.n_regs, "spills": comp.n_spills,
            }
        except Exception:
            pass
    top = sorted(res.items(), key=lambda kv: kv[1]["med"])[:5]
    cur_ms = res[cur_key]["med"]
    best_ms = top[0][1]["med"]
    tot_cur += cur_ms * count
    tot_best += best_ms * count
    print(f"N={N:6d} K={K:4d} x{count:2d} cur={cur_key}({cur_ms:.4f},{res[cur_key]['gb_s']:.0f}GB/s) -> "
          f"best={top[0][0]}({best_ms:.4f},{top[0][1]['gb_s']:.0f}GB/s)  sp={cur_ms/best_ms:.3f}x", flush=True)
    print("  top5:", [(k, round(v["med"], 4), f"{v['gb_s']:.0f}GB/s", f"r{v['regs']}s{v['spills']}") for k, v in top], flush=True)
    report[f"{N}x{K}"] = res

print(f"\nTOTAL W8A16 M=32/step: cur={tot_cur:.3f} ms  best={tot_best:.3f} ms  saving={(tot_cur-tot_best):.3f} ms/step ({(tot_cur-tot_best)*32:.1f} ms/32steps)", flush=True)
Path("experiments/results/w8a16_m32_tune.json").write_text(json.dumps(report, indent=2) + "\n")
