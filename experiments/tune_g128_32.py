"""Sweep tile configs for EXACT group-128 W8A8 GEMM and fused MLP (zero accuracy change)."""
import json
import statistics as st
import sys
from pathlib import Path

import torch
import triton
sys.path.insert(0, "my_submission")
from quant_gemm import _w8a8_g128_gemm_kernel, _w8a8_g128_mlp_swiglu_h128_q8_kernel


def bench(fn, reps=12, warmup=4):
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


def main():
    h128 = torch.ones((128, 128), device="cuda", dtype=torch.bfloat16)
    rep = {}
    cfgs = [
        (64, 128, 4, 3),
        (64, 128, 4, 4),
        (64, 128, 8, 3),
        (128, 64, 4, 3),
        (128, 64, 4, 4),
        (128, 128, 4, 2),
        (128, 128, 4, 3),
        (128, 128, 8, 2),
        (128, 128, 8, 3),
        (128, 128, 8, 4),
        (64, 256, 8, 3),
        (256, 64, 8, 3),
        (128, 256, 8, 2),
        (128, 256, 8, 3),
    ]
    for M in (4096, 32768):
        rep[f"M{M}"] = {}
        for N, K in ((8192, 1024), (2048, 2048), (5120, 1024), (1024, 3584)):
            aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
            bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
            sa = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
            sb = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
            out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            best = None
            cur_ms = None
            for idx, (bm, bn, nw, ns) in enumerate(cfgs):
                try:
                    g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                    t = bench(lambda: _w8a8_g128_gemm_kernel[g](
                        aq, sa, bq, sb, out, M, N, K, K, 1, K // 128, 1, K, 1, K // 128, 1, N, 1,
                        BM=bm, BN=bn, BK=128, ADD_RES=False, num_warps=nw, num_stages=ns,
                    ))
                    if idx == 0 or (K == 2048 and (bm, bn, nw, ns) == (128, 64, 4, 3)):
                        cur_ms = t
                    if best is None or t < best[0]:
                        best = (round(t, 3), f"{bm}x{bn}_w{nw}_s{ns}")
                except Exception:
                    pass
            rep[f"M{M}"][f"{N}x{K}"] = dict(cur=round(cur_ms, 3) if cur_ms else None, best=best)
            print(f"GEMM M={M} {N}x{K}: cur={cur_ms:.3f} best={best}", flush=True)
        # MLP fused gate+up+SwiGLU+H128 (BN fixed at 128 for H_128!)
        N, K = 3584, 1024
        aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        wg = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        wu = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        sa = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
        sg = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
        oq = torch.empty((M, N), device="cuda", dtype=torch.int8)
        os_ = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
        best_m = None
        for bm, nw, ns in [(64, 4, 2), (64, 4, 3), (64, 8, 2), (64, 8, 3), (64, 8, 4), (128, 8, 2), (128, 8, 3), (128, 4, 2)]:
            try:
                g = (triton.cdiv(M, bm) * triton.cdiv(N, 128),)
                t = bench(lambda: _w8a8_g128_mlp_swiglu_h128_q8_kernel[g](
                    aq, sa, wg, sg, wu, sg, h128, oq, os_, M, N, K,
                    K, 1, K // 128, 1, K, 1, K // 128, 1, N, 1, N // 128, 1,
                    BM=bm, BN=128, BK=128, num_warps=nw, num_stages=ns,
                ))
                if best_m is None or t < best_m[0]:
                    best_m = (round(t, 3), f"{bm}x128_w{nw}_s{ns}")
            except Exception as ex:
                print("mlp err", bm, nw, ns, ex)
        rep[f"M{M}"]["mlp_fused_3584x1024"] = best_m
        print(f"MLP  M={M} 3584x1024: best={best_m}", flush=True)
    Path("experiments/results/stage32/tune_g128.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
