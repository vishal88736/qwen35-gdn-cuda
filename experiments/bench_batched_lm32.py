"""Microbenchmark & parity check for batched W4g64 / W5g64 / W6g64 vs W8A8 / W8A16."""
import json
import statistics as st
import sys
from pathlib import Path

import torch
sys.path.insert(0, "my_submission")
sys.path.insert(0, "experiments")

from gdnbench import load_dims
from gdnbench.weights import load_weights
from backbone import (
    _make_hadamard_128,
    _rotate_and_quantize_i8_g128,
    _rotate_and_quantize_w4_g64,
    _rotate_and_quantize_w5_g64_split,
    _rotate_and_quantize_w6_g64_split,
)
from quant_gemm import quantize_weight_i8_g128, w8a8_g128_gemm, w8a16_g128_gemm
from batched_lm32 import quantize_eo_i8_g64, w4g64_a8g64_gemm, w5g64_a8g64_gemm, w6g64_a8g64_gemm


def bench(fn, reps=30, warmup=10):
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


def rel_l2(a, b):
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


def main():
    w = load_weights()
    embed = w["embed_tokens.weight"]
    h128 = _make_hadamard_128(embed.device)
    lm_q, lm_sc = quantize_weight_i8_g128(embed)
    w4_q, w4_sc = _rotate_and_quantize_w4_g64(embed, h128)
    w5_lo, w5_hi, w5_sc = _rotate_and_quantize_w5_g64_split(embed, h128)
    del w

    out_report = {}
    for B in (32, 64):
        g = torch.Generator(device="cuda").manual_seed(42 + B)
        x = torch.randn((B, 1024), device="cuda", dtype=torch.bfloat16, generator=g)
        x_rot = (x.float().view(B, 8, 128) @ h128).view(B, 1024).to(torch.bfloat16).contiguous()
        ref = torch.mm(x, embed.t())
        out = torch.empty((B, embed.shape[0]), device="cuda", dtype=torch.bfloat16)

        # Baseline W8A8 or W8A16
        xg = x.float().view(B, 8, 128)
        x_sc = xg.abs().amax(-1).clamp_min(1e-12) / 127.0
        x_q = (xg / x_sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(B, 1024).contiguous()

        qe, qo, sa, sx = quantize_eo_i8_g64(x_rot, compute_sum=True)

        row = {}
        t_w8a8 = bench(lambda: w8a8_g128_gemm(x_q, x_sc, lm_q, lm_sc, out))
        row["w8a8"] = dict(ms=round(t_w8a8, 4), rel_l2=round(rel_l2(out, ref), 5))
        t_w8a16 = bench(lambda: w8a16_g128_gemm(x, lm_q, lm_sc, out))
        row["w8a16"] = dict(ms=round(t_w8a16, 4), rel_l2=round(rel_l2(out, ref), 5))

        for name, fn_mk in (
            ("w5", lambda bm, bn, nw, ns, usx: (lambda: w5g64_a8g64_gemm(qe, qo, sa, sx, w5_lo, w5_hi, w5_sc, out, bm, bn, nw, ns, usx))),
            ("w4", lambda bm, bn, nw, ns, usx: (lambda: w4g64_a8g64_gemm(qe, qo, sa, sx, w4_q, w4_sc, out, bm, bn, nw, ns, usx))),
        ):
            best = None
            cfgs = (
                [(32, 32, 4, 2, True), (32, 64, 4, 2, True), (32, 64, 4, 3, True), (32, 64, 4, 3, False), (32, 128, 4, 3, True), (32, 128, 8, 3, True)]
                if B == 32
                else [(64, 32, 4, 3, True), (64, 64, 4, 3, True), (64, 64, 4, 3, False), (64, 64, 4, 4, True), (64, 128, 4, 2, True), (64, 128, 8, 2, True), (64, 128, 8, 3, True)]
            )
            for bm, bn, nw, ns, usx in cfgs:
                try:
                    t = bench(fn_mk(bm, bn, nw, ns, usx), reps=20, warmup=6)
                    e = rel_l2(out, ref)
                    print(f"B={B} {name} {bm}x{bn} w{nw} s{ns} sx={int(usx)}: {t:.4f} ms  rel_l2={e:.5f}", flush=True)
                    if best is None or t < best["ms"]:
                        best = dict(ms=round(t, 4), cfg=f"{bm}x{bn}_w{nw}_s{ns}_sx{int(usx)}", rel_l2=round(e, 5))
                except Exception as ex:
                    print(f"B={B} {name} {bm}x{bn} w{nw} s{ns} sx={int(usx)}: ERR {ex}", flush=True)
            row[name] = best
        t_q = bench(lambda: quantize_eo_i8_g64(x_rot, qe, qo, sa, sx, compute_sum=True))
        row["quant_ms"] = round(t_q, 4)
        out_report[f"B{B}"] = row
        print(f"SUMMARY B={B}: {row}", flush=True)
    Path("experiments/results/stage32/batched_lm_bench.json").write_text(json.dumps(out_report, indent=2))


if __name__ == "__main__":
    main()
