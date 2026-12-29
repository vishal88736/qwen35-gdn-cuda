"""Sweep W8A8 prefill GEMM and fused SwiGLU-H128-Q8 tiles + inspect register/spill counts on RTX 4050."""
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from quant_gemm import _w8a8_g128_gemm_kernel, _w8a8_g128_mlp_swiglu_h128_q8_kernel

report = {"gemm": {}, "mlp": {}}

def make_gemm_inputs(M, N, K):
    g = torch.Generator(device="cuda").manual_seed(71 + M + N + K)
    aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8, generator=g)
    asc = torch.rand((M, K // 128), device="cuda", dtype=torch.float32, generator=g) * 0.02 + 1e-4
    bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8, generator=g)
    bsc = (torch.rand((K // 128, N), device="cuda", dtype=torch.float32, generator=g) * 0.02 + 1e-4).t()
    out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    return aq, asc, bq, bsc, out

def bench_gemm(M, N, K, configs):
    aq, asc, bq, bsc, out = make_gemm_inputs(M, N, K)
    # Reference from current default
    res = {}
    ref = None
    flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    for BM, BN, nw, ns, gm in configs:
        name = f"{BM}x{BN}_w{nw}_s{ns}_g{gm}"
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        def run(o=out):
            return _w8a8_g128_gemm_kernel[grid](
                aq, asc, bq, bsc, o, M, N, K,
                aq.stride(0), aq.stride(1), asc.stride(0), asc.stride(1),
                bq.stride(0), bq.stride(1), bsc.stride(0), bsc.stride(1),
                o.stride(0), o.stride(1),
                BM=BM, BN=BN, BK=128, ADD_RES=False, GROUP_M=gm,
                num_warps=nw, num_stages=ns,
            )
        try:
            comp = run()
            torch.cuda.synchronize()
            if ref is None:
                ref = out.clone()
            else:
                assert torch.allclose(out, ref, rtol=1e-2, atol=1e-2)
            samples = []
            for it in range(10):
                flush.zero_()
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                run()
                b.record()
                b.synchronize()
                if it >= 2:
                    samples.append(a.elapsed_time(b))
            res[name] = {
                "ms": samples, "med": median(samples),
                "regs": comp.n_regs, "spills": comp.n_spills, "shared": comp.metadata.shared,
            }
        except Exception as e:
            res[name] = {"error": str(e)[:120]}
    ok = {k: v for k, v in res.items() if "med" in v}
    top = sorted(ok.items(), key=lambda kv: kv[1]["med"])[:5]
    print(f"GEMM M={M:5d} N={N:4d} K={K:4d}:", [(k, round(v["med"], 4), f"r{v['regs']}s{v['spills']}") for k, v in top], flush=True)
    report["gemm"][f"{M}x{N}x{K}"] = res

gemm_cfgs = [
    (64, 128, 4, 3, 8), (64, 128, 4, 4, 8), (64, 128, 8, 3, 8), (64, 128, 8, 4, 8),
    (128, 64, 4, 3, 8), (128, 64, 4, 4, 8), (128, 64, 8, 3, 8),
    (128, 128, 4, 2, 8), (128, 128, 4, 3, 8), (128, 128, 8, 2, 8), (128, 128, 8, 3, 8), (128, 128, 8, 4, 8),
    (64, 64, 4, 3, 8), (64, 64, 4, 4, 8),
    (64, 128, 4, 3, 4), (128, 128, 8, 3, 4), (128, 256, 8, 3, 8),
]
for M in (4096, 32768):
    for N, K in ((8192, 1024), (5120, 1024), (1024, 2048), (1024, 3584)):
        bench_gemm(M, N, K, gemm_cfgs)

# Fused MLP gate+up + SwiGLU + H128 + Q8
h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
for _ in range(7):
    h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
h_sign = h.to(torch.bfloat16).contiguous()

def bench_mlp(M, configs):
    N, K = 3584, 1024
    g = torch.Generator(device="cuda").manual_seed(91 + M)
    aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8, generator=g)
    asc = torch.rand((M, K // 128), device="cuda", dtype=torch.float32, generator=g) * 0.02 + 1e-4
    wg = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8, generator=g)
    wu = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8, generator=g)
    sg = (torch.rand((K // 128, N), device="cuda", dtype=torch.float32, generator=g) * 0.02 + 1e-4).t()
    su = (torch.rand((K // 128, N), device="cuda", dtype=torch.float32, generator=g) * 0.02 + 1e-4).t()
    oq = torch.empty((M, N), device="cuda", dtype=torch.int8)
    os_ = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
    flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    res = {}
    for BM, BN, nw, ns, gm in configs:
        name = f"{BM}x{BN}_w{nw}_s{ns}_g{gm}"
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        def run():
            return _w8a8_g128_mlp_swiglu_h128_q8_kernel[grid](
                aq, asc, wg, sg, wu, su, h_sign, oq, os_, M, N, K,
                aq.stride(0), aq.stride(1), asc.stride(0), asc.stride(1),
                wg.stride(0), wg.stride(1), sg.stride(0), sg.stride(1),
                oq.stride(0), oq.stride(1), os_.stride(0), os_.stride(1),
                BM=BM, BN=BN, BK=128, GROUP_M=gm, num_warps=nw, num_stages=ns,
            )
        try:
            comp = run()
            torch.cuda.synchronize()
            samples = []
            for it in range(10):
                flush.zero_()
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                run()
                b.record()
                b.synchronize()
                if it >= 2:
                    samples.append(a.elapsed_time(b))
            res[name] = {
                "ms": samples, "med": median(samples),
                "regs": comp.n_regs, "spills": comp.n_spills, "shared": comp.metadata.shared,
            }
        except Exception as e:
            res[name] = {"error": str(e)[:120]}
    ok = {k: v for k, v in res.items() if "med" in v}
    top = sorted(ok.items(), key=lambda kv: kv[1]["med"])[:5]
    print(f"MLP  M={M:5d}:", [(k, round(v["med"], 4), f"r{v['regs']}s{v['spills']}") for k, v in top], flush=True)
    report["mlp"][f"M{M}"] = res

mlp_cfgs = [
    (64, 128, 8, 2, 8), (64, 128, 8, 3, 8), (64, 128, 8, 4, 8),
    (64, 128, 4, 2, 8), (64, 128, 4, 3, 8), (64, 128, 4, 4, 8),
    (32, 128, 4, 2, 8), (32, 128, 4, 3, 8), (32, 128, 4, 4, 8),
    (128, 128, 8, 2, 8), (128, 128, 8, 3, 8), (128, 128, 4, 2, 8),
    (64, 128, 8, 3, 4), (32, 128, 4, 3, 4), (64, 128, 8, 2, 1),
]
for M in (64, 4096, 32768):
    bench_mlp(M, mlp_cfgs)

Path("experiments/results/gemm_tune25.json").write_text(json.dumps(report, indent=2) + "\n")
