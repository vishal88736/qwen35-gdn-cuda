"""Interleaved paired microbenchmark for Stage 26 decisions (eliminates clock drift)."""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from gdnbench.cuda import load_cuda, ptr, stream
from quant_gemm import _w8a8_g128_gemm_kernel, _w8a8_g128_mlp_swiglu_h128_q8_kernel, _w8a16_g128_gemm_kernel
from gdn_fused_epilogue import gdn_prefill_fused_gated_q8, make_h64_sign_bf16, _gdn_scan_gated_q8_bt16_kernel

_bk = load_cuda(["experiments/.build/compact21/backbone_kernels.cu"], name="bk_s26m")
_bk.w8g128_gemm_a16_launch.restype = ctypes.c_int
_w6 = load_cuda(["experiments/w6_b1_lib.cu"], name="w6_s26m")
for fn in ("w6_down_g64_launch", "w6_up_g64_launch", "w6_out_g64_launch"):
    getattr(_w6, fn).restype = ctypes.c_int
_ks = load_cuda(["experiments/kkt_solve25.cu"], name="ks_s26m")
_ks.kkt_solve_16_bf16_launch.restype = ctypes.c_int

flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)

def paired(fns: dict, warmup=3, reps=10, do_flush=True):
    keys = list(fns.keys())
    times = {k: [] for k in keys}
    for it in range(warmup + reps):
        order = keys if it % 2 == 0 else list(reversed(keys))
        for k in order:
            if do_flush:
                flush.zero_()
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            e0.record()
            fns[k]()
            e1.record()
            e1.synchronize()
            if it >= warmup:
                times[k].append(e0.elapsed_time(e1))
    return {k: median(v) for k, v in times.items()}

out_rep = {}

print("=== 1. W8A8 GEMM M=4096 (interleaved, L2-flushed) ===", flush=True)
out_rep["w8a8_gemm_4096"] = {}
for N, K, old_cfg in [(8192, 1024, (64,128,4,3,8)), (5120, 1024, (64,128,4,3,8)), (1024, 2048, (128,64,4,3,8)), (1024, 3584, (64,128,4,3,8))]:
    M = 4096
    aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    asc = torch.rand(M, K // 128, device="cuda", dtype=torch.float32) * 0.02
    bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    bsc = torch.rand(N, K // 128, device="cuda", dtype=torch.float32) * 0.02
    if K >= 2048:
        bsc = bsc.t().contiguous().t()
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    cfgs = {
        "64x128_w4_s3_g8": (64, 128, 4, 3, 8),
        "64x128_w4_s3_g4": (64, 128, 4, 3, 4),
        "64x128_w4_s3_g1": (64, 128, 4, 3, 1),
        "128x64_w4_s3_g8": (128, 64, 4, 3, 8),
        "128x64_w4_s3_g4": (128, 64, 4, 3, 4),
    }
    fns = {}
    for nm, (BM, BN, nw, ns, gm) in cfgs.items():
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        fns[nm] = lambda BM=BM, BN=BN, nw=nw, ns=ns, gm=gm, grid=grid: _w8a8_g128_gemm_kernel[grid](
            aq, asc, bq, bsc, c, M, N, K,
            aq.stride(0), aq.stride(1), asc.stride(0), asc.stride(1),
            bq.stride(0), bq.stride(1), bsc.stride(0), bsc.stride(1),
            c.stride(0), c.stride(1), BM=BM, BN=BN, BK=128, ADD_RES=False, GROUP_M=gm,
            num_warps=nw, num_stages=ns,
        )
    res = paired(fns, warmup=3, reps=8)
    out_rep["w8a8_gemm_4096"][f"{N}x{K}"] = res
    print(f"  {N:4d}x{K:4d} " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()), flush=True)

print("=== 2. W8A8 MLP M=4096 & M=32768 & M=64 (interleaved, L2-flushed) ===", flush=True)
out_rep["w8a8_mlp"] = {}
h128 = torch.ones(128, 128, device="cuda", dtype=torch.bfloat16)
for M in (64, 4096):
    N, K = 3584, 1024
    aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    asc = torch.rand(M, K // 128, device="cuda", dtype=torch.float32) * 0.02
    wgq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wgs = torch.rand(N, K // 128, device="cuda", dtype=torch.float32).t().contiguous().t() * 0.02
    wuq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wus = torch.rand(N, K // 128, device="cuda", dtype=torch.float32).t().contiguous().t() * 0.02
    oq = torch.empty(M, N, device="cuda", dtype=torch.int8)
    osc = torch.empty(M, N // 128, device="cuda", dtype=torch.float32)
    if M == 64:
        cfgs = {"32x128_w4_s2_g8": (32,128,4,2,8), "64x128_w8_s2_g8": (64,128,8,2,8), "64x128_w8_s3_g4": (64,128,8,3,4)}
    else:
        cfgs = {"64x128_w8_s2_g8": (64,128,8,2,8), "64x128_w8_s3_g8": (64,128,8,3,8), "64x128_w8_s3_g4": (64,128,8,3,4), "64x128_w8_s2_g4": (64,128,8,2,4), "64x128_w8_s2_g1": (64,128,8,2,1)}
    fns = {}
    for nm, (BM, BN, nw, ns, gm) in cfgs.items():
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        fns[nm] = lambda BM=BM, BN=BN, nw=nw, ns=ns, gm=gm, grid=grid: _w8a8_g128_mlp_swiglu_h128_q8_kernel[grid](
            aq, asc, wgq, wgs, wuq, wus, h128, oq, osc, M, N, K,
            aq.stride(0), aq.stride(1), asc.stride(0), asc.stride(1),
            wgq.stride(0), wgq.stride(1), wgs.stride(0), wgs.stride(1),
            oq.stride(0), oq.stride(1), osc.stride(0), osc.stride(1),
            BM=BM, BN=BN, BK=128, GROUP_M=gm, num_warps=nw, num_stages=ns,
        )
    res = paired(fns, warmup=3, reps=8)
    out_rep["w8a8_mlp"][f"M{M}"] = res
    print(f"  M={M:5d} " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()), flush=True)

print("=== 3. W8A16 M=32 tile check (interleaved, L2-flushed) ===", flush=True)
out_rep["w8a16_m32"] = {}
for N, K, cnt, cfgs in [
    (248320, 1024, 1, {"32x32_w4_s3": (32,32,4,3), "32x64_w4_s3": (32,64,4,3), "32x32_w2_s3": (32,32,2,3), "32x32_w4_s4": (32,32,4,4)}),
    (8192, 1024, 18, {"32x64_w4_s2": (32,64,4,2), "32x128_w8_s3": (32,128,8,3), "32x128_w4_s3": (32,128,4,3)}),
    (7168, 1024, 24, {"32x64_w4_s2": (32,64,4,2), "32x64_w8_s2": (32,64,8,2), "32x32_w4_s2": (32,32,4,2)}),
    (5120, 1024, 6, {"32x64_w4_s2": (32,64,4,2), "32x128_w4_s2": (32,128,4,2), "32x64_w2_s2": (32,64,2,2)}),
    (1024, 3584, 24, {"32x64_w4_s3": (32,64,4,3), "16x64_w4_s3": (16,64,4,3)}),
    (1024, 2048, 24, {"32x64_w4_s3": (32,64,4,3), "16x64_w4_s3": (16,64,4,3), "32x32_w4_s3": (32,32,4,3)}),
]:
    x = torch.randn(32, K, device="cuda", dtype=torch.bfloat16) * 0.3
    wq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wsc = torch.rand(N, K // 128, device="cuda", dtype=torch.float32) * 0.02
    o = torch.empty(32, N, device="cuda", dtype=torch.bfloat16)
    fns = {}
    for nm, (BM, BN, nw, ns) in cfgs.items():
        grid = (triton.cdiv(N, BN), triton.cdiv(32, BM))
        fns[nm] = lambda BM=BM, BN=BN, nw=nw, ns=ns, grid=grid: _w8a16_g128_gemm_kernel[grid](
            x, wq, wsc, o, 32, N, K,
            x.stride(0), x.stride(1), wq.stride(0), wq.stride(1), wsc.stride(0), wsc.stride(1), o.stride(0), o.stride(1),
            BM=BM, BN=BN, BK=128, num_warps=nw, num_stages=ns,
        )
    res = paired(fns, warmup=3, reps=8)
    out_rep["w8a16_m32"][f"{N}x{K}"] = res
    print(f"  {N:6d}x{K:4d} (x{cnt:2d}) " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()), flush=True)

print("=== 4. B=1 W6g64 vs W8g128 (out/dn/up, L2-flushed) ===", flush=True)
out_rep["b1_w6"] = {}
for nm, N, K, cnt, fn_name in [("out", 1024, 2048, 24, "w6_out_g64_launch"), ("dn", 1024, 3584, 24, "w6_down_g64_launch"), ("up", 3584, 1024, 24, "w6_up_g64_launch")]:
    x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16) * 0.3
    wq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wsc = torch.rand(N, K // 128, device="cuda", dtype=torch.float32) * 0.02
    lo = torch.randint(0, 255, (N, K // 2), device="cuda", dtype=torch.uint8)
    hi = torch.randint(0, 255, (N, K // 4), device="cuda", dtype=torch.uint8)
    sc = torch.rand(N, K // 64, device="cuda", dtype=torch.float16) * 0.02
    o = torch.empty(1, N, device="cuda", dtype=torch.bfloat16)
    f6 = getattr(_w6, fn_name)
    res = paired({
        "w8": lambda: _bk.w8g128_gemm_a16_launch(ptr(x), ptr(wq), ptr(wsc), ptr(o), 1, N, K, stream()),
        "w6g64": lambda f6=f6: f6(ptr(x), ptr(lo), ptr(hi), ptr(sc), ptr(o), stream()),
    }, warmup=3, reps=12)
    out_rep["b1_w6"][nm] = {**res, "save_x24_x32_ms": (res["w8"] - res["w6g64"]) * cnt * 32}
    print(f"  {nm:3s} ({N}x{K} x{cnt}): w8={res['w8']:.4f}  w6g64={res['w6g64']:.4f}  save32={(res['w8']-res['w6g64'])*cnt*32:.2f}ms", flush=True)

print("=== 5. BF16 vs W8A8 prefill cost for 2 attn layers (N=4096) ===", flush=True)
out_rep["attn_bf16_cost"] = {}
for nm, N, K in [("qkv", 5120, 1024), ("o", 1024, 2048)]:
    M = 4096
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.2
    wt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16).t()
    out_bf = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    asc = torch.rand(M, K // 128, device="cuda", dtype=torch.float32) * 0.02
    bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    bsc = torch.rand(N, K // 128, device="cuda", dtype=torch.float32) * 0.02
    if K >= 2048: bsc = bsc.t().contiguous().t()
    BM, BN, nw, ns = (64, 128, 4, 3) if K == 1024 else (128, 64, 4, 3)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    res = paired({
        "w8a8": lambda: _w8a8_g128_gemm_kernel[grid](aq, asc, bq, bsc, out_bf, M, N, K, aq.stride(0), aq.stride(1), asc.stride(0), asc.stride(1), bq.stride(0), bq.stride(1), bsc.stride(0), bsc.stride(1), out_bf.stride(0), out_bf.stride(1), BM=BM, BN=BN, BK=128, ADD_RES=False, GROUP_M=8, num_warps=nw, num_stages=ns),
        "bf16": lambda: torch.mm(x, wt, out=out_bf),
    }, warmup=3, reps=8)
    out_rep["attn_bf16_cost"][nm] = {**res, "delta_2layers": (res["bf16"] - res["w8a8"]) * 2}
    print(f"  attn_{nm:3s}: w8a8={res['w8a8']:.4f}  bf16={res['bf16']:.4f}  delta_2L={(res['bf16']-res['w8a8'])*2:+.3f}ms", flush=True)

print("=== 6. GDN fused_bt16: orig_kkt+solve vs kkt_solve16 ===", flush=True)
out_rep["gdn_kkt_solve"] = {}
h64 = make_h64_sign_bf16(torch.device("cuda"))
for B, T in [(1, 4096), (8, 512), (2, 2048)]:
    qkv = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16) * 0.2
    a = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    A_log = torch.randn(16, device="cuda", dtype=torch.float32) * 0.2 - 1.0
    dt_bias = torch.randn(16, device="cuda", dtype=torch.float32) * 0.2
    pk = torch.randn(B * T, 8192, device="cuda", dtype=torch.bfloat16) * 0.2
    nw_t = torch.ones(128, device="cuda", dtype=torch.float32)
    oq = torch.empty(B * T, 2048, device="cuda", dtype=torch.int8)
    osc = torch.empty(B * T, 16, device="cuda", dtype=torch.float32)
    S_out = torch.empty(B, 16, 128, 128, device="cuda", dtype=torch.float32)
    NT = triton.cdiv(T, 16)
    n_chunks = B * 16 * NT
    def run_fused_kkt():
        M = torch.empty((n_chunks, 16, 16), device="cuda", dtype=torch.bfloat16)
        gc = torch.empty((n_chunks, 16), device="cuda", dtype=torch.float32)
        be = torch.empty((n_chunks, 16), device="cuda", dtype=torch.float32)
        _ks.kkt_solve_16_bf16_launch(
            ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias),
            ptr(M), ptr(gc), ptr(be),
            T, NT, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1), n_chunks, stream(),
        )
        _gdn_scan_gated_q8_bt16_kernel[(B * 16,)](
            qkv, M, gc, be, pk, nw_t, h64, oq, osc, S_out, T, NT,
            qkv.stride(0), qkv.stride(1), T * pk.stride(0), pk.stride(0),
            T * oq.stride(0), oq.stride(0), T * osc.stride(0), osc.stride(0),
            z_off=6144, eps=1e-6, H=16, D=128, BT=16, BV=64, num_warps=4, num_stages=2,
        )
    res = paired({
        "orig": lambda: gdn_prefill_fused_gated_q8(qkv, a, b, A_log, dt_bias, pk, nw_t, h64, oq, osc, S_out, 6144, 1e-6),
        "fus_kkt": run_fused_kkt,
    }, warmup=3, reps=8, do_flush=False)
    out_rep["gdn_kkt_solve"][f"B{B}_T{T}"] = {**res, "save_18L": (res["orig"] - res["fus_kkt"]) * 18}
    print(f"  B={B} T={T:4d}: orig={res['orig']:.4f}  fus_kkt={res['fus_kkt']:.4f}  save18={(res['orig']-res['fus_kkt'])*18:+.3f}ms", flush=True)

Path("experiments/results/stage26_micro.json").write_text(json.dumps(out_rep, indent=2) + "\n")
