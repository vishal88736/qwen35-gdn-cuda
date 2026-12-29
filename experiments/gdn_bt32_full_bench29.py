"""Benchmark full KKT + solve + fused scan for BT=16 vs BT=32 (and KKT nw sweep) + numerical parity."""
import ctypes
import sys
from pathlib import Path
from statistics import median

import torch
import triton

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from gdnbench.cuda import load_cuda, ptr, stream
from gdn_prefill import _gdn_kkt_kernel, _solve_lib
from gdn_fused_epilogue import _gdn_scan_gated_q8_bt16_kernel, make_h64_sign_bf16


def bench(fns: dict, warmup=3, reps=10):
    keys = list(fns.keys())
    ts = {k: [] for k in keys}
    for it in range(warmup + reps):
        order = keys if it % 2 == 0 else list(reversed(keys))
        for k in order:
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            e0.record()
            fns[k]()
            e1.record()
            e1.synchronize()
            if it >= warmup:
                ts[k].append(e0.elapsed_time(e1))
    return {k: median(v) for k, v in ts.items()}


def run_cfg(qkv, a, b, A_log, dt, pk, nw_t, h64, oq, osc, S_out, bt, kkt_nw, scan_nw, scan_ns):
    B, T, _ = qkv.shape
    H, D = 16, 128
    NT = triton.cdiv(T, bt)
    nc = B * H * NT
    A = torch.empty((nc, bt, bt), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((nc, bt), device=qkv.device, dtype=torch.float32)
    be = torch.empty((nc, bt), device=qkv.device, dtype=torch.float32)
    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt, A, gc, be, T, NT,
        qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
        H=H, D=D, BT=bt, num_warps=kkt_nw, num_stages=2,
    )
    if bt == 32:
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
    else:
        err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
    assert err == 0
    _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
        qkv, A, gc, be, pk, nw_t, h64, oq, osc, S_out, T, NT,
        qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16,
        z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64,
        num_warps=scan_nw, num_stages=scan_ns,
    )


def main():
    torch.manual_seed(7)
    H, D = 16, 128
    h64 = make_h64_sign_bf16(torch.device("cuda"))
    nw_t = torch.ones(128, device="cuda")

    for B, T in ((1, 4096), (1, 1024), (1, 512), (2, 2048), (8, 512)):
        qkv = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16) * 0.2
        a = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
        b = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
        A_log = torch.full((16,), -2.0, device="cuda")
        dt = torch.randn(16, device="cuda") * 0.2
        pk = torch.randn(B * T, 8192, device="cuda", dtype=torch.bfloat16) * 0.2
        oq = torch.empty(B * T, 2048, device="cuda", dtype=torch.int8)
        osc = torch.empty(B * T, 16, device="cuda")
        S_out = torch.empty(B, H, D, D, device="cuda", dtype=torch.float16)

        cfgs = [
            ("bt16_k1_w4s2", 16, 1, 4, 2),
            ("bt16_k1_w4s3", 16, 1, 4, 3),
            ("bt32_k2_w8s2", 32, 2, 8, 2),
            ("bt32_k4_w8s2", 32, 4, 8, 2),
            ("bt32_k1_w8s2", 32, 1, 8, 2),
            ("bt32_k2_w8s3", 32, 2, 8, 3),
        ]
        fns = {}
        for nm, bt, knw, snw, sns in cfgs:
            try:
                run_cfg(qkv, a, b, A_log, dt, pk, nw_t, h64, oq, osc, S_out, bt, knw, snw, sns)
                torch.cuda.synchronize()
                fns[nm] = (lambda bt=bt, knw=knw, snw=snw, sns=sns:
                           run_cfg(qkv, a, b, A_log, dt, pk, nw_t, h64, oq, osc, S_out, bt, knw, snw, sns))
            except Exception as e:
                print(f"  skip {nm} on {B}x{T}: {e}", flush=True)

        # Warmup and interleaved full bench
        res = bench(fns, warmup=3, reps=10)
        base = res["bt16_k1_w4s2"]
        print(f"\n=== FULL KKT+solve+scan B={B}, T={T} (base bt16_k1_w4s2={base:.4f} ms) ===", flush=True)
        for nm, ms in sorted(res.items(), key=lambda x: x[1]):
            print(f"  {nm:16s} {ms:.4f} ms  18L={ms*18:5.2f} ms  save={(base-ms)*18:+6.2f} ms  ({base/ms:.4f}x)", flush=True)

    # Parity check on non-multiple T=130 and T=512
    for B, T in ((1, 130), (1, 512)):
        qkv = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16) * 0.2
        a = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
        b = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
        A_log = torch.full((16,), -2.0, device="cuda")
        dt = torch.randn(16, device="cuda") * 0.2
        pk = torch.randn(B * T, 8192, device="cuda", dtype=torch.bfloat16) * 0.2
        oq16 = torch.empty(B * T, 2048, device="cuda", dtype=torch.int8)
        os16 = torch.empty(B * T, 16, device="cuda")
        S16 = torch.empty(B, H, D, D, device="cuda", dtype=torch.float16)
        oq32 = torch.empty_like(oq16)
        os32 = torch.empty_like(os16)
        S32 = torch.empty_like(S16)
        run_cfg(qkv, a, b, A_log, dt, pk, nw_t, h64, oq16, os16, S16, 16, 1, 4, 2)
        run_cfg(qkv, a, b, A_log, dt, pk, nw_t, h64, oq32, os32, S32, 32, 2, 8, 2)
        y16 = (oq16.view(B * T, 16, 128).float() * os16[..., None]).view(B * T, 2048)
        y32 = (oq32.view(B * T, 16, 128).float() * os32[..., None]).view(B * T, 2048)
        rel_y = (y32 - y16).norm() / y16.norm().clamp_min(1e-6)
        rel_s = (S32.float() - S16.float()).norm() / S16.float().norm().clamp_min(1e-6)
        print(f"PARITY B={B},T={T}: y_rel_l2={rel_y.item():.6f}  S_rel_l2={rel_s.item():.6f}  "
              f"S_max={float((S32.float()-S16.float()).abs().max()):.6f}", flush=True)


if __name__ == "__main__":
    main()
