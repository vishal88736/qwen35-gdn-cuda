"""Sweep 1-pass GDN fused gated_q8 (BT=16/32/64, nw=4/8, ns=1/2/3) + BV=32 2-step vs gdn_prefill_fast + gnorm on B=1, T=4096 and B=8, T=512."""
import ctypes
import sys
from pathlib import Path
from statistics import median

import torch
import triton

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from gdnbench.cuda import load_cuda, ptr, stream
from gdn_prefill import _gdn_kkt_kernel, _solve_lib, gdn_prefill_fast
from gdn_fused_epilogue import _gdn_scan_gated_q8_bt16_kernel, make_h64_sign_bf16

_bk = load_cuda(["experiments/.build/compact21/backbone_kernels.cu"], name="bk_gsw")
_bk.gated_rmsnorm_strided_q8_g128_launch.restype = ctypes.c_int

def paired(fns: dict, warmup=3, reps=8):
    keys = list(fns.keys())
    ts = {k: [] for k in keys}
    for it in range(warmup + reps):
        order = keys if it % 2 == 0 else list(reversed(keys))
        for k in order:
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            e0.record(); fns[k](); e1.record(); e1.synchronize()
            if it >= warmup:
                ts[k].append(e0.elapsed_time(e1))
    return {k: median(v) for k, v in ts.items()}

for B, T in ((1, 4096), (8, 512)):
    H, D = 16, 128
    qkv = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16) * 0.2
    a = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    A_log = torch.full((16,), -2.0, device="cuda")
    dt = torch.randn(16, device="cuda") * 0.2
    pk = torch.randn(B * T, 8192, device="cuda", dtype=torch.bfloat16) * 0.2
    nw_t = torch.ones(128, device="cuda")
    h64 = make_h64_sign_bf16(torch.device("cuda"))
    oq = torch.empty(B * T, 2048, device="cuda", dtype=torch.int8)
    osc = torch.empty(B * T, 16, device="cuda")
    S_out = torch.empty(B, H, D, D, device="cuda", dtype=torch.float16)

    # Precompute kkt+solve per BT
    prep = {}
    for bt in (16, 32, 64):
        NT = triton.cdiv(T, bt)
        nc = B * H * NT
        A = torch.empty((nc, bt, bt), device="cuda", dtype=torch.bfloat16)
        gc = torch.empty((nc, bt), device="cuda")
        be = torch.empty((nc, bt), device="cuda")
        _gdn_kkt_kernel[(NT, B * H)](qkv, a, b, A_log, dt, A, gc, be, T, NT, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1), H=H, D=D, BT=bt, num_warps=2 if bt >= 32 else 1, num_stages=2)
        if bt == 64: _solve_lib.solve_tril_64_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
        elif bt == 32: _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
        else: _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
        prep[bt] = (NT, A, gc, be)

    fns = {}
    meta = {}
    for bt, nw, ns in [
        (16, 4, 1), (16, 4, 2), (16, 4, 3), (16, 8, 1), (16, 8, 2),
        (32, 4, 1), (32, 4, 2), (32, 8, 1), (32, 8, 2),
        (64, 4, 1), (64, 8, 1),
    ]:
        NT, A, gc, be = prep[bt]
        nm = f"bt{bt}_w{nw}_s{ns}"
        try:
            k = _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
                qkv, A, gc, be, pk, nw_t, h64, oq, osc, S_out, T, NT,
                qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16,
                z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64, num_warps=nw, num_stages=ns,
            )
            torch.cuda.synchronize()
            meta[nm] = (k.n_regs, k.n_spills)
            fns[nm] = lambda bt=bt, nw=nw, ns=ns, NT=NT, A=A, gc=gc, be=be: _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
                qkv, A, gc, be, pk, nw_t, h64, oq, osc, S_out, T, NT,
                qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16,
                z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64, num_warps=nw, num_stages=ns,
            )
        except Exception as e:
            print(f"  skip {nm}: {e}", flush=True)

    res = paired(fns, warmup=2, reps=8)
    print(f"\n=== B={B}, T={T} scan-only (current bt16_w4_s2={res.get('bt16_w4_s2', 0):.4f} ms) ===", flush=True)
    for nm, ms in sorted(res.items(), key=lambda x: x[1]):
        r, sp = meta[nm]
        print(f"  {nm:12s} {ms:.4f} ms (18L={ms*18:5.2f}, save={(res['bt16_w4_s2']-ms)*18:+5.2f} ms)  regs={r:3d} spills={sp}", flush=True)
