"""Verify and benchmark fused Tensor-Core KKT + solve_tril (BT=16, 32, 64) vs separate Triton+CUDA path."""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from gdn_prefill import _gdn_kkt_kernel, _solve_lib
from gdnbench.cuda import load_cuda, ptr, stream

lib = load_cuda(["experiments/kkt_solve25.cu"], name="kkt_solve25", extra_flags=("--ptxas-options=-v",))
for bt in (16, 32, 64):
    getattr(lib, f"kkt_solve_{bt}_bf16_launch").restype = ctypes.c_int

report = {}
shapes = [
    (1, 137, 16), (2, 37, 16), (8, 512, 16), (8, 4096, 16), (64, 512, 16),
    (4, 2048, 32), (64, 512, 32), (1, 4096, 64), (1, 16384, 64), (3, 1000, 64),
]

for B, T, BT in shapes:
    H, D = 16, 128
    g = torch.Generator(device="cuda").manual_seed(123 + B + T + BT)
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    A_log = torch.randn(H, device="cuda", dtype=torch.float32, generator=g) * 0.2 - 1.5
    dt_bias = torch.randn(H, device="cuda", dtype=torch.float32, generator=g) * 0.5
    NT = triton.cdiv(T, BT)
    nc = B * H * NT
    M_ref = torch.empty((nc, BT, BT), device="cuda", dtype=torch.bfloat16)
    gc_ref = torch.empty((nc, BT), device="cuda", dtype=torch.float32)
    be_ref = torch.empty((nc, BT), device="cuda", dtype=torch.float32)
    M_fus = torch.empty_like(M_ref)
    gc_fus = torch.empty_like(gc_ref)
    be_fus = torch.empty_like(be_ref)

    solve_fn = getattr(_solve_lib, f"solve_tril_{BT}_bf16_launch")
    fus_fn = getattr(lib, f"kkt_solve_{BT}_bf16_launch")
    nw1 = 1 if BT == 16 else 2

    def run_sep():
        _gdn_kkt_kernel[(NT, B * H)](
            qkv, a, b, A_log, dt_bias, M_ref, gc_ref, be_ref, T, NT,
            qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
            H=H, D=D, BT=BT, num_warps=nw1, num_stages=2,
        )
        assert solve_fn(ptr(M_ref), ctypes.c_int64(nc), stream()) == 0

    def run_fus():
        assert fus_fn(
            ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias),
            ptr(M_fus), ptr(gc_fus), ptr(be_fus),
            ctypes.c_int(T), ctypes.c_int(NT),
            ctypes.c_int64(qkv.stride(0)), ctypes.c_int64(qkv.stride(1)),
            ctypes.c_int64(a.stride(0)), ctypes.c_int64(a.stride(1)),
            ctypes.c_int64(nc), stream(),
        ) == 0

    run_sep()
    run_fus()
    torch.cuda.synchronize()
    m_diff = (M_fus.float() - M_ref.float()).abs().max().item()
    m_rel = ((M_fus.float() - M_ref.float()).norm() / M_ref.float().norm().clamp_min(1e-12)).item()
    gc_diff = (gc_fus - gc_ref).abs().max().item()
    be_diff = (be_fus - be_ref).abs().max().item()
    assert m_rel < 5e-3 and gc_diff < 1e-4 and be_diff < 1e-5, (B, T, BT, m_diff, m_rel, gc_diff, be_diff)

    s_sep, s_fus = [], []
    flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    for it in range(10):
        for mode in (("sep", "fus") if it % 2 else ("fus", "sep")):
            flush.zero_()
            ev0, ev1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            ev0.record()
            (run_sep if mode == "sep" else run_fus)()
            ev1.record()
            ev1.synchronize()
            if it >= 2:
                (s_sep if mode == "sep" else s_fus).append(ev0.elapsed_time(ev1))
    key = f"B{B}_T{T}_BT{BT}"
    report[key] = {
        "sep_ms": s_sep, "fus_ms": s_fus,
        "sep_med": median(s_sep), "fus_med": median(s_fus),
        "speedup": median(s_sep) / median(s_fus),
        "m_max_diff": m_diff, "m_rel_l2": m_rel, "gc_max_diff": gc_diff, "be_max_diff": be_diff,
    }
    print(f"{key:16s} sep={median(s_sep):.4f} ms  fus={median(s_fus):.4f} ms  "
          f"sp={median(s_sep)/median(s_fus):.2f}x  mRel={m_rel:.2e} mMax={m_diff:.4f}", flush=True)
    del flush
    torch.cuda.empty_cache()

Path("experiments/results/kkt_solve25.json").write_text(json.dumps(report, indent=2) + "\n")
