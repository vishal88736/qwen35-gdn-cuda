"""Interleaved correctness + timing benchmark for Stage 29 kernels:
1) Tensor-Core m16n8k16 MMA win32 flush (FP10 & FP12) vs coalesced scalar flush vs FP16 flush
2) 2-pass exact associative Split-T GDN prefill (P=2, 4, 8) vs 1-pass fused BT=16 (B=1, T=4096; B=2, T=2048)
"""
import ctypes
import sys
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
sys.path.insert(0, str(Path("experiments").resolve()))
from gdnbench.cuda import load_cuda, ptr, stream
from gdn_fused_epilogue import gdn_prefill_fused_gated_q8, make_h64_sign_bf16
from gdn_split_t29 import gdn_prefill_splitt_gated_q8

def paired(fns: dict, warmup=3, reps=10):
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

print("=== 1. Tensor-Core MMA win32 flush (FP10 & FP12) ===", flush=True)
bk = load_cuda(["experiments/.build/compact21/backbone_kernels.cu"], name="bk_s29")
sf_sc = load_cuda(["experiments/s0_fp10_win32.cu"], name="sf_sc_s29")
sf_mm = load_cuda(["experiments/s0_fp10_mma_flush.cu"], name="sf_mm_s29")
bk.gdn_win32_flush_all18_launch.restype = ctypes.c_int
for lib in (sf_sc, sf_mm):
    for fn in ("pack_s0_fp10_launch", "pack_s0_fp12_launch", "gdn_win32_flush_all18_fp10_launch", "gdn_win32_flush_all18_fp12_launch"):
        getattr(lib, fn).restype = ctypes.c_int

def deq_fpn(hi, lo, eb, fmt):
    if fmt == 10:
        lb = torch.stack([(lo >> (2 * b)) & 3 for b in range(4)], dim=-1).view(*hi.shape)
        c = (hi.int() << 2) | lb.int()
        s = (c & 0x200) << 6
        m = c & 0x1FF
        eo = eb.int().view(*hi.shape[:-2], 1, 1) << 5
        return torch.where(m != 0, s | ((m + eo) << 5), torch.zeros_like(m)).to(torch.int16).view(torch.float16).float()
    lb = torch.stack([(lo >> (4 * b)) & 0xF for b in range(2)], dim=-1).view(*hi.shape)
    return (((hi.int() << 4) | lb.int()) << 4).to(torch.int16).view(torch.float16).float()

n_gdn, B, H, D = 18, 32, 16, 128
g = torch.Generator(device="cuda").manual_seed(99)
s0_fp16 = (torch.randn(n_gdn, B, H, D, D, device="cuda", dtype=torch.float16, generator=g) * 0.5).contiguous()
wk = (torch.randn(n_gdn, B, H, 32, D, device="cuda", dtype=torch.float16, generator=g) * 0.1).contiguous()
wu = (torch.randn(n_gdn, B, H, 32, D, device="cuda", dtype=torch.float16, generator=g) * 0.1).contiguous()
wg = -torch.linspace(0.5, 0.01, 32, device="cuda").view(1, 1, 1, 32).expand(n_gdn, B, H, 32).contiguous()
wpos = torch.tensor([31], device="cuda", dtype=torch.int32)

# Verify numerical parity (single layer for fast check)
for fmt, lo_w in ((10, 32), (12, 64)):
    hi_a = torch.empty(1, B, H, D, D, device="cuda", dtype=torch.uint8)
    lo_a = torch.empty(1, B, H, D, lo_w, device="cuda", dtype=torch.uint8)
    eb_a = torch.empty(1, B, H, device="cuda", dtype=torch.uint8)
    getattr(sf_sc, f"pack_s0_fp{fmt}_launch")(ptr(s0_fp16[0]), ptr(hi_a), ptr(lo_a), ptr(eb_a), B * H, stream())
    hi_b, lo_b, eb_b = hi_a.clone(), lo_a.clone(), eb_a.clone()
    assert getattr(sf_sc, f"gdn_win32_flush_all18_fp{fmt}_launch")(ptr(hi_a), ptr(lo_a), ptr(eb_a), ptr(wk[0]), ptr(wu[0]), ptr(wg[0]), ptr(wpos), B, 1, stream()) == 0
    assert getattr(sf_mm, f"gdn_win32_flush_all18_fp{fmt}_launch")(ptr(hi_b), ptr(lo_b), ptr(eb_b), ptr(wk[0]), ptr(wu[0]), ptr(wg[0]), ptr(wpos), B, 1, stream()) == 0
    da, db = deq_fpn(hi_a, lo_a, eb_a, fmt), deq_fpn(hi_b, lo_b, eb_b, fmt)
    rel = ((da - db).norm() / da.norm()).item()
    print(f"  parity fp{fmt} mma vs scalar: rel_l2={rel:.6f}  max_diff={(da-db).abs().max().item():.6f}", flush=True)
    assert rel < 1e-3, rel

# Interleaved timing across all 18 layers for B=32 and B=64 (if fits)
for B_t in (32,):
    s0_t = (torch.randn(n_gdn, B_t, H, D, D, device="cuda", dtype=torch.float16, generator=g) * 0.5).contiguous()
    hi10 = torch.empty(n_gdn, B_t, H, D, D, device="cuda", dtype=torch.uint8)
    lo10 = torch.empty(n_gdn, B_t, H, D, 32, device="cuda", dtype=torch.uint8)
    eb10 = torch.empty(n_gdn, B_t, H, device="cuda", dtype=torch.uint8)
    hi12 = torch.empty(n_gdn, B_t, H, D, D, device="cuda", dtype=torch.uint8)
    lo12 = torch.empty(n_gdn, B_t, H, D, 64, device="cuda", dtype=torch.uint8)
    eb12 = torch.empty(n_gdn, B_t, H, device="cuda", dtype=torch.uint8)
    sf_sc.pack_s0_fp10_launch(ptr(s0_t), ptr(hi10), ptr(lo10), ptr(eb10), n_gdn * B_t * H, stream())
    sf_sc.pack_s0_fp12_launch(ptr(s0_t), ptr(hi12), ptr(lo12), ptr(eb12), n_gdn * B_t * H, stream())
    res = paired({
        "fp16_orig": lambda: bk.gdn_win32_flush_all18_launch(ptr(s0_t), ptr(wk), ptr(wu), ptr(wg), ptr(wpos), B_t, n_gdn, stream()),
        "fp10_scalar": lambda: sf_sc.gdn_win32_flush_all18_fp10_launch(ptr(hi10), ptr(lo10), ptr(eb10), ptr(wk), ptr(wu), ptr(wg), ptr(wpos), B_t, n_gdn, stream()),
        "fp10_mma": lambda: sf_mm.gdn_win32_flush_all18_fp10_launch(ptr(hi10), ptr(lo10), ptr(eb10), ptr(wk), ptr(wu), ptr(wg), ptr(wpos), B_t, n_gdn, stream()),
        "fp12_scalar": lambda: sf_sc.gdn_win32_flush_all18_fp12_launch(ptr(hi12), ptr(lo12), ptr(eb12), ptr(wk), ptr(wu), ptr(wg), ptr(wpos), B_t, n_gdn, stream()),
        "fp12_mma": lambda: sf_mm.gdn_win32_flush_all18_fp12_launch(ptr(hi12), ptr(lo12), ptr(eb12), ptr(wk), ptr(wu), ptr(wg), ptr(wpos), B_t, n_gdn, stream()),
    }, warmup=3, reps=10)
    print(f"  B={B_t} flush 18L: " + "  ".join(f"{k}={v:.3f}ms" for k, v in res.items()), flush=True)

print("\n=== 2. 2-Pass Split-T GDN prefill (interleaved) ===", flush=True)
h64 = make_h64_sign_bf16(torch.device("cuda"))
for B_g, T_g in ((1, 4096), (2, 2048)):
    qkv = (torch.randn(B_g, T_g, 6144, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
    a = (torch.randn(B_g, T_g, 16, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
    b = (torch.randn(B_g, T_g, 16, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
    A_log = (torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2 - 1.0).contiguous()
    dt_b = (torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2).contiguous()
    pk = (torch.randn(B_g * T_g, 8192, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
    nw_t = torch.ones(128, device="cuda", dtype=torch.float32)

    oq_ref = torch.empty(B_g * T_g, 2048, device="cuda", dtype=torch.int8)
    os_ref = torch.empty(B_g * T_g, 16, device="cuda", dtype=torch.float32)
    S_ref = torch.empty(B_g, 16, 128, 128, device="cuda", dtype=torch.float16)
    gdn_prefill_fused_gated_q8(qkv, a, b, A_log, dt_b, pk, nw_t, h64, oq_ref, os_ref, S_ref, 6144, 1e-6)
    y_ref = (oq_ref.float().view(-1, 16, 128) * os_ref.unsqueeze(-1)).view(-1, 2048)

    fns = {
        "1pass": lambda: gdn_prefill_fused_gated_q8(qkv, a, b, A_log, dt_b, pk, nw_t, h64, oq_ref, os_ref, S_ref, 6144, 1e-6),
    }
    for P in (2, 4, 8):
        oq_t = torch.empty_like(oq_ref)
        os_t = torch.empty_like(os_ref)
        S_t = torch.empty_like(S_ref)
        gdn_prefill_splitt_gated_q8(qkv, a, b, A_log, dt_b, pk, nw_t, h64, oq_t, os_t, S_t, 6144, 1e-6, P=P)
        y_t = (oq_t.float().view(-1, 16, 128) * os_t.unsqueeze(-1)).view(-1, 2048)
        yr = ((y_t - y_ref).norm() / y_ref.norm()).item()
        sr = ((S_t.float() - S_ref.float()).norm() / S_ref.float().norm()).item()
        print(f"  parity B={B_g} T={T_g} P={P}: y_rel={yr:.6f}  S_rel={sr:.6f}", flush=True)
        assert yr < 0.01 and sr < 0.01, (yr, sr)
        fns[f"P{P}"] = lambda P=P, oq_t=oq_t, os_t=os_t, S_t=S_t: gdn_prefill_splitt_gated_q8(qkv, a, b, A_log, dt_b, pk, nw_t, h64, oq_t, os_t, S_t, 6144, 1e-6, P=P)

    res = paired(fns, warmup=3, reps=10)
    print(f"  B={B_g} T={T_g:4d} (18L est): " + "  ".join(f"{k}={v:.4f}({v*18:.2f})" for k, v in res.items()), flush=True)
