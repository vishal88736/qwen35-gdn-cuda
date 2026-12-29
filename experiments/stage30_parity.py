"""Verify Stage 30 adaptive Split-T (P=3, P=4) and FLA (BT=64) parity & non-multiple edge shapes."""
import importlib.util
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(".").resolve()))
from gdnbench.cuda import ptr

def load_mod(sub_name):
    p = Path("experiments/.build") / sub_name / "gdn_fused_epilogue.py"
    sys.path.insert(0, str(p.parent.resolve()))
    spec = importlib.util.spec_from_file_location(f"gf_{sub_name}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    return mod

m29 = load_mod("stage29_w5_k512_dn_fp12")
m30_p3 = load_mod("stage30_splitt_p3_test")
m30_p4 = load_mod("stage30_splitt_p4_test")
m30_f64 = load_mod("stage30_fla_bt64_test")
m30_prod = load_mod("stage30_splitt_bt32")

# Verify adaptive P logic across simulated SM counts without touching GPU
def sim_p(sms, B, T):
    return min(4, max(1, sms // (B * 16))) if (sms >= 48 and T >= 4096) else 1

print("=== Adaptive P simulation ===")
for sms, lbl in ((20, "RTX4050"), (58, "L4"), (142, "L40S")):
    vals = {f"{B}x{T}": sim_p(sms, B, T) for B, T in ((1, 512), (1, 4096), (1, 16384), (2, 4096), (4, 4096), (8, 512), (8, 4096))}
    print(f"  {lbl:8s} ({sms:3d} SMs): {vals}")

H, D = 16, 128
h64 = m29.make_h64_sign_bf16(torch.device("cuda"))
nw = torch.ones(128, device="cuda")

print("\n=== Direct kernel parity vs stage29 1pass_bt32_w8s3 ===")
for T in (512, 4096, 4097):
    g = torch.Generator(device="cuda").manual_seed(17 + T)
    qkv = (torch.randn(1, T, 6144, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
    a = (torch.randn(1, T, 16, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
    b = (torch.randn(1, T, 16, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()
    A_log = torch.full((16,), -4.0, device="cuda")
    dt = (torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2).contiguous()
    pk = (torch.randn(T, 8192, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2).contiguous()

    def run_m(mod):
        oq = torch.empty(T, 2048, device="cuda", dtype=torch.int8)
        osc = torch.empty(T, 16, device="cuda")
        S = torch.empty(1, H, D, D, device="cuda", dtype=torch.float16)
        mod.gdn_prefill_fused_gated_q8(qkv, a, b, A_log, dt, pk, nw, h64, oq, osc, S, 6144, 1e-6)
        y = (oq.float().view(-1, 16, 128) * osc.unsqueeze(-1)).view(-1, 2048)
        return y, S.float()

    yr, sr = run_m(m29)
    for lbl, mod in (("p3_bt32", m30_p3), ("p4_bt32", m30_p4), ("fla_bt64", m30_f64), ("prod_4050", m30_prod)):
        y, s = run_m(mod)
        assert torch.isfinite(y).all() and torch.isfinite(s).all()
        y_rel = float((y - yr).norm() / yr.norm().clamp_min(1e-6))
        s_rel = float((s - sr).norm() / sr.norm().clamp_min(1e-6))
        print(f"  T={T:4d} {lbl:10s}: y_rel={y_rel:.6f}  S_rel={s_rel:.6f}", flush=True)
