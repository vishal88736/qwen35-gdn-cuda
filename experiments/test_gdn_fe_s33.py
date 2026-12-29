"""Parity test for Stage 33 FLA vn-in-place (BV=16/32) and Split-T (P=4/8) vs 1pass BT=32."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path("experiments/.build/s32/s32_cand_e8_nt")))
sys.path.insert(0, str(Path("experiments")))
import gdn_fe_s33 as gfe


def run_case(B, T, mode, force_local=True):
    g = torch.Generator(device="cuda").manual_seed(3300 + B * 17 + T)
    qkv = torch.randn((B, T, 6144), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    a = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    b = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    A_log = torch.randn((16,), device="cuda", dtype=torch.float32, generator=g) * 0.3 - 1.0
    dt_bias = torch.randn((16,), device="cuda", dtype=torch.float32, generator=g) * 0.3
    packed = torch.randn((B * T, 8192), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    nw = torch.ones((128,), device="cuda", dtype=torch.float32) + torch.randn((128,), device="cuda", dtype=torch.float32, generator=g) * 0.1
    h64 = gfe.make_h64_sign_bf16(qkv.device, qkv.dtype)
    oq = torch.empty((B * T, 2048), device="cuda", dtype=torch.int8)
    osc = torch.empty((B * T, 16), device="cuda", dtype=torch.float32)
    S = torch.empty((B, 16, 128, 128), device="cuda", dtype=torch.float16)
    gfe._S33_MODE = mode
    gfe._S33_FORCE_LOCAL = force_local
    gfe.gdn_prefill_fused_gated_q8(qkv, a, b, A_log, dt_bias, packed, nw, h64, oq, osc, S, 6144, 1e-6)
    y = oq.view(B, T, 16, 128).float() * osc.view(B, T, 16, 1)
    assert torch.isfinite(y).all() and torch.isfinite(S).all()
    return y, S.float()


def rel(a, b):
    return ((a - b).norm() / (b.norm() + 1e-12)).item()


def main():
    for B, T in [(1, 512), (1, 513), (1, 4096), (1, 4097), (2, 640), (1, 130)]:
        if T < 512:
            print(f"({B},{T}) short edge:")
            yr, Sr = run_case(B, T, "orig", False)
            for m in ("fla_vn_bv16", "splitt_p8"):
                ym, Sm = run_case(B, T, m, False)
                assert torch.equal(ym, yr) and torch.equal(Sm, Sr)
            print("  exact match (fallback path)")
            continue
        yr, Sr = run_case(B, T, "orig", False)
        parts = []
        for m in ("fla_vn_bv16", "fla_vn_bv32", "splitt_p4", "splitt_p8"):
            ym, Sm = run_case(B, T, m, True)
            parts.append(f"{m}: y={rel(ym, yr):.5f} S={rel(Sm, Sr):.5f}")
        print(f"({B},{T})  " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
