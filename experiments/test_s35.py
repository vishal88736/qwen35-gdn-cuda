"""Unit numerical parity tests for Stage 35 isolated builds (incl. odd shapes)."""
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path.cwd()))

BUILD_ROOT = Path("experiments/.build/s35")
OUT_PATH = Path("experiments/results/stage35/unit_parity_4050.json")


def unload(sub_dir: Path):
    r = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(r):
            del sys.modules[k]


@torch.no_grad()
def main():
    sys.path.insert(0, str(BUILD_ROOT / "s34_ref"))
    import quant_gemm as qg_ref
    unload(BUILD_ROOT / "s34_ref")
    sys.path.pop(0)

    sys.path.insert(0, str(BUILD_ROOT / "s35_tile_tuned"))
    import quant_gemm as qg_tuned
    unload(BUILD_ROOT / "s35_tile_tuned")
    sys.path.pop(0)

    # Confirm dispatch policy actually differs on tuned shapes and matches on others
    assert qg_tuned._select_i8_row_cfg(4096, 1024, 3584, True) == (64, 128, 4, 3)
    assert qg_tuned._select_i8_row_cfg(8192, 1024, 3584, True) == (64, 128, 4, 3)
    assert qg_tuned._select_i8_row_cfg(4096, 1024, 2048, True) == (128, 64, 4, 3)
    assert qg_tuned._select_i8_row_cfg(1024, 1024, 3584, True) == (128, 64, 4, 3)
    assert qg_tuned._select_i8_row_cfg(32768, 1024, 3584, True) == (128, 64, 4, 3)
    assert qg_tuned._select_i8_row_cfg(4096, 8192, 1024, False) == (64, 128, 4, 3)
    # Odd shape inside tuned M bucket (2048 < 4099 <= 16384)
    assert qg_tuned._select_i8_row_cfg(4099, 1024, 3584, True) == (64, 128, 4, 3)

    shapes = [
        (4096, 1024, 3584, True),
        (8192, 1024, 3584, True),
        (4099, 1024, 3584, True),   # odd M inside tuned bucket
        (2051, 1024, 3584, True),   # odd M right above 2048 boundary
        (1025, 1024, 3584, True),   # odd M outside tuned bucket
        (4096, 1024, 2048, True),
        (4096, 8192, 1024, False),
        (4096, 5120, 1024, False),
        (259, 1025, 2048, True),    # odd M and odd N
        (137, 1024, 3584, True),    # odd small M
        (37, 1024, 2048, True),     # M <= 64 path
        (4096, 1024, 3584, False),  # r=0 control check
    ]
    rows = []
    for M, N, K, add_res in shapes:
        g = torch.Generator(device="cuda").manual_seed(35700 + M + N + K + int(add_res))
        aq = torch.randint(-60, 60, (M, K), device="cuda", dtype=torch.int8, generator=g)
        bq = torch.randint(-60, 60, (N, K), device="cuda", dtype=torch.int8, generator=g)
        sa = torch.rand((M,), device="cuda", dtype=torch.float32, generator=g) * 0.01
        sb = torch.rand((N,), device="cuda", dtype=torch.float32, generator=g) * 0.01
        c0 = torch.randn((M, N), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1 if add_res else torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
        o_ref = c0.clone()
        o_tun = c0.clone()
        qg_ref.w8a8_i8_row_gemm(aq, sa, bq, sb, o_ref, add_res=add_res)
        qg_tuned.w8a8_i8_row_gemm(aq, sa, bq, sb, o_tun, add_res=add_res)
        diff_vs_s34 = float((o_tun.float() - o_ref.float()).abs().max().item())
        ref_fp32 = (aq.float() @ bq.float().t()) * (sa[:, None] * sb[None, :])
        if add_res:
            ref_fp32 = ref_fp32.to(torch.bfloat16).float() + c0.float()
        rel_fp32 = float(((o_tun.float() - ref_fp32).norm() / ref_fp32.norm()).item())
        assert diff_vs_s34 == 0.0, f"Mismatch vs Stage 34 on {(M, N, K, add_res)}: {diff_vs_s34}"
        assert rel_fp32 < 0.006, f"FP32 rel_l2 too high on {(M, N, K, add_res)}: {rel_fp32}"
        rows.append(dict(
            M=M, N=N, K=K, add_res=add_res,
            tuned_cfg=list(qg_tuned._select_i8_row_cfg(M, N, K, add_res)),
            max_abs_diff_vs_s34=diff_vs_s34,
            rel_l2_vs_fp32=round(rel_fp32, 6),
            passed=True,
        ))
        print(f"[PASS] {M}x{N}x{K} r={int(add_res)} cfg={rows[-1]['tuned_cfg']} diff_s34={diff_vs_s34} rel_fp32={rel_fp32:.6f}", flush=True)

    OUT_PATH.write_text(json.dumps(dict(all_passed=True, shapes=rows), indent=2))
    print(f"[done] saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
