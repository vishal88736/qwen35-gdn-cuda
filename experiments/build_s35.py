"""Reproducible isolated builder for Stage 35 candidates from exact Stage 34.

Copies frozen experiments/stage34_candidate/ (commit 7d1fdc1) into isolated
directories under experiments/.build/s35/:
  - s34_ref:           exact unmodified copy of Stage 34 winning candidate
  - s35_tile_tuned:    Experiment A only — measured offline shape-based Triton
                       INT8 tile schedule (from i8_tile_paired_4050.json,
                       inspired by Asaria et al. arXiv:2606.14598; no code
                       copied, zero eval-input detection); flush_grid=512 kept
  - s35_deltalog_g256: Experiment B only — FP12 all-18 flush grid cap 512 -> 256
                       (inspired by Lin et al. arXiv:2608.15533, DeltaLog;
                       no code copied); quant_gemm.py kept identical to Stage 34

Never touches my_submission/, official files, or prior Stage 34 files/builds.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

SRC_S34 = Path("experiments/stage34_candidate")
BUILD_ROOT = Path("experiments/.build/s35")
TUNE_JSON = Path("experiments/results/stage35/i8_tile_paired_4050.json")


def sha256_dir(d: Path) -> dict[str, str]:
    out = {}
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix in (".py", ".cu"):
            out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def copy_base(tag: str) -> Path:
    dst = BUILD_ROOT / tag
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(SRC_S34.iterdir()):
        if f.is_file() and f.suffix in (".py", ".cu"):
            shutil.copyfile(f, dst / f.name)
    assert sha256_dir(dst) == sha256_dir(SRC_S34), f"{tag}: base copy SHA-256 mismatch"
    return dst


def patch_tile_tuned(dst: Path):
    # Verify measured JSON matches the exact shape-bucket policy being emitted.
    if not TUNE_JSON.exists():
        raise FileNotFoundError(f"Missing measured tuning file: {TUNE_JSON}")
    td = json.loads(TUNE_JSON.read_text())
    sel = td["selected"]
    assert sel["M4096_N1024_K3584_r1"] == "64x128_w4_s3", sel["M4096_N1024_K3584_r1"]
    assert sel["M8192_N1024_K3584_r1"] == "64x128_w4_s3", sel["M8192_N1024_K3584_r1"]
    assert sel["M1024_N1024_K3584_r1"] == "128x64_w4_s3", sel["M1024_N1024_K3584_r1"]
    assert sel["M32768_N1024_K3584_r1"] == "128x64_w4_s3", sel["M32768_N1024_K3584_r1"]

    qp = dst / "quant_gemm.py"
    qs = qp.read_text()
    old = (
        "def w8a8_i8_row_gemm(\n"
        "    a_q: torch.Tensor,\n"
        "    a_sc: torch.Tensor,\n"
        "    b_q: torch.Tensor,\n"
        "    b_sc: torch.Tensor,\n"
        "    out: torch.Tensor,\n"
        "    add_res: bool = False,\n"
        ") -> torch.Tensor:\n"
        "    M, K = a_q.shape\n"
        "    N = b_q.shape[0]\n"
        "    if M <= 64:\n"
        "        BM, BN, nw, ns = 32, 64, 4, 3\n"
        "    elif N >= 5120:\n"
        "        BM, BN, nw, ns = 64, 128, 4, 3\n"
        "    elif M >= 8192 and N >= 2048:\n"
        "        BM, BN, nw, ns = 128, 128, 8, 3\n"
        "    else:\n"
        "        BM, BN, nw, ns = 128, 64, 4, 3\n"
        "    even_mn = (M % BM == 0) and (N % BN == 0)\n"
        "    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)\n"
        "    _w8a8_i8_row_gemm_kernel[grid](\n"
        "        a_q, a_sc, b_q, b_sc, out,\n"
        "        M, N, K,\n"
        "        a_q.stride(0), a_q.stride(1),\n"
        "        b_q.stride(0), b_q.stride(1),\n"
        "        out.stride(0), out.stride(1),\n"
        "        BM=BM, BN=BN, BK=128,\n"
        "        ADD_RES=add_res, EVEN_MN=even_mn,\n"
        "        num_warps=nw, num_stages=ns,\n"
        "    )\n"
        "    return out"
    )
    new = (
        "def _select_i8_row_cfg(M: int, N: int, K: int, add_res: bool):\n"
        "    \"\"\"Offline measured RTX 4050 shape-based Triton schedule (Stage 35).\n"
        "    Derived from experiments/results/stage35/i8_tile_paired_4050.json\n"
        "    (inspired by Asaria et al., arXiv:2606.14598). No eval-input detection.\n"
        "    \"\"\"\n"
        "    if M <= 64:\n"
        "        return 32, 64, 4, 3\n"
        "    if add_res and N == 1024 and K == 3584 and 2048 < M <= 16384:\n"
        "        # Measured round-robin win vs 128x64_w4_s3: M4096 1.0043x (13/15), M8192 1.0028x (14/15).\n"
        "        return 64, 128, 4, 3\n"
        "    if N >= 5120:\n"
        "        return 64, 128, 4, 3\n"
        "    if M >= 8192 and N >= 2048:\n"
        "        return 128, 128, 8, 3\n"
        "    return 128, 64, 4, 3\n\n\n"
        "def w8a8_i8_row_gemm(\n"
        "    a_q: torch.Tensor,\n"
        "    a_sc: torch.Tensor,\n"
        "    b_q: torch.Tensor,\n"
        "    b_sc: torch.Tensor,\n"
        "    out: torch.Tensor,\n"
        "    add_res: bool = False,\n"
        ") -> torch.Tensor:\n"
        "    M, K = a_q.shape\n"
        "    N = b_q.shape[0]\n"
        "    BM, BN, nw, ns = _select_i8_row_cfg(M, N, K, add_res)\n"
        "    even_mn = (M % BM == 0) and (N % BN == 0)\n"
        "    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)\n"
        "    try:\n"
        "        _w8a8_i8_row_gemm_kernel[grid](\n"
        "            a_q, a_sc, b_q, b_sc, out,\n"
        "            M, N, K,\n"
        "            a_q.stride(0), a_q.stride(1),\n"
        "            b_q.stride(0), b_q.stride(1),\n"
        "            out.stride(0), out.stride(1),\n"
        "            BM=BM, BN=BN, BK=128,\n"
        "            ADD_RES=add_res, EVEN_MN=even_mn,\n"
        "            num_warps=nw, num_stages=ns,\n"
        "        )\n"
        "    except triton.runtime.errors.OutOfResources:\n"
        "        BM, BN, nw, ns = 64, 64, 4, 2\n"
        "        even_mn = (M % BM == 0) and (N % BN == 0)\n"
        "        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)\n"
        "        _w8a8_i8_row_gemm_kernel[grid](\n"
        "            a_q, a_sc, b_q, b_sc, out,\n"
        "            M, N, K,\n"
        "            a_q.stride(0), a_q.stride(1),\n"
        "            b_q.stride(0), b_q.stride(1),\n"
        "            out.stride(0), out.stride(1),\n"
        "            BM=BM, BN=BN, BK=128,\n"
        "            ADD_RES=add_res, EVEN_MN=even_mn,\n"
        "            num_warps=nw, num_stages=ns,\n"
        "        )\n"
        "    return out"
    )
    assert qs.count(old) == 1, "quant_gemm.py w8a8_i8_row_gemm pattern mismatch"
    qp.write_text(qs.replace(old, new, 1))


def patch_deltalog_grid(dst: Path, grid_cap: int):
    sp = dst / "s0_fp10_win32.cu"
    ss = sp.read_text()
    old = "const int grid = (total_bh < 512) ? total_bh : 512;"
    assert ss.count(old) == 2, f"Expected 2 grid cap lines, got {ss.count(old)}"
    ss = ss.replace(old, f"const int grid = (total_bh < {grid_cap}) ? total_bh : {grid_cap};")
    sp.write_text(ss)


def main():
    base_hashes = sha256_dir(SRC_S34)

    d_ref = copy_base("s34_ref")
    d_tile = copy_base("s35_tile_tuned")
    patch_tile_tuned(d_tile)
    d_dl = copy_base("s35_deltalog_g256")
    patch_deltalog_grid(d_dl, 256)

    # Verify exact single-file isolation for each experiment.
    for tag, d, allowed in [
        ("s34_ref", d_ref, set()),
        ("s35_tile_tuned", d_tile, {"quant_gemm.py"}),
        ("s35_deltalog_g256", d_dl, {"s0_fp10_win32.cu"}),
    ]:
        h = sha256_dir(d)
        changed = {k for k in base_hashes if h[k] != base_hashes[k]}
        assert changed == allowed, f"{tag}: expected changed={allowed}, got {changed}"
        print(f"[build_s35] {tag:20s} -> {d}  changed={sorted(changed) or ['(none - exact Stage 34)']}", flush=True)


if __name__ == "__main__":
    main()
