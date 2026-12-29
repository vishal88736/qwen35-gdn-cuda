"""Build isolated Stage 35 2x2 ablation variants from exact committed experiments/stage34_candidate.

Exclusive output directory: experiments/.build/s35_cloud/
Never modifies stage34_candidate/, my_submission/, official files, or local Stage 35 RTX files.

Variants (2x2 factorial against exact Stage 34 s34_i8r_e8_ns_n1024):
  - s35_s34_base : exact Stage 34 baseline (gemm128=False, fg256=False [flush cap=512])
  - s35_gemm128  : w8a8_i8_row_gemm prioritizes 128x128 w8 s3 for 1024<=M<=8192 (aligned fallback safe)
  - s35_fg256    : FP12 Win32 all18 flush grid cap 256 (vs 512) in gdn_win32_flush_all18_fp12_launch
  - s35_comb     : both changes combined (gemm128=True, fg256=True)
"""
import difflib
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # ada-lab
SRC_DIR = ROOT / "experiments" / "stage34_candidate"
OUT_ROOT = ROOT / "experiments" / ".build" / "s35_cloud"

SPECS = {
    "s35_s34_base": {"gemm128": False, "fg256": False},
    "s35_comb": {"gemm128": True, "fg256": True},
    "s35_gemm128": {"gemm128": True, "fg256": False},
    "s35_fg256": {"gemm128": False, "fg256": True},
}

OLD_GEMM_DISPATCH = (
    "    if M <= 64:\n"
    "        BM, BN, nw, ns = 32, 64, 4, 3\n"
    "    elif N >= 5120:\n"
    "        BM, BN, nw, ns = 64, 128, 4, 3\n"
    "    elif M >= 8192 and N >= 2048:\n"
    "        BM, BN, nw, ns = 128, 128, 8, 3\n"
    "    else:\n"
    "        BM, BN, nw, ns = 128, 64, 4, 3\n"
)

NEW_GEMM_DISPATCH = (
    "    if M <= 64:\n"
    "        BM, BN, nw, ns = 32, 64, 4, 3\n"
    "    elif 1024 <= M <= 8192 and N >= 128 and (M % 128 == 0) and (N % 128 == 0) and (K % 128 == 0):\n"
    "        BM, BN, nw, ns = 128, 128, 8, 3\n"
    "    elif N >= 5120:\n"
    "        BM, BN, nw, ns = 64, 128, 4, 3\n"
    "    elif M >= 8192 and N >= 2048:\n"
    "        BM, BN, nw, ns = 128, 128, 8, 3\n"
    "    else:\n"
    "        BM, BN, nw, ns = 128, 64, 4, 3\n"
)

OLD_FP12_FLUSH = (
    'extern "C" int gdn_win32_flush_all18_fp12_launch(\n'
    "    void* s0_hi, void* s0_lo, void* s0_eb,\n"
    "    const void* win_k_all, const void* win_u_all, const void* win_g_all,\n"
    "    const void* win_pos, int B, int n_gdn, void* stream\n"
    ") {\n"
    "    const int total_bh = n_gdn * B * 16;\n"
    "    if (total_bh <= 0) return 0;\n"
    "    const int grid = (total_bh < 512) ? total_bh : 512;\n"
)

NEW_FP12_FLUSH = (
    'extern "C" int gdn_win32_flush_all18_fp12_launch(\n'
    "    void* s0_hi, void* s0_lo, void* s0_eb,\n"
    "    const void* win_k_all, const void* win_u_all, const void* win_g_all,\n"
    "    const void* win_pos, int B, int n_gdn, void* stream\n"
    ") {\n"
    "    const int total_bh = n_gdn * B * 16;\n"
    "    if (total_bh <= 0) return 0;\n"
    "    const int grid = (total_bh < 256) ? total_bh : 256;\n"
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def collect_clean_sources(src_dir: Path) -> list[Path]:
    files = sorted(
        p for p in src_dir.iterdir()
        if p.is_file() and p.suffix in (".py", ".cu")
    )
    assert len(files) == 17, f"Expected 17 .py/.cu files in {src_dir}, got {len(files)}: {[f.name for f in files]}"
    return files


def build_variant(name: str, spec: dict, src_files: list[Path]) -> dict:
    dst = OUT_ROOT / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src_files:
        shutil.copyfile(f, dst / f.name)

    if spec["gemm128"]:
        qp = dst / "quant_gemm.py"
        qt = qp.read_text(encoding="utf-8")
        assert qt.count(OLD_GEMM_DISPATCH) == 1, f"{name}: expected 1 match for OLD_GEMM_DISPATCH, got {qt.count(OLD_GEMM_DISPATCH)}"
        # Ensure we only touch w8a8_i8_row_gemm
        fn_marker = "def w8a8_i8_row_gemm("
        assert qt.count(fn_marker) == 1
        fn_pos = qt.index(fn_marker)
        hit_pos = qt.index(OLD_GEMM_DISPATCH)
        assert hit_pos > fn_pos and (hit_pos - fn_pos) < 800, f"{name}: dispatch match not inside w8a8_i8_row_gemm"
        qp.write_text(qt.replace(OLD_GEMM_DISPATCH, NEW_GEMM_DISPATCH, 1), encoding="utf-8")

    if spec["fg256"]:
        sp = dst / "s0_fp10_win32.cu"
        st = sp.read_text(encoding="utf-8")
        assert st.count(OLD_FP12_FLUSH) == 1, f"{name}: expected 1 match for OLD_FP12_FLUSH, got {st.count(OLD_FP12_FLUSH)}"
        assert st.count("const int grid = (total_bh < 512) ? total_bh : 512;") == 2
        st_new = st.replace(OLD_FP12_FLUSH, NEW_FP12_FLUSH, 1)
        # Verify fp10 launch remained 512 and only fp12 launch changed to 256
        assert st_new.count("const int grid = (total_bh < 256) ? total_bh : 256;") == 1
        assert st_new.count("const int grid = (total_bh < 512) ? total_bh : 512;") == 1
        sp.write_text(st_new, encoding="utf-8")

    hashes = {f.name: sha256_bytes((dst / f.name).read_bytes()) for f in src_files}
    return {"spec": spec, "files": hashes}


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    src_files = collect_clean_sources(SRC_DIR)
    base_hashes = {f.name: sha256_bytes(f.read_bytes()) for f in src_files}
    manifest = {"source_dir": str(SRC_DIR), "variants": {}}

    for name, spec in SPECS.items():
        manifest["variants"][name] = build_variant(name, spec, src_files)

    # Verify exact file-level diffs relative to s35_s34_base
    assert manifest["variants"]["s35_s34_base"]["files"] == base_hashes
    expected_changed = {
        "s35_s34_base": set(),
        "s35_gemm128": {"quant_gemm.py"},
        "s35_fg256": {"s0_fp10_win32.cu"},
        "s35_comb": {"quant_gemm.py", "s0_fp10_win32.cu"},
    }
    for name, exp in expected_changed.items():
        got = {
            fn for fn, h in manifest["variants"][name]["files"].items()
            if h != base_hashes[fn]
        }
        assert got == exp, f"{name}: changed files {got} != expected {exp}"
        print(f"[build] {name:14s} spec={SPECS[name]} changed={sorted(got)}")

    # Print unified diffs against s35_s34_base for changed files
    base_dir = OUT_ROOT / "s35_s34_base"
    for name in ("s35_gemm128", "s35_fg256", "s35_comb"):
        for fn in sorted(expected_changed[name]):
            diff = list(difflib.unified_diff(
                (base_dir / fn).read_text(encoding="utf-8").splitlines(True),
                (OUT_ROOT / name / fn).read_text(encoding="utf-8").splitlines(True),
                fromfile=f"s35_s34_base/{fn}",
                tofile=f"{name}/{fn}",
                n=3,
            ))
            print(f"\n--- diff {name}/{fn} ---")
            print("".join(diff), end="")

    mp = OUT_ROOT / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[build] wrote {mp}")


if __name__ == "__main__":
    main()
