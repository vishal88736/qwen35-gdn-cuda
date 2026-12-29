"""Build isolated Stage 36 cloud ablation variants on top of exact Stage 35 s35_gemm128.

Exclusive output directory: experiments/.build/s36_cloud/
Base source: exact experiments/.build/s35_cloud/s35_gemm128/ (tile-only gemm128, fp12 flush cap=512),
verified SHA-256 against experiments/.build/s35_cloud/manifest.json and against
experiments/stage34_candidate/.

Reuses patch_b1_stream, patch_no_h3584, and patch_win16 directly from experiments/build_s36.py
without modifying build_s36.py, stage34_candidate/, Stage 35, my_submission/, or official files.

Up to 4 candidates total including s36c_base (exact s35_gemm128).
"""
import argparse
import difflib
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # ada-lab
S34_DIR = ROOT / "experiments" / "stage34_candidate"
S35_CLOUD_DIR = ROOT / "experiments" / ".build" / "s35_cloud"
BASE_DIR = S35_CLOUD_DIR / "s35_gemm128"
S35_MANIFEST = S35_CLOUD_DIR / "manifest.json"
BUILD_S36_PATH = ROOT / "experiments" / "build_s36.py"
OUT_ROOT = ROOT / "experiments" / ".build" / "s36_cloud"

CAND_SPECS: dict[str, dict[str, bool]] = {
    "s36c_base": {"b1_stream": False, "no_h3584": False, "win16": False},
    "s36c_b1_stream": {"b1_stream": True, "no_h3584": False, "win16": False},
    "s36c_win16": {"b1_stream": False, "no_h3584": False, "win16": True},
    "s36c_no_h3584": {"b1_stream": False, "no_h3584": True, "win16": False},
    "s36c_b1_win16": {"b1_stream": True, "no_h3584": False, "win16": True},
    "s36c_b1_noh3584": {"b1_stream": True, "no_h3584": True, "win16": False},
    "s36c_win16_noh3584": {"b1_stream": False, "no_h3584": True, "win16": True},
    "s36c_comb": {"b1_stream": True, "no_h3584": True, "win16": True},
}

DEFAULT_CANDS = ["s36c_base", "s36c_b1_win16", "s36c_b1_stream", "s36c_win16"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def collect_clean_sources(src_dir: Path) -> list[Path]:
    files = sorted(
        p for p in src_dir.iterdir()
        if p.is_file() and p.suffix in (".py", ".cu")
    )
    assert len(files) == 17, f"Expected 17 .py/.cu files in {src_dir}, got {len(files)}: {[f.name for f in files]}"
    return files


def load_build_s36_module():
    spec = importlib.util.spec_from_file_location("s36_local_builder", str(BUILD_S36_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s36_local_builder"] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_fpn_flush_cap(cu_text: str, which: str) -> int:
    m = re.search(
        rf'extern "C" int gdn_win32_flush_all18_{which}_launch\b.*?const int grid = \(total_bh < (\d+)\) \? total_bh : (\d+);',
        cu_text,
        flags=re.S,
    )
    if not m or m.group(1) != m.group(2):
        raise RuntimeError(f"Could not parse {which} flush grid cap from s0_fp10_win32.cu")
    return int(m.group(1))


def expected_changed_files(spec: dict[str, bool]) -> set[str]:
    changed: set[str] = set()
    if spec["b1_stream"]:
        changed.update({"backbone_kernels.cu", "w6_b1_lib.cu", "w4_lm25.cu"})
    if spec["no_h3584"]:
        changed.update({"quant_gemm.py", "backbone.py"})
    if spec["win16"]:
        changed.update({"s0_fp10_win32.cu", "backbone_kernels.cu", "backbone.py"})
    return changed


def verify_base_is_exact_s35_gemm128() -> dict[str, str]:
    assert S35_MANIFEST.exists(), f"Missing {S35_MANIFEST}"
    s35_man = json.loads(S35_MANIFEST.read_text(encoding="utf-8"))
    exp_s35_gemm128 = s35_man["variants"]["s35_gemm128"]["files"]
    assert s35_man["variants"]["s35_gemm128"]["spec"] == {"gemm128": True, "fg256": False}

    base_files = collect_clean_sources(BASE_DIR)
    base_hashes = {f.name: sha256_file(f) for f in base_files}
    assert base_hashes == exp_s35_gemm128, "s35_gemm128 files do not match s35_cloud/manifest.json!"

    s34_files = collect_clean_sources(S34_DIR)
    s34_hashes = {f.name: sha256_file(f) for f in s34_files}
    diff_vs_s34 = {k for k in s34_hashes if base_hashes[k] != s34_hashes[k]}
    assert diff_vs_s34 == {"quant_gemm.py"}, f"Unexpected s35_gemm128 diff vs stage34_candidate: {diff_vs_s34}"

    qt = (BASE_DIR / "quant_gemm.py").read_text(encoding="utf-8")
    assert "elif 1024 <= M <= 8192 and N >= 128 and (M % 128 == 0) and (N % 128 == 0) and (K % 128 == 0):" in qt
    cu = (BASE_DIR / "s0_fp10_win32.cu").read_text(encoding="utf-8")
    assert parse_fpn_flush_cap(cu, "fp10") == 512
    assert parse_fpn_flush_cap(cu, "fp12") == 512
    return base_hashes


def build_variant(name: str, spec: dict[str, bool], src_files: list[Path], b36_mod) -> dict:
    dst = OUT_ROOT / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src_files:
        shutil.copyfile(f, dst / f.name)

    if spec["b1_stream"]:
        b36_mod.patch_b1_stream(dst)
    if spec["no_h3584"]:
        b36_mod.patch_no_h3584(dst)
    if spec["win16"]:
        b36_mod.patch_win16(dst)

    # Confirm s35_gemm128 tile dispatch and 512 flush caps survived every patch intact.
    qt = (dst / "quant_gemm.py").read_text(encoding="utf-8")
    assert "elif 1024 <= M <= 8192 and N >= 128 and (M % 128 == 0) and (N % 128 == 0) and (K % 128 == 0):" in qt, (
        f"{name}: lost s35_gemm128 rule!"
    )
    cu = (dst / "s0_fp10_win32.cu").read_text(encoding="utf-8")
    assert parse_fpn_flush_cap(cu, "fp10") == 512, f"{name}: fp10 flush cap changed!"
    assert parse_fpn_flush_cap(cu, "fp12") == 512, f"{name}: fp12 flush cap changed!"

    # Ensure no stray files were created inside dst.
    out_files = collect_clean_sources(dst)
    assert [f.name for f in out_files] == [f.name for f in src_files]
    hashes = {f.name: sha256_file(f) for f in out_files}
    return {"spec": dict(spec), "files": hashes}


def default_pairs_for(cands: list[str]) -> list[list[str]]:
    base = cands[0]
    others = cands[1:]
    pairs: list[list[str]] = [[base, c] for c in others]
    # If we have a multi-patch primary candidate plus its isolated components, add component->primary checks.
    if others:
        primary = others[0]
        p_spec = CAND_SPECS[primary]
        p_active = sum(bool(v) for v in p_spec.values())
        if p_active >= 2:
            for c in others[1:]:
                c_spec = CAND_SPECS[c]
                if all((not cv) or p_spec[k] for k, cv in c_spec.items()):
                    if len(pairs) < 5:
                        pairs.append([c, primary])
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", default=DEFAULT_CANDS)
    ap.add_argument("--pairs", nargs="*", default=None, help="Optional explicit pairs as a:b")
    ap.add_argument("--print-diff", action="store_true")
    args = ap.parse_args()

    cands = list(args.cands)
    assert 2 <= len(cands) <= 4, f"Must compare 2..4 candidates total including base, got {len(cands)}: {cands}"
    assert len(set(cands)) == len(cands), f"Duplicate candidates: {cands}"
    assert cands[0] == "s36c_base", f"First candidate must be s36c_base, got {cands[0]}"
    for c in cands:
        assert c in CAND_SPECS, f"Unknown candidate {c}; choices: {sorted(CAND_SPECS)}"

    if args.pairs:
        pairs = []
        for item in args.pairs:
            a, b = item.split(":", 1)
            assert a in cands and b in cands and a != b, f"Invalid pair {item}"
            pairs.append([a, b])
    else:
        pairs = default_pairs_for(cands)

    base_hashes = verify_base_is_exact_s35_gemm128()
    src_files = collect_clean_sources(BASE_DIR)
    b36_mod = load_build_s36_module()

    # Clean old variant directories so experiments/.build/s36_cloud/ only holds this build.
    if OUT_ROOT.exists():
        for child in OUT_ROOT.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    manifest = {
        "source_base": str(BASE_DIR),
        "s35_manifest_sha256": sha256_file(S35_MANIFEST),
        "build_s36_sha256": sha256_file(BUILD_S36_PATH),
        "build_s36_cloud_sha256": sha256_file(Path(__file__).resolve()),
        "cands": cands,
        "pairs": pairs,
        "variants": {},
    }

    for name in cands:
        spec = CAND_SPECS[name]
        v = build_variant(name, spec, src_files, b36_mod)
        got_changed = {fn for fn, h in v["files"].items() if h != base_hashes[fn]}
        exp_changed = expected_changed_files(spec)
        assert got_changed == exp_changed, f"{name}: changed files {got_changed} != expected {exp_changed}"
        v["changed"] = sorted(got_changed)
        manifest["variants"][name] = v
        print(f"[build_s36_cloud] {name:18s} spec={spec} changed={v['changed']}", flush=True)

    assert manifest["variants"]["s36c_base"]["files"] == base_hashes

    # Store unified diff stats (and optionally print full diffs).
    diff_summary: dict[str, dict[str, int]] = {}
    bdir = OUT_ROOT / "s36c_base"
    for name in cands[1:]:
        diff_summary[name] = {}
        for fn in manifest["variants"][name]["changed"]:
            diff = list(difflib.unified_diff(
                (bdir / fn).read_text(encoding="utf-8").splitlines(True),
                (OUT_ROOT / name / fn).read_text(encoding="utf-8").splitlines(True),
                fromfile=f"s36c_base/{fn}",
                tofile=f"{name}/{fn}",
                n=3,
            ))
            diff_summary[name][fn] = len(diff)
            if args.print_diff:
                print(f"\n--- diff {name}/{fn} ({len(diff)} lines) ---")
                print("".join(diff), end="")
    manifest["diff_lines"] = diff_summary

    mp = OUT_ROOT / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[build_s36_cloud] pairs={pairs}", flush=True)
    print(f"[build_s36_cloud] wrote {mp}", flush=True)


if __name__ == "__main__":
    main()
