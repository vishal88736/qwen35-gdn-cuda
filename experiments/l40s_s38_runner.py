"""Single-session Modal L40S Stage 38 2x2 ablation runner (executes inside /root/handout).

Strictly labels all results as NVIDIA L40S ONLY (no L4 projections).
Preserves partial JSON and progress log after every step.
Stage 37 attention microbench sweeps are intentionally removed.

Runs (exception-isolated so Part 1 failures never block independent backbone measurement):
1. GPU/toolchain verification (asserts NVIDIA L40S >= 40 GB, prints torch/cuda/nvcc/triton).
2. Full official evaluate.py (private weights, 58/58 kernel checks + 4 dev E2E scenarios)
   for s38_base and s38_comb (plus s38_win16 fallback if s38_comb fails and budget allows).
3. Part 1 scoring kernel suite: ALL 10 PART1_SHAPES (see l4_scoring_probe.py) for both
   s38_base and s38_gdn via gdnbench.kernel_bench.{check_case, make_inputs, time_shape},
   PLUS repeated paired interleaved median/MAD/wins for changed GDN kernels
   (gdn_prefill: (64,512), (1,16384), (1,4096), (4,2048); gdn_decode: 512, 64, 256, 32, 1)
   with L2Flush, Spin, separate clean input buffers, and exact in-place state restoration
   (never reusing mutated inputs). Also checks extra odd-T shapes for s38_gdn gdn_prefill.
4. Independent 7-group accuracy gate (dev, b1_stress, b1_stress_2 [heldout32.json],
   s32_810/1234/2025/31415), tie-aware top-1 >= 0.984 and mean KL <= 0.005 on EACH group,
   ordered [s38_base, s38_win16, s38_comb, s38_gdn]. Records per-step merge-boundary
   KL/misses on s32_* around steps 16/32 (and 48/64/80).
5. Paired interleaved timing on 5 competition shapes + 2 dev shapes (medians, MAD, wins,
   raw times, 32 decode steps after untimed prefill) for s38_base vs s38_win16 (distinct
   backbones Win32 vs Win16), s38_base vs s38_comb, and s38_base vs s38_gdn.
6. Long-context & batched >32 decode parity probes vs BF16 reference
   (1x4096+32, 8x512+8, 1x1024+8, 32x64+40, 64x64+40) with per-step merge-boundary
   KL/misses around steps 16/32, plus budget-gated 32x256x40 / 64x256x40 paired decode
   timing for s38_base vs s38_win16 and s38_base vs s38_comb.

Verifies module isolation (slots + backbone + sage_attn + gdn_prefill), source SHA-256
hashes, Stage 37+38 AST/regex feature flags, and exact gdnbench/cuda.py hash12 for every
loaded ctypes.CDLL (.so).
"""
import ast
import ctypes
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import torch

HERE = Path("/root/handout")
CAND_ROOT = Path("/root/candidates")
OUT_PATH = Path("/tmp/l40s_stage38.json")
PROGRESS_PATH = Path("/tmp/l40s_stage38_progress.log")
CAND_MOD_NAMES = (
    "backbone",
    "quant_gemm",
    "gdn_prefill",
    "gdn_fused_epilogue",
    "sage_attn",
    "batched_lm32",
    "submission_solution",
    "solution",
)

# Exact 10 Part 1 scoring shapes from l4_scoring_probe.py PART1_SHAPES.
PART1_SHAPES = {
    "gdn_prefill": [(64, 512), (1, 16384)],
    "gdn_decode": [512, 64],
    "gated_rmsnorm": [1_048_576, 1_024],
    "conv1d_prefill": [(64, 512), (1, 16384)],
    "conv1d_decode": [512, 64],
}

# Changed GDN kernels for direct paired interleaved comparison (scoring + bench shapes).
GDN_PAIRED_SHAPES = {
    "gdn_prefill": [((64, 512), 4, 25), ((1, 16384), 4, 25), ((1, 4096), 4, 25), ((4, 2048), 4, 25)],
    "gdn_decode": [(512, 4, 41), (64, 4, 41), (256, 4, 41), (32, 4, 41), (1, 4, 41)],
}


def log_progress(report: dict, msg: str) -> None:
    elapsed = round(time.time() - report["_t0"], 1)
    line = f"[{elapsed:6.1f}s] {msg}"
    print(line, flush=True)
    report.setdefault("progress", []).append(line)
    PROGRESS_PATH.write_text("\n".join(report["progress"]) + "\n", encoding="utf-8")


def save_partial(report: dict) -> None:
    report["wall_seconds"] = round(time.time() - report["_t0"], 1)
    clean = {k: v for k, v in report.items() if k != "_t0"}
    OUT_PATH.write_text(json.dumps(clean, indent=2, default=str), encoding="utf-8")
    if "progress" in report:
        PROGRESS_PATH.write_text("\n".join(report["progress"]) + "\n", encoding="utf-8")


def mad(xs: list[float]) -> float:
    m = median(xs)
    return median(abs(x - m) for x in xs)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def expected_cuda_hash12(cu_path: Path) -> str:
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    h = hashlib.sha256(repr((arch, ())).encode())
    h.update(cu_path.read_bytes())
    return h.hexdigest()[:12]


def parse_fpn_flush_cap(cu_text: str, which: str) -> int:
    m = re.search(
        rf'extern "C" int gdn_win32_flush_all18_{which}_launch\b.*?const int grid = \(total_bh < (\d+)\) \? total_bh : (\d+);',
        cu_text,
        flags=re.S,
    )
    if not m or m.group(1) != m.group(2):
        raise RuntimeError(f"Could not parse {which} flush grid cap from s0_fp10_win32.cu")
    return int(m.group(1))


def read_fn_source_ast(py_path: Path, fn_name: str) -> str:
    text = py_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(py_path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            seg = ast.get_source_segment(text, node)
            if seg:
                return seg
    raise RuntimeError(f"Function {fn_name} not found in {py_path}")


def mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 999.0


def verify_l40s() -> dict:
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[env] nvidia-smi: {info}", flush=True)
    name_part = info.split(",")[0].strip().upper()
    mem_mib = int(info.split(",")[2].strip().split()[0])
    if "L40S" not in name_part or mem_mib < 40000:
        raise RuntimeError(f"Expected NVIDIA L40S >= 40GB, got: {info!r}")
    nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True).strip().splitlines()[-1]
    p = torch.cuda.get_device_properties(0)
    import triton
    return dict(
        label="NVIDIA L40S ONLY (no L4 projections)",
        nvidia_smi=info,
        nvcc=nvcc_out,
        gpu=p.name,
        sms=p.multi_processor_count,
        vram_mb=round(p.total_memory / 1048576, 1),
        l2_mb=round(p.L2_cache_size / 1048576, 1),
        cc=f"{p.major}.{p.minor}",
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        host_mem_avail_gb=round(mem_available_gb(), 2),
    )


def unload_all_cand_modules() -> None:
    cand_root = CAND_ROOT.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc:
            try:
                if Path(loc).resolve().is_relative_to(cand_root):
                    del sys.modules[k]
            except (ValueError, OSError):
                pass
    for nm in CAND_MOD_NAMES:
        sys.modules.pop(nm, None)
    kept = []
    for p in sys.path:
        drop = False
        if p:
            try:
                drop = Path(p).resolve().is_relative_to(cand_root)
            except (ValueError, OSError):
                drop = False
        if not drop:
            kept.append(p)
    sys.path[:] = kept


def _audit_cdll(nm: str, sub_dir: Path, lib_obj, cu_name: str, lib_prefix: str) -> dict:
    so_path = Path(lib_obj._name).resolve()
    if not so_path.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: {lib_prefix} loaded from unexpected path {so_path}")
    cu_path = sub_dir / cu_name
    exp_h12 = expected_cuda_hash12(cu_path)
    exp_name = f"{lib_prefix}_{exp_h12}.so"
    if so_path.name != exp_name:
        raise RuntimeError(f"{nm}: loaded {so_path.name}, expected {exp_name}")
    return dict(
        cu_sha256=sha256_file(cu_path),
        so_path=str(so_path),
        so_hash12=exp_h12,
        so_sha256=sha256_file(so_path),
        lib_id=id(lib_obj),
    )


def _audit_manifest_files(nm: str, sub_dir: Path, expected_files: dict | None) -> None:
    if expected_files:
        for fn, exp_sha in expected_files.items():
            got_sha = sha256_file(sub_dir / fn)
            if got_sha != exp_sha:
                raise RuntimeError(f"{nm}: uploaded {fn} sha256 {got_sha} != manifest {exp_sha}")


def _audit_gdn_flags(nm: str, sub_dir: Path, spec: dict) -> dict:
    dec_text = (sub_dir / "gdn_decode.cu").read_text(encoding="utf-8")
    pref_text = (sub_dir / "gdn_prefill.py").read_text(encoding="utf-8")
    has_gdn_dec_w8 = (
        ("template<bool Independent, int WARPS = 4>" in dec_text)
        and ("gdn_decode_kernel<true, 8>" in dec_text)
        and ("dim3 block(256);" in dec_text)
    )
    has_gdn_dec_base = (
        ("template<bool Independent>\n__global__ void gdn_decode_kernel(" in dec_text)
        and ("gdn_decode_kernel<true, 8>" not in dec_text)
    )
    has_gdn_pref_s38 = (
        ("EVEN_T: tl.constexpr = False," in pref_text)
        and ("v_tile = tl.program_id(0)" in pref_text)
        and ("if B * H * 4 < num_sms:" in pref_text)
        and ("scan_grid = (D // bv, B * H)" in pref_text)
    )
    has_gdn_pref_base = (
        ("bh = tl.program_id(0)" in pref_text)
        and ("EVEN_T: tl.constexpr = False," not in pref_text)
        and ("if B * H * 4 < num_sms:" not in pref_text)
    )
    if spec["gdn"]:
        if not (has_gdn_dec_w8 and has_gdn_pref_s38):
            raise RuntimeError(f"{nm}: expected gdn=True flags, got dec_w8={has_gdn_dec_w8} pref_s38={has_gdn_pref_s38}")
    else:
        if not (has_gdn_dec_base and has_gdn_pref_base):
            raise RuntimeError(f"{nm}: expected gdn=False flags, got dec_base={has_gdn_dec_base} pref_base={has_gdn_pref_base}")
    return dict(
        has_gdn_dec_w8=has_gdn_dec_w8,
        has_gdn_pref_s38=has_gdn_pref_s38,
    )


def _audit_win16_flags(nm: str, sub_dir: Path, spec: dict, bb_text: str, bk_text: str, sf_text: str) -> dict:
    has_bb_win16 = (
        ("(n_gdn, B, d.lin_heads, 16, d.lin_dk)" in bb_text)
        and ("(n_gdn, B, d.lin_heads, 16, d.lin_dv)" in bb_text)
        and ("(n_gdn, B, d.lin_heads, 16)" in bb_text)
    )
    has_bb_win32 = (
        ("(n_gdn, B, d.lin_heads, 32, d.lin_dk)" in bb_text)
        and ("(n_gdn, B, d.lin_heads, 32, d.lin_dv)" in bb_text)
        and ("(n_gdn, B, d.lin_heads, 32)" in bb_text)
    )
    has_bk_win16 = "constexpr int GDN_WIN_W = 16;" in bk_text
    has_bk_win32 = "constexpr int GDN_WIN_W = 32;" in bk_text
    has_sf_win16 = (
        ("constexpr int GDN_WIN_W = 16;" in sf_text)
        and ("constexpr int PAD_K = 24;" in sf_text)
        and ("a0_1" not in sf_text)
    )
    has_sf_win32 = (
        ("constexpr int GDN_WIN_W = 32;" in sf_text)
        and ("constexpr int PAD_K = 40;" in sf_text)
        and ("a0_1" in sf_text)
    )
    if spec["win16"]:
        if not (has_bb_win16 and has_bk_win16 and has_sf_win16):
            raise RuntimeError(
                f"{nm}: expected win16=True flags, got bb={has_bb_win16} bk={has_bk_win16} sf={has_sf_win16}"
            )
    else:
        if not (has_bb_win32 and has_bk_win32 and has_sf_win32):
            raise RuntimeError(
                f"{nm}: expected win16=False flags, got bb={has_bb_win32} bk={has_bk_win32} sf={has_sf_win32}"
            )
    return dict(
        win_w=(16 if spec["win16"] else 32),
        has_bb_win16=has_bb_win16,
        has_bk_win16=has_bk_win16,
        has_sf_win16=has_sf_win16,
    )


def load_slots_and_audit(nm: str, spec: dict, expected_files: dict | None):
    """Load submission slots without constructing a full Backbone (for Part 1 benchmarking)."""
    from gdnbench import load_submission

    unload_all_cand_modules()
    leftover = [k for k in CAND_MOD_NAMES if k in sys.modules]
    if leftover:
        raise RuntimeError(f"Stale candidate modules present before loading {nm}: {leftover}")

    sub_dir = (CAND_ROOT / nm).resolve()
    _audit_manifest_files(nm, sub_dir, expected_files)

    sub = load_submission(str(sub_dir))
    sol_globs = sub.slots.gdn_decode.__globals__
    sol_file = Path(sol_globs["__file__"]).resolve()
    if not sol_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: solution.py loaded from unexpected path {sol_file}")

    gp_fn = sol_globs["gdn_prefill_fast"]
    gp_globs = gp_fn.__globals__
    gp_file = Path(gp_globs["__file__"]).resolve()
    if not gp_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: gdn_prefill.py loaded from unexpected path {gp_file}")
    gp_mod = sys.modules.get("gdn_prefill")
    if gp_mod is None or Path(gp_mod.__file__).resolve() != gp_file:
        raise RuntimeError(f"{nm}: sys.modules['gdn_prefill'] mismatch vs {gp_file}")

    gdn_flags = _audit_gdn_flags(nm, sub_dir, spec)
    libs = {
        "gdn_dec": _audit_cdll(nm, sub_dir, sol_globs["_gdn_decode_lib"], "gdn_decode.cu", "gdn_decode_k"),
        "elem_conv": _audit_cdll(nm, sub_dir, sol_globs["_elem_conv_lib"], "elem_conv_kernels.cu", "elem_conv_k"),
        "solve_tril": _audit_cdll(nm, sub_dir, gp_globs["_solve_lib"], "solve_tril.cu", "solve_tril_k"),
    }
    audit = dict(
        cand=nm,
        spec=spec,
        solution_file=str(sol_file),
        solution_sha256=sha256_file(sol_file),
        gdn_prefill_file=str(gp_file),
        gdn_prefill_sha256=sha256_file(gp_file),
        gdn_prefill_fn_id=id(gp_fn),
        gdn_decode_fn_id=id(sub.slots.gdn_decode),
        gdn_flag=spec["gdn"],
        **gdn_flags,
        libs=libs,
    )
    handles = (sol_globs, gp_globs, gp_fn, sol_globs["_gdn_decode_lib"], sol_globs["_elem_conv_lib"], gp_globs["_solve_lib"])
    return sub.slots, audit, handles


def load_and_audit(nm: str, spec: dict, expected_files: dict | None, weights: dict, dims):
    from gdnbench import load_submission

    unload_all_cand_modules()
    leftover = [k for k in CAND_MOD_NAMES if k in sys.modules]
    if leftover:
        raise RuntimeError(f"Stale candidate modules present before loading {nm}: {leftover}")

    sub_dir = (CAND_ROOT / nm).resolve()
    _audit_manifest_files(nm, sub_dir, expected_files)

    sub = load_submission(str(sub_dir))
    sol_globs = sub.slots.gdn_decode.__globals__
    gp_fn = sol_globs["gdn_prefill_fast"]
    gp_globs = gp_fn.__globals__
    gp_file = Path(gp_globs["__file__"]).resolve()
    if not gp_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: gdn_prefill loaded from unexpected path {gp_file}")

    m = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)

    bb_globs = m.__class__.__init__.__globals__
    bb_file = Path(bb_globs["__file__"]).resolve()
    if not bb_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: backbone loaded from unexpected path {bb_file}")
    if bb_globs["gdn_prefill_fast"] is not gp_fn:
        raise RuntimeError(f"{nm}: backbone gdn_prefill_fast != solution gdn_prefill_fast")

    qgemm_fn = bb_globs["w8a8_i8_row_gemm"]
    qgemm_file = Path(qgemm_fn.__code__.co_filename).resolve()
    if not qgemm_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: w8a8_i8_row_gemm loaded from unexpected path {qgemm_file}")
    qgemm_src = read_fn_source_ast(qgemm_file, "w8a8_i8_row_gemm")
    if "1024 <= M <= 8192" not in qgemm_src:
        raise RuntimeError(f"{nm}: missing s35_gemm128 tile rule in w8a8_i8_row_gemm!")

    sage_fn = bb_globs["sage_attn_prefill_gqa"]
    sage_file = Path(sage_fn.__code__.co_filename).resolve()
    if not sage_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: sage_attn_prefill_gqa loaded from unexpected path {sage_file}")
    sage_mod = sys.modules.get("sage_attn")
    if sage_mod is None or not getattr(sage_mod, "__file__", None):
        raise RuntimeError(f"{nm}: sage_attn module missing from sys.modules")
    if Path(sage_mod.__file__).resolve() != sage_file:
        raise RuntimeError(f"{nm}: sys.modules['sage_attn']={sage_mod.__file__} != {sage_file}")

    bb_text = bb_file.read_text(encoding="utf-8")
    bk_text = (sub_dir / "backbone_kernels.cu").read_text(encoding="utf-8")
    sage_text = sage_file.read_text(encoding="utf-8")
    sf_text = (sub_dir / "s0_fp10_win32.cu").read_text(encoding="utf-8")

    # Verify Stage 35+37 invariants remain intact in all Stage 38 builds.
    fp10_cap = parse_fpn_flush_cap(sf_text, "fp10")
    fp12_cap = parse_fpn_flush_cap(sf_text, "fp12")
    if fp10_cap != 512 or fp12_cap != 512:
        raise RuntimeError(f"{nm}: unexpected flush caps fp10={fp10_cap}, fp12={fp12_cap} (expected 512/512)")

    has_cond_rescale = (
        ("Conditional rescale (FlashAttention-4, arXiv:2603.05451)" in bk_text)
        and (bk_text.count("if (t != t_start && m_new == m)") == 2)
    )
    has_adapt_splits = (
        ("def _choose_num_splits(B: int, num_sms: int, max_len: int = 0) -> int:" in bb_text)
        and ("cap = min(96, max(32, max_len // 64))" in bb_text)
        and ("_choose_num_splits(B, self.num_sms, max_len)" in bb_text)
    )
    has_fold2 = (
        ("def _sage2_attn_prefill_gqa_fold2_kernel(" in sage_text)
        and ("use_fold2 = (" in sage_text)
    )
    if not (has_cond_rescale and has_adapt_splits and has_fold2):
        raise RuntimeError(
            f"{nm}: inherited Stage 37 flag missing cond={has_cond_rescale} adapt={has_adapt_splits} fold2={has_fold2}"
        )

    gdn_flags = _audit_gdn_flags(nm, sub_dir, spec)
    win16_flags = _audit_win16_flags(nm, sub_dir, spec, bb_text, bk_text, sf_text)

    libs = {
        "bk": _audit_cdll(nm, sub_dir, bb_globs["_bk_lib"], "backbone_kernels.cu", "backbone_k"),
        "w6b": _audit_cdll(nm, sub_dir, bb_globs["_w6b_lib"], "w6_b1_lib.cu", "w6_b1_k"),
        "w4": _audit_cdll(nm, sub_dir, bb_globs["_w4_lib"], "w4_lm25.cu", "w4_lm25_k"),
        "sf": _audit_cdll(nm, sub_dir, bb_globs["_sf_lib"], "s0_fp10_win32.cu", "s0_fp10_win32_k"),
        "i8r": _audit_cdll(nm, sub_dir, bb_globs["_i8r_lib"], "i8_row_s34.cu", "i8_row_s34_k"),
        "gdn_dec": _audit_cdll(nm, sub_dir, sol_globs["_gdn_decode_lib"], "gdn_decode.cu", "gdn_decode_k"),
        "elem_conv": _audit_cdll(nm, sub_dir, sol_globs["_elem_conv_lib"], "elem_conv_kernels.cu", "elem_conv_k"),
        "solve_tril": _audit_cdll(nm, sub_dir, gp_globs["_solve_lib"], "solve_tril.cu", "solve_tril_k"),
    }

    sibling_files = {}
    for mod_nm in ("backbone", "quant_gemm", "gdn_prefill", "gdn_fused_epilogue", "sage_attn", "batched_lm32"):
        mod = sys.modules.get(mod_nm)
        if mod is not None and getattr(mod, "__file__", None):
            mp = Path(mod.__file__).resolve()
            if not mp.is_relative_to(sub_dir):
                raise RuntimeError(f"{nm}: sibling module {mod_nm} loaded from {mp}")
            sibling_files[mod_nm] = str(mp)

    audit = dict(
        cand=nm,
        spec=spec,
        backbone_file=str(bb_file),
        backbone_sha256=sha256_file(bb_file),
        quant_gemm_file=str(qgemm_file),
        quant_gemm_sha256=sha256_file(qgemm_file),
        sage_attn_file=str(sage_file),
        sage_attn_sha256=sha256_file(sage_file),
        gdn_prefill_file=str(gp_file),
        gdn_prefill_sha256=sha256_file(gp_file),
        sage_attn_fn_id=id(sage_fn),
        gdn_prefill_fn_id=id(gp_fn),
        has_gemm128_rule=True,
        has_s37_comb=True,
        fp10_flush_cap=fp10_cap,
        fp12_flush_cap=fp12_cap,
        gdn_flag=spec["gdn"],
        win16_flag=spec["win16"],
        **gdn_flags,
        **win16_flags,
        has_i8r=("w_qkvz_rq" in m.layers[0]),
        has_proj6=("proj6" in m.layers[12]),
        libs=libs,
        sibling_files=sibling_files,
        backbone_globals_id=id(bb_globs),
        qgemm_fn_id=id(qgemm_fn),
    )
    handles = (
        bb_globs, qgemm_fn, sage_fn, gp_fn, sol_globs,
        bb_globs["_bk_lib"], bb_globs["_w6b_lib"], bb_globs["_w4_lib"], bb_globs["_sf_lib"],
        sol_globs["_gdn_decode_lib"], gp_globs["_solve_lib"],
    )
    return m, audit, handles


def _logical_io_bytes(slot: str, shape, P) -> int | None:
    C, H, D, K = P.C, P.H, P.D, P.K
    if slot == "conv1d_prefill":
        B, T = shape
        return (2 * B * T * C + C * K + B * C * K) * 2
    if slot == "conv1d_decode":
        B = shape
        return (2 * B * C + 2 * B * C * K + C * K) * 2
    if slot == "gdn_decode":
        B = shape
        return B * C * 2 + 2 * B * H * 2 + 2 * H * 4 + B * H * D * 2 + 2 * B * H * D * D * 4
    if slot == "gated_rmsnorm":
        N = shape
        return 3 * N * D * 2 + D * 4
    return None


def _prefill_heuristic_cfg(shape, is_s38_gdn: bool, num_sms: int) -> dict:
    B, T = shape
    H, D = 16, 128
    if is_s38_gdn:
        if B * H * 4 < num_sms:
            bv = 16
        elif B * H * 2 < num_sms:
            bv = 32
        elif T >= 512 and (B * H * 2 >= num_sms * 2):
            bv = 32
        else:
            bv = 64
        if bv <= 32 and T >= 512 and (B * H * 2 >= num_sms * 2):
            bt = 32
            ns3 = 2
        else:
            bt = 64
            ns3 = 2 if bv == 16 else 1
        even_t = (T % bt == 0)
        grid = [D // bv, B * H]
    else:
        bv = 32 if (B * H * 2 < num_sms) else 64
        if bv == 64 and T >= 512 and (B * H * 2 >= num_sms * 2):
            bt = 32
            ns3 = 2
        else:
            bt = 64
            ns3 = 1
        even_t = None
        grid = [B * H, D // bv]
    return dict(bv=bv, bt=bt, ns3=ns3, even_t=even_t, grid=grid)


@torch.no_grad()
def run_part1_suite(specs: dict, man_variants: dict, report: dict) -> None:
    """Part 1 scoring kernel suite (10 PART1_SHAPES) + paired interleaved GDN benchmarks."""
    from gdnbench import baseline_slots, load_dims
    from gdnbench.backbone import SlotBackbone
    from gdnbench.kernel_bench import SPEC, LayerParams, check_case, clone_args, compare, make_inputs, reference_outputs, run_slot, shape_str, time_shape
    from gdnbench.timing import L2Flush, Spin
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    base_bb = SlotBackbone(weights, dims, baseline_slots())
    params = LayerParams(base_bb.model)
    del base_bb, weights
    gc.collect()
    torch.cuda.empty_cache()

    base_ref_slots = baseline_slots()
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    flush, spin = L2Flush(), Spin(1.0)

    # 1) All 10 PART1_SHAPES via gdnbench.kernel_bench.{make_inputs, check_case, time_shape}
    part1_out = {}
    for nm in ("s38_base", "s38_gdn"):
        if time.time() - report["_t0"] > 620:
            report["errors"][f"part1_{nm}"] = "skipped_time_budget"
            log_progress(report, f"[part1] skipped {nm} due to time budget")
            continue
        try:
            slots_obj, audit, handles = load_slots_and_audit(nm, specs[nm], man_variants.get(nm, {}).get("files"))
            report["module_audit"]["part1"][nm] = audit
            log_progress(
                report,
                f"[part1] loaded {nm} gdn={audit['gdn_flag']} "
                f"dec_so={audit['libs']['gdn_dec']['so_hash12']} pref={audit['gdn_prefill_sha256'][:12]}",
            )
            res_nm = {}
            for slot, shapes in PART1_SHAPES.items():
                fn = getattr(slots_obj, slot)
                ref_fn = getattr(base_ref_slots, slot)
                rows = []
                for j, s in enumerate(shapes):
                    s_str = shape_str(s)
                    if time.time() - report["_t0"] > 680:
                        rows.append(dict(shape=s_str, skipped="time_budget"))
                        continue
                    try:
                        args = make_inputs(slot, s, params, seed=2000 + j)
                        ok, metrics = check_case(fn, slot, args)
                        row = dict(
                            shape=s_str,
                            passed=bool(ok),
                            metrics=metrics,
                            worst_rel_l2=max((m.get("rel_l2", 0.0) for m in metrics), default=None),
                            worst_max_rel=max((m.get("max_rel", 0.0) for m in metrics), default=None),
                        )
                        if slot == "gdn_prefill":
                            row["heuristic_cfg"] = _prefill_heuristic_cfg(s, specs[nm]["gdn"], num_sms)
                        elif slot == "gdn_decode":
                            is_w8 = specs[nm]["gdn"] and (s >= 64)
                            row["kernel_cfg"] = dict(
                                independent=(s >= 64),
                                warps=(8 if is_w8 else 4),
                                grid=(s * 16 * (2 if is_w8 else 4)),
                                block=(256 if is_w8 else 128),
                            )
                        if not ok:
                            row["error"] = "; ".join(m["error"] for m in metrics if "error" in m)
                            log_progress(report, f"[part1] {nm} {slot} {s_str} FAIL {row['error'][:160]}")
                        else:
                            t, terr = time_shape(slot, fn, ref_fn, s, params, flush, spin, quick=False)
                            if terr:
                                row["passed"] = False
                                row["error"] = terr
                                log_progress(report, f"[part1] {nm} {slot} {s_str} FAIL(timing) {terr[:160]}")
                            else:
                                b_ms = t["baseline"]["median_ms"]
                                s_ms = t["submission"]["median_ms"]
                                nbytes = _logical_io_bytes(slot, s, params)
                                bw = (nbytes / (s_ms * 1e-3) / 1e9) if nbytes is not None else None
                                row.update(
                                    baseline_ms=b_ms,
                                    baseline_min_ms=t["baseline"]["min_ms"],
                                    submission_ms=s_ms,
                                    submission_min_ms=t["submission"]["min_ms"],
                                    speedup=b_ms / s_ms,
                                    reps=t["baseline"]["reps"],
                                    logical_bytes=nbytes,
                                    eff_bw_gbs=(round(bw, 1) if bw is not None else None),
                                )
                                bw_s = f"{bw:7.1f}GB/s" if bw is not None else "N/A"
                                log_progress(
                                    report,
                                    f"[part1] {nm:8s} {slot:14s} {s_str:>9s} PASS "
                                    f"base={b_ms:.4f}ms sub={s_ms:.4f}ms ({b_ms/s_ms:.2f}x) {bw_s} reps={row['reps']}",
                                )
                        del args
                    except Exception as ex:
                        row = dict(shape=s_str, passed=False, error=repr(ex))
                        report["errors"][f"part1_{nm}_{slot}_{s_str}"] = repr(ex)
                        log_progress(report, f"[ERROR] part1 {nm} {slot} {s_str}: {ex}")
                    rows.append(row)
                    torch.cuda.empty_cache()
                res_nm[slot] = rows

            # Extra odd-T sanity checks on s38_gdn gdn_prefill (EVEN_T=False branch at BV=16/32)
            if nm == "s38_gdn":
                extra = []
                for j, s in enumerate(((1, 513), (2, 511), (64, 513))):
                    s_str = shape_str(s)
                    try:
                        args = make_inputs("gdn_prefill", s, params, seed=2400 + j)
                        ok, metrics = check_case(slots_obj.gdn_prefill, "gdn_prefill", args)
                        extra.append(dict(
                            shape=s_str,
                            passed=bool(ok),
                            heuristic_cfg=_prefill_heuristic_cfg(s, True, num_sms),
                            metrics=metrics,
                            error=("; ".join(m["error"] for m in metrics if "error" in m) if not ok else None),
                        ))
                        log_progress(report, f"[part1 extra] s38_gdn gdn_prefill {s_str} {'PASS' if ok else 'FAIL'}")
                        del args
                    except Exception as ex:
                        extra.append(dict(shape=s_str, passed=False, error=repr(ex)))
                        log_progress(report, f"[ERROR] part1 extra s38_gdn gdn_prefill {s_str}: {ex}")
                    torch.cuda.empty_cache()
                res_nm["gdn_prefill_extra_odd"] = extra

            part1_out[nm] = res_nm
            del slots_obj, handles
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
        except Exception as ex:
            report["errors"][f"part1_{nm}"] = repr(ex)
            log_progress(report, f"[ERROR] part1 {nm}: {ex}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
    report["part1_scoring"] = part1_out

    # 2) Repeated paired interleaved timing (s38_base vs s38_gdn) for changed GDN kernels
    if time.time() - report["_t0"] > 690:
        report["errors"]["part1_gdn_paired"] = "skipped_time_budget"
        log_progress(report, "[part1 paired] skipped due to time budget")
        del flush, spin
        return

    try:
        b_slots, b_audit, b_h = load_slots_and_audit("s38_base", specs["s38_base"], man_variants.get("s38_base", {}).get("files"))
        unload_all_cand_modules()
        c_slots, c_audit, c_h = load_slots_and_audit("s38_gdn", specs["s38_gdn"], man_variants.get("s38_gdn", {}).get("files"))
        unload_all_cand_modules()

        assert b_h[0] is not c_h[0] and b_h[1] is not c_h[1] and b_h[2] is not c_h[2]
        assert b_audit["libs"]["gdn_dec"]["so_path"] != c_audit["libs"]["gdn_dec"]["so_path"]
        assert b_audit["libs"]["gdn_dec"]["so_hash12"] != c_audit["libs"]["gdn_dec"]["so_hash12"]
        assert b_audit["gdn_prefill_file"] != c_audit["gdn_prefill_file"]
        assert b_audit["gdn_prefill_sha256"] != c_audit["gdn_prefill_sha256"]
        assert b_audit["gdn_decode_fn_id"] != c_audit["gdn_decode_fn_id"]
        assert b_audit["gdn_prefill_fn_id"] != c_audit["gdn_prefill_fn_id"]
        report["module_audit"]["part1_paired"] = {"base": b_audit, "cand": c_audit}
        log_progress(
            report,
            f"[part1 paired] isolated s38_base(dec={b_audit['libs']['gdn_dec']['so_hash12']},"
            f"pref={b_audit['gdn_prefill_sha256'][:12]}) vs "
            f"s38_gdn(dec={c_audit['libs']['gdn_dec']['so_hash12']},"
            f"pref={c_audit['gdn_prefill_sha256'][:12]})",
        )

        paired_gdn = {}
        for slot, items in GDN_PAIRED_SHAPES.items():
            b_fn = getattr(b_slots, slot)
            c_fn = getattr(c_slots, slot)
            inplace = SPEC[slot]["inplace"]
            slot_res = {}
            for s, warmup, nreps in items:
                s_str = shape_str(s)
                if time.time() - report["_t0"] > 740:
                    slot_res[s_str] = dict(skipped="time_budget")
                    continue
                try:
                    # Two clean untouched input sets; separate cloned work buffers for base and cand.
                    sets = [make_inputs(slot, s, params, seed=3800 + k) for k in range(2)]
                    refs = [reference_outputs(slot, a) for a in sets]
                    work_b = [clone_args(a) for a in sets]
                    work_c = [clone_args(a) for a in sets]
                    non_inplace_b = [
                        {i: a[i].clone() for i in range(len(a)) if isinstance(a[i], torch.Tensor) and i not in inplace}
                        for a in sets
                    ]
                    non_inplace_c = [
                        {i: a[i].clone() for i in range(len(a)) if isinstance(a[i], torch.Tensor) and i not in inplace}
                        for a in sets
                    ]

                    # Pre-check direct base vs cand parity on clean clone (without mutating sets).
                    cb_a, cc_a = clone_args(sets[0]), clone_args(sets[0])
                    outs_b = run_slot(b_fn, slot, cb_a)
                    outs_c = run_slot(c_fn, slot, cc_a)
                    torch.cuda.synchronize()
                    ok_b, m_b = compare(slot, outs_b, refs[0])
                    ok_c, m_c = compare(slot, outs_c, refs[0])
                    diffs_bc = []
                    for oi, (ob, oc) in enumerate(zip(outs_b, outs_c)):
                        d = (ob.float() - oc.float()).abs()
                        diffs_bc.append(dict(
                            index=oi,
                            max_abs=float(d.max()),
                            mean_abs=float(d.mean()),
                            rel_l2=float(d.norm() / max(ob.float().norm().item(), 1e-30)),
                            bitwise_eq=bool(torch.equal(ob, oc)),
                        ))
                    del cb_a, cc_a, outs_b, outs_c
                    if not (ok_b and ok_c):
                        slot_res[s_str] = dict(
                            passed=False,
                            base_ok=bool(ok_b), base_metrics=m_b,
                            cand_ok=bool(ok_c), cand_metrics=m_c,
                            base_vs_cand=diffs_bc,
                        )
                        log_progress(report, f"[part1 paired] {slot} {s_str} PARITY FAIL base_ok={ok_b} cand_ok={ok_c}")
                        del sets, refs, work_b, work_c, non_inplace_b, non_inplace_c
                        torch.cuda.empty_cache()
                        continue

                    t_b, t_c = [], []
                    for it in range(warmup + nreps):
                        set_idx = it % 2
                        order = ("b", "c") if (it % 2 == 0) else ("c", "b")
                        for who in order:
                            wb = work_b[set_idx] if who == "b" else work_c[set_idx]
                            # Restore in-place arguments from clean untouched snapshot before EVERY call.
                            for i in inplace:
                                wb[i].copy_(sets[set_idx][i])
                            fn = b_fn if who == "b" else c_fn
                            flush()
                            spin()
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                            out = fn(*wb)
                            e1.record()
                            e1.synchronize()
                            if it >= warmup:
                                (t_b if who == "b" else t_c).append(e0.elapsed_time(e1))
                            # Re-check outputs + non-inplace immutability on first 2 and last rep.
                            if it in (0, warmup, warmup + nreps - 1):
                                outs = (list(out) if isinstance(out, (tuple, list)) else [out]) + [wb[i] for i in inplace]
                                ok_r, mr = compare(slot, outs, refs[set_idx])
                                if not ok_r:
                                    raise RuntimeError(f"{who} failed output check at it={it}: {mr}")
                                orig_map = non_inplace_b[set_idx] if who == "b" else non_inplace_c[set_idx]
                                for idx_t, orig_t in orig_map.items():
                                    if not torch.equal(wb[idx_t], orig_t):
                                        raise RuntimeError(f"{who} mutated non-inplace input arg {idx_t}")

                    mb, mc = median(t_b), median(t_c)
                    bmad, cmad = mad(t_b), mad(t_c)
                    wins = sum(c < b for b, c in zip(t_b, t_c))
                    ties = sum(c == b for b, c in zip(t_b, t_c))
                    losses = sum(c > b for b, c in zip(t_b, t_c))
                    pr = median(b / c for b, c in zip(t_b, t_c))
                    nbytes = _logical_io_bytes(slot, s, params)
                    slot_res[s_str] = dict(
                        passed=True,
                        base_med_ms=mb, base_mad_ms=bmad,
                        cand_med_ms=mc, cand_mad_ms=cmad,
                        speedup=mb / mc,
                        pair_ratio_med=pr,
                        wins=wins, ties=ties, losses=losses, reps=nreps, warmup=warmup,
                        base_times_ms=t_b, cand_times_ms=t_c,
                        logical_bytes=nbytes,
                        base_eff_bw_gbs=(round(nbytes / (mb * 1e-3) / 1e9, 1) if nbytes else None),
                        cand_eff_bw_gbs=(round(nbytes / (mc * 1e-3) / 1e9, 1) if nbytes else None),
                        base_metrics=m_b, cand_metrics=m_c,
                        base_vs_cand=diffs_bc,
                        base_cfg=(_prefill_heuristic_cfg(s, False, num_sms) if slot == "gdn_prefill" else dict(warps=4, block=128, grid=s * 16 * 4)),
                        cand_cfg=(_prefill_heuristic_cfg(s, True, num_sms) if slot == "gdn_prefill" else dict(warps=(8 if s >= 64 else 4), block=(256 if s >= 64 else 128), grid=s * 16 * (2 if s >= 64 else 4))),
                    )
                    log_progress(
                        report,
                        f"[part1 paired] {slot:12s} {s_str:>9s} "
                        f"{mb:.4f}+-{bmad:.4f}->{mc:.4f}+-{cmad:.4f}ms "
                        f"sp={mb/mc:.4f}x pr={pr:.4f}x wins={wins}/{ties}/{losses} (n={nreps})",
                    )
                    del sets, refs, work_b, work_c, non_inplace_b, non_inplace_c
                except Exception as ex:
                    slot_res[s_str] = dict(passed=False, error=repr(ex))
                    report["errors"][f"part1_paired_{slot}_{s_str}"] = repr(ex)
                    log_progress(report, f"[ERROR] part1 paired {slot} {s_str}: {ex}")
                torch.cuda.empty_cache()
            paired_gdn[slot] = slot_res
            save_partial(report)
        report["part1_gdn_paired"] = paired_gdn
        del b_slots, c_slots, b_h, c_h
    except Exception as ex:
        report["errors"]["part1_gdn_paired"] = repr(ex)
        log_progress(report, f"[ERROR] part1_gdn_paired setup: {ex}")
    finally:
        del flush, spin
        unload_all_cand_modules()
        gc.collect()
        torch.cuda.empty_cache()
        save_partial(report)


def _summarize_step_boundaries(step_stats: list[dict], centers: tuple[int, ...], radius: int = 2) -> dict:
    """Summarize per-step (0-indexed decode step k = 0..) around merge boundaries."""
    out = {}
    n_steps = len(step_stats)
    for c in centers:
        lo = max(0, c - radius)
        hi = min(n_steps, c + radius + 1)
        if lo >= hi:
            continue
        window = step_stats[lo:hi]
        out[f"around_{c}"] = [
            dict(
                decode_step_k=st["decode_step_k"],
                n=st["n"],
                misses=st["misses"],
                top1=(1.0 - st["misses"] / st["n"]) if st["n"] else None,
                kl=(st["kl_sum"] / st["n"]) if st["n"] else None,
            )
            for st in window
        ]
    return out


def iter_cases():
    from gdnbench.e2e_bench import load_test_set, make_test_set
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text(encoding="utf-8"))["token_ids"]
    for p, c in load_test_set():
        yield "dev", p, c[:, :-1], True

    def emit(name, batches):
        for bc in batches:
            yield name, torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False

    yield from emit("b1_stress", make_test_set([tokens], [(1, t, 256) for t in (64, 192, 384, 512)], seed=4201)["batches"])
    yield from emit("b1_stress_2", json.loads((HERE / "experiments/heldout32.json").read_text(encoding="utf-8"))["batches"])
    for seed in (810, 1234, 2025, 31415):
        yield from emit(f"s32_{seed}", make_test_set([tokens], [(32, 256, 96)], seed=seed)["batches"])


@torch.no_grad()
def run_gate_all(cands: list[str], specs: dict, man_variants: dict, report: dict) -> None:
    from gdnbench import baseline_slots, load_dims
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    cases = list(iter_cases())
    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    refs = []
    for name, p, c, pre in cases:
        y = ref_bb.prefill(p, p.shape[1] + c.shape[1] + int(pre))
        buf = torch.empty((c.shape[1] + int(pre), len(p), dims.vocab), dtype=y.dtype, device="cpu")
        for j in range(len(buf)):
            if j >= int(pre):
                y = ref_bb.decode(c[:, j - int(pre)])
            buf[j].copy_(y)
        refs.append(buf)
        ref_bb.cache = None
    del ref_bb
    gc.collect()
    torch.cuda.empty_cache()

    s32_step_agg = {}
    for nm in cands:
        if time.time() - report["_t0"] > 920:
            report["errors"][f"gate_{nm}"] = "skipped_time_budget"
            log_progress(report, f"[gate] skipped {nm} due to time budget")
            break
        try:
            exp_files = man_variants.get(nm, {}).get("files")
            m, audit, _ = load_and_audit(nm, specs[nm], exp_files, weights, dims)
            report["module_audit"]["gate"][nm] = audit
            log_progress(
                report,
                f"[gate] loaded {nm} gdn={audit['gdn_flag']} win16={audit['win16_flag']} "
                f"W={audit['win_w']} bk={audit['libs']['bk']['so_hash12']} sf={audit['libs']['sf']['so_hash12']}",
            )
            stats = {}
            per_step_s32 = [dict(decode_step_k=k, n=0, misses=0, kl_sum=0.0) for k in range(96)]
            for (name, p, c, pre), rbuf in zip(cases, refs):
                m._release_workspace()
                y = m.prefill(p, p.shape[1] + c.shape[1] + int(pre))
                for j in range(len(rbuf)):
                    if j >= int(pre):
                        y = m.decode(c[:, j - int(pre)])
                    ok, _, kl, fin = _compare(rbuf[j].cuda(), y, dims.vocab)
                    assert fin, f"non-finite logits on {nm} {name} j={j}"
                    r = stats.setdefault(name, [0, 0, 0.0])
                    r[0] += len(ok)
                    r[1] += int((~ok).sum())
                    r[2] += float(kl.sum())
                    if name.startswith("s32_") and not pre and j < 96:
                        st = per_step_s32[j]
                        st["n"] += len(ok)
                        st["misses"] += int((~ok).sum())
                        st["kl_sum"] += float(kl.sum())
            m._release_workspace()
            del m
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            rep = {}
            for name, (n, e, k) in stats.items():
                top1 = 1.0 - e / n
                kl_mean = k / n
                rep[name] = dict(
                    n=n, misses=e, top1=top1, kl=kl_mean,
                    passed=(top1 >= 0.984 and kl_mean <= 0.005),
                )
            all_ok = all(v["passed"] for v in rep.values())
            report["gate"][nm] = dict(all_passed=all_ok, groups=rep)
            s32_step_agg[nm] = dict(
                note="Aggregated across s32_810/1234/2025/31415 (4x32=128 seqs, 0-indexed decode_step_k). "
                     "win16 flushes AFTER k=15,31,47,63,79 (visible at k=16,32,48,64,80); "
                     "win32 flushes AFTER k=31,63 (visible at k=32,64).",
                boundaries=_summarize_step_boundaries(per_step_s32, (15, 31, 47, 63, 79), radius=2),
                per_step=[
                    dict(decode_step_k=st["decode_step_k"], n=st["n"], misses=st["misses"],
                         top1=(1.0 - st["misses"] / st["n"]), kl=(st["kl_sum"] / st["n"]))
                    for st in per_step_s32 if st["n"] > 0
                ],
            )
            summary = " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in rep.items())
            log_progress(report, f"[gate] {nm:12s} {'PASS' if all_ok else 'FAIL'}  {summary}")
            save_partial(report)
        except Exception as e:
            report["errors"][f"gate_{nm}"] = repr(e)
            log_progress(report, f"[ERROR] gate {nm}: {e}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
    report["merge_boundary_s32"] = s32_step_agg
    del refs, weights
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def _time_paired_shapes(bm, cm, shapes, seed_base: int) -> dict:
    out = {}
    for lbl, B, T, steps, warmup, nreps in shapes:
        t_b, t_c = [], []
        for it in range(warmup + nreps):
            g = torch.Generator(device="cuda").manual_seed(seed_base + B + T + it)
            prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
            ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
            order = ("b", "c") if it % 2 == 0 else ("c", "b")
            for who in order:
                m = bm if who == "b" else cm
                m._release_workspace()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                if steps == 0:
                    torch.cuda.synchronize()
                    e0.record()
                    o = m.prefill(prompt, T)
                    e1.record()
                    e1.synchronize()
                else:
                    m.prefill(prompt, T + steps)
                    m.decode(ids[0])
                    m.decode(ids[1])
                    m.prefill(prompt, T + steps)
                    torch.cuda.synchronize()
                    e0.record()
                    for tok in ids:
                        o = m.decode(tok)
                    e1.record()
                    e1.synchronize()
                assert torch.isfinite(o).all(), f"non-finite output on {lbl}"
                if it >= warmup:
                    (t_b if who == "b" else t_c).append(e0.elapsed_time(e1))
                m._release_workspace()
        mb, mc = median(t_b), median(t_c)
        bmad, cmad = mad(t_b), mad(t_c)
        wins = sum(c < b for b, c in zip(t_b, t_c))
        ties = sum(c == b for b, c in zip(t_b, t_c))
        losses = sum(c > b for b, c in zip(t_b, t_c))
        pair_ratios = [b / c for b, c in zip(t_b, t_c)]
        out[lbl] = dict(
            base_med=mb, base_mad=bmad,
            cand_med=mc, cand_mad=cmad,
            speedup=mb / mc,
            pair_ratio_med=median(pair_ratios),
            wins=wins, ties=ties, losses=losses, reps=nreps,
            base_times=t_b, cand_times=t_c,
        )
        print(
            f"  {lbl:12s} {mb:8.3f}+-{bmad:.3f} -> {mc:8.3f}+-{cmad:.3f}  "
            f"sp={mb/mc:.4f}x  wins={wins}/{nreps}",
            flush=True,
        )
        torch.cuda.empty_cache()
    return out


def _verify_pair_isolation(b_nm: str, c_nm: str, b_spec: dict, c_spec: dict, b_audit: dict, c_audit: dict, b_h, c_h) -> None:
    for idx in range(len(b_h)):
        assert b_h[idx] is not c_h[idx], f"{b_nm} vs {c_nm}: shared handle index {idx}"
    assert b_audit["backbone_file"] != c_audit["backbone_file"]
    assert b_audit["quant_gemm_file"] != c_audit["quant_gemm_file"]
    assert b_audit["sage_attn_file"] != c_audit["sage_attn_file"]
    assert b_audit["gdn_prefill_file"] != c_audit["gdn_prefill_file"]
    assert b_audit["sage_attn_fn_id"] != c_audit["sage_attn_fn_id"]
    assert b_audit["gdn_prefill_fn_id"] != c_audit["gdn_prefill_fn_id"]
    for lk in ("bk", "w6b", "w4", "sf", "i8r", "gdn_dec", "elem_conv", "solve_tril"):
        assert b_audit["libs"][lk]["so_path"] != c_audit["libs"][lk]["so_path"]
    if b_spec["gdn"] != c_spec["gdn"]:
        assert b_audit["libs"]["gdn_dec"]["so_hash12"] != c_audit["libs"]["gdn_dec"]["so_hash12"]
        assert b_audit["gdn_prefill_sha256"] != c_audit["gdn_prefill_sha256"]
    if b_spec["win16"] != c_spec["win16"]:
        assert b_audit["libs"]["bk"]["so_hash12"] != c_audit["libs"]["bk"]["so_hash12"]
        assert b_audit["libs"]["sf"]["so_hash12"] != c_audit["libs"]["sf"]["so_hash12"]
        assert b_audit["backbone_sha256"] != c_audit["backbone_sha256"]
        assert b_audit["win_w"] != c_audit["win_w"]


@torch.no_grad()
def run_paired_pairs(pairs: list[tuple[str, str]], specs: dict, man_variants: dict, report: dict) -> None:
    from gdnbench import load_dims
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    # 5 competition shapes + 2 dev shapes (8x4096x0, 64x1024x32).
    shapes = [
        ("1x4096x0", 1, 4096, 0, 2, 5),
        ("8x512x0", 8, 512, 0, 2, 5),
        ("8x4096x0", 8, 4096, 0, 2, 4),
        ("1x512x32", 1, 512, 32, 2, 5),
        ("1x4096x32", 1, 4096, 32, 2, 5),
        ("32x256x32", 32, 256, 32, 2, 5),
        ("64x1024x32", 64, 1024, 32, 2, 5),
    ]
    for b_nm, c_nm in pairs:
        if time.time() - report["_t0"] > 1020:
            report["errors"][f"paired_{b_nm}_vs_{c_nm}"] = "skipped_time_budget"
            log_progress(report, f"[paired] skipped {b_nm}_vs_{c_nm} due to time budget")
            break
        key = f"{b_nm}_vs_{c_nm}"
        try:
            bm, b_audit, b_h = load_and_audit(b_nm, specs[b_nm], man_variants.get(b_nm, {}).get("files"), weights, dims)
            unload_all_cand_modules()
            cm, c_audit, c_h = load_and_audit(c_nm, specs[c_nm], man_variants.get(c_nm, {}).get("files"), weights, dims)
            unload_all_cand_modules()
            _verify_pair_isolation(b_nm, c_nm, specs[b_nm], specs[c_nm], b_audit, c_audit, b_h, c_h)
            report["module_audit"]["paired"][key] = {"base": b_audit, "cand": c_audit}
            log_progress(
                report,
                f"[paired L40S] {key} b(gdn={b_audit['gdn_flag']},W={b_audit['win_w']}) "
                f"c(gdn={c_audit['gdn_flag']},W={c_audit['win_w']})",
            )
            report["paired"][key] = _time_paired_shapes(bm, cm, shapes, seed_base=13800)
            del bm, cm, b_h, c_h
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
        except Exception as e:
            report["errors"][f"paired_{key}"] = repr(e)
            log_progress(report, f"[ERROR] paired {key}: {e}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
    del weights
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_long_and_batched_probes(cands: list[str], specs: dict, man_variants: dict, report: dict) -> None:
    from gdnbench import baseline_slots, load_dims
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text(encoding="utf-8"))["token_ids"]
    seq = (tokens * ((8500 // len(tokens)) + 1))[:8256]

    def make_batch(B: int, T: int, steps: int):
        p_rows, c_rows = [], []
        n = len(tokens)
        for i in range(B):
            off = (i * 37) % n
            stream_toks = (tokens[off:] + tokens[:off])
            need = T + steps
            full = (stream_toks * ((need // n) + 1))[:need]
            p_rows.append(full[:T])
            c_rows.append(full[T:need])
        return torch.tensor(p_rows, device="cuda"), torch.tensor(c_rows, device="cuda")

    long_cases = [
        ("1x4096+32", torch.tensor([seq[:4096]], device="cuda"), torch.tensor([seq[4096:4128]], device="cuda")),
        ("8x512+8", torch.tensor([seq[i * 512:(i + 1) * 512] for i in range(8)], device="cuda"),
         torch.tensor([seq[(i + 1) * 512:(i + 1) * 512 + 8] for i in range(8)], device="cuda")),
        ("1x1024+8", torch.tensor([seq[:1024]], device="cuda"), torch.tensor([seq[1024:1032]], device="cuda")),
        ("32x64+40", *make_batch(32, 64, 40)),
    ]
    if mem_available_gb() >= 6.0:
        long_cases.append(("64x64+40", *make_batch(64, 64, 40)))
    else:
        report["errors"]["long_64x64+40"] = f"skipped_low_mem_{mem_available_gb():.2f}GB"

    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    refs = {}
    for lnm, p, c in long_cases:
        y = ref_bb.prefill(p, p.shape[1] + c.shape[1])
        buf = [y.cpu()]
        for j in range(c.shape[1]):
            buf.append(ref_bb.decode(c[:, j]).cpu())
        refs[lnm] = buf
        ref_bb.cache = None
    del ref_bb
    gc.collect()
    torch.cuda.empty_cache()

    merge_probes = {}
    for nm in cands:
        if time.time() - report["_t0"] > 1100:
            report["errors"][f"long_{nm}"] = "skipped_time_budget"
            log_progress(report, f"[long] skipped {nm} due to time budget")
            break
        try:
            m, audit, _ = load_and_audit(nm, specs[nm], man_variants.get(nm, {}).get("files"), weights, dims)
            report["module_audit"]["long_parity"][nm] = audit
            report["long_parity"][nm] = {}
            merge_probes[nm] = {}
            for lnm, p, c in long_cases:
                m._release_workspace()
                y = m.prefill(p, p.shape[1] + c.shape[1])
                n = e = 0
                kls = 0.0
                per_step = []
                for j in range(len(refs[lnm])):
                    if j > 0:
                        y = m.decode(c[:, j - 1])
                    ok, _, kl, fin = _compare(refs[lnm][j].cuda(), y, dims.vocab)
                    assert fin, f"non-finite logits on long {nm} {lnm} j={j}"
                    nj = len(ok)
                    ej = int((~ok).sum())
                    klj = float(kl.sum())
                    n += nj
                    e += ej
                    kls += klj
                    if j > 0 and lnm in ("32x64+40", "64x64+40"):
                        per_step.append(dict(decode_step_k=j - 1, n=nj, misses=ej, kl_sum=klj))
                top1 = 1.0 - e / n
                kl_mean = kls / n
                report["long_parity"][nm][lnm] = dict(
                    n=n, misses=e, top1=top1, kl=kl_mean, finite=True,
                )
                if per_step:
                    merge_probes[nm][lnm] = dict(
                        note="0-indexed decode_step_k (j=k+1). win16 flushes AFTER k=15,31 (visible at k=16,32); win32 AFTER k=31 (visible at k=32).",
                        boundaries=_summarize_step_boundaries(per_step, (15, 31), radius=2),
                        per_step=[
                            dict(decode_step_k=st["decode_step_k"], n=st["n"], misses=st["misses"],
                                 top1=(1.0 - st["misses"] / st["n"]), kl=(st["kl_sum"] / st["n"]))
                            for st in per_step
                        ],
                    )
            log_progress(
                report,
                f"[long] {nm:12s} " + " ".join(
                    f"{k}={v['misses']}/{v['n']}({v['kl']:.6f})"
                    for k, v in report["long_parity"][nm].items()
                ),
            )
            m._release_workspace()
            del m
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
        except Exception as ex:
            report["errors"][f"long_{nm}"] = repr(ex)
            log_progress(report, f"[ERROR] long {nm}: {ex}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
    report["merge_boundary_long"] = merge_probes
    del refs
    gc.collect()
    torch.cuda.empty_cache()

    # Budget-gated paired >32 decode timing probe (distinct backbones Win32 vs Win16: 2 flushes vs 1 flush in 40 steps).
    for b_nm, c_nm in (("s38_base", "s38_win16"), ("s38_base", "s38_comb")):
        if time.time() - report["_t0"] > 1100:
            report["errors"][f"batched_gt32_{b_nm}_vs_{c_nm}"] = "skipped_time_budget"
            break
        key = f"{b_nm}_vs_{c_nm}"
        try:
            bm, b_audit, b_h = load_and_audit(b_nm, specs[b_nm], man_variants.get(b_nm, {}).get("files"), weights, dims)
            unload_all_cand_modules()
            cm, c_audit, c_h = load_and_audit(c_nm, specs[c_nm], man_variants.get(c_nm, {}).get("files"), weights, dims)
            unload_all_cand_modules()
            _verify_pair_isolation(b_nm, c_nm, specs[b_nm], specs[c_nm], b_audit, c_audit, b_h, c_h)
            log_progress(report, f"[probe timing] {key} batched >32 decode (32x256x40, 64x256x40)")
            report["batched_gt32_timing"][key] = _time_paired_shapes(
                bm, cm,
                [("32x256x40", 32, 256, 40, 2, 4), ("64x256x40", 64, 256, 40, 2, 4)],
                seed_base=13980,
            )
            del bm, cm, b_h, c_h
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
        except Exception as ex:
            report["errors"][f"batched_gt32_{key}"] = repr(ex)
            log_progress(report, f"[ERROR] batched_gt32 {key}: {ex}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)

    del weights
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    t0 = time.time()
    sys.path.insert(0, str(HERE))
    cands = json.loads(os.environ["S38_CANDS"])
    pairs = [tuple(x) for x in json.loads(os.environ["S38_PAIRS"])]
    specs = json.loads(os.environ["S38_SPECS"])
    manifest = json.loads(os.environ["S38_MANIFEST"])
    man_variants = manifest.get("variants", {})

    report = {
        "_t0": t0,
        "env": verify_l40s(),
        "cands": cands,
        "specs": specs,
        "pairs": [list(p) for p in pairs],
        "build_manifest": manifest,
        "eval": {},
        "part1_scoring": {},
        "part1_gdn_paired": {},
        "gate": {},
        "merge_boundary_s32": {},
        "paired": {},
        "long_parity": {},
        "merge_boundary_long": {},
        "batched_gt32_timing": {},
        "module_audit": {"part1": {}, "part1_paired": {}, "gate": {}, "paired": {}, "long_parity": {}},
        "errors": {},
        "progress": [],
    }
    log_progress(report, f"Stage 38 L40S start: cands={cands} pairs={[list(p) for p in pairs]}")
    save_partial(report)

    print("\n=== [1/5] Full official evaluate.py (base + comb, 58/58 kernels + dev E2E) ===", flush=True)
    eval_list = ["s38_base", "s38_comb"]
    for nm in eval_list:
        if time.time() - t0 > 450:
            report["errors"][f"eval_{nm}"] = "skipped_time_budget"
            log_progress(report, f"[eval] skipped {nm} due to time budget")
            break
        out_f = f"/tmp/eval_{nm}.json"
        try:
            subprocess.run(
                ["python", "evaluate.py", str(CAND_ROOT / nm), "--out", out_f],
                cwd=str(HERE),
                check=True,
            )
            data = json.loads(Path(out_f).read_text(encoding="utf-8"))
            report["eval"][nm] = data
            e = data["e2e"]
            t = {x["scenario"]: f"{x['submission_ms']}ms ({x['speedup']}x)" for x in e["timing"]}
            k_status = {k: f"{'PASS' if v['passed'] else 'FAIL'}({v['speedup']:.2f}x)" for k, v in data["kernels"].items()}
            log_progress(
                report,
                f"[eval] {nm:10s} geomean={e['speedup']:.4f}x  {t}  "
                f"dev={e['correctness']['mismatches']}({e['correctness']['kl_mean']:.5f})  kernels={k_status}",
            )
            save_partial(report)
        except Exception as ex:
            report["errors"][f"eval_{nm}"] = repr(ex)
            log_progress(report, f"[ERROR] eval {nm}: {ex}")
            save_partial(report)

    # If s38_comb failed E2E or kernels (e.g., Part 1 issue), run official evaluate.py on s38_win16 independently.
    comb_ev = report["eval"].get("s38_comb")
    comb_ok = bool(
        comb_ev
        and comb_ev.get("e2e", {}).get("correctness", {}).get("passed")
        and all(v.get("passed") for v in comb_ev.get("kernels", {}).values())
    )
    if (not comb_ok) and (time.time() - t0 < 480):
        nm = "s38_win16"
        out_f = f"/tmp/eval_{nm}.json"
        log_progress(report, "[eval] s38_comb incomplete/failed -> running fallback evaluate.py on s38_win16")
        try:
            subprocess.run(
                ["python", "evaluate.py", str(CAND_ROOT / nm), "--out", out_f],
                cwd=str(HERE),
                check=True,
            )
            data = json.loads(Path(out_f).read_text(encoding="utf-8"))
            report["eval"][nm] = data
            e = data["e2e"]
            t = {x["scenario"]: f"{x['submission_ms']}ms ({x['speedup']}x)" for x in e["timing"]}
            log_progress(
                report,
                f"[eval] {nm:10s} geomean={e['speedup']:.4f}x  {t}  "
                f"dev={e['correctness']['mismatches']}({e['correctness']['kl_mean']:.5f})",
            )
            save_partial(report)
        except Exception as ex:
            report["errors"][f"eval_{nm}"] = repr(ex)
            log_progress(report, f"[ERROR] eval {nm}: {ex}")
            save_partial(report)

    print("\n=== [2/5] Part 1 Scoring Shapes (10 shapes) + Paired GDN Benchmarks (L40S) ===", flush=True)
    try:
        run_part1_suite(specs, man_variants, report)
    except Exception as ex:
        report["errors"]["part1_suite"] = repr(ex)
        log_progress(report, f"[ERROR] part1_suite: {ex}")
        save_partial(report)

    print("\n=== [3/5] 7-Group Accuracy Gate (L40S, Torch 2.14.0) ===", flush=True)
    try:
        run_gate_all(cands, specs, man_variants, report)
    except Exception as ex:
        report["errors"]["gate"] = repr(ex)
        log_progress(report, f"[ERROR] gate: {ex}")
        save_partial(report)

    print("\n=== [4/5] Paired Interleaved Timing (L40S, 5 scored + 2 dev shapes) ===", flush=True)
    try:
        run_paired_pairs(pairs, specs, man_variants, report)
    except Exception as ex:
        report["errors"]["paired"] = repr(ex)
        log_progress(report, f"[ERROR] paired: {ex}")
        save_partial(report)

    if time.time() - t0 < 1090:
        print("\n=== [5/5] Long-Context, Merge-Boundary & Batched >32 Decode Probes (L40S) ===", flush=True)
        try:
            run_long_and_batched_probes(cands, specs, man_variants, report)
        except Exception as ex:
            report["errors"]["long_parity"] = repr(ex)
            log_progress(report, f"[ERROR] long_parity: {ex}")
            save_partial(report)
    else:
        report["errors"]["long_parity"] = "skipped_time_budget"
        log_progress(report, "[long] skipped due to time budget")

    log_progress(report, f"[done] Stage 38 L40S sweep finished in {round(time.time() - t0, 1)} s")
    save_partial(report)


if __name__ == "__main__":
    main()
