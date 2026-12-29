"""Single-session Modal L40S Stage 39 ablation runner (executes inside /root/handout).

Strictly labels all results as NVIDIA L40S ONLY (no L4 projections).
Preserves partial JSON and progress log after every step.
Stage 38 full 10-shape Part 1 sweep & gdn_decode sweep are intentionally removed
(only winning gdn_prefill verification on scored shapes is retained).

Runs (exception-isolated per variant and per step so no Triton/CUDA failure aborts the rest):
1. GPU/toolchain verification (asserts NVIDIA L40S >= 40 GB, prints torch/cuda/nvcc/triton).
2. Full official evaluate.py (private weights, 58/58 kernel checks + 4 dev E2E scenarios)
   for s39_base and s39_comb (plus s39_state/s39_pre fallback if s39_comb fails and budget allows).
3. Independent 7-group accuracy gate (dev, b1_stress, b1_stress_2 [heldout32.json],
   s32_810/1234/2025/31415), tie-aware top-1 >= 0.984 and mean KL <= 0.005 on EACH group,
   for ALL FIVE variants [s39_base, s39_pre, s39_gate, s39_state, s39_comb].
   Records per-step merge-boundary KL/misses on s32_* around steps 15/31/47/63/79.
4. Interleaved paired timing vs s39_base (medians, MAD, wins, raw times) for all 4 pairs:
   - Priority: 5 competition shapes (1x4096x0, 8x512x0, 1x512x32, 1x4096x32, 32x256x32)
   - Affected dev/extra: 8x4096x0, 64x1024x32, 1x64x32 (B1 short),
     plus B32 >32 decode probe (32x256x40, 64x256x40) for gate, state, and comb.
5. Long-context, B>=64 40-step, odd-size & new-path correctness/micro probes:
   - Full backbone parity vs BF16 ref: 1x4096+32, 1x1024+8, 8x512+8, 8x4096+8, 32x64+40, 64x64+40
     for all 5 variants, with Win16 merge-boundary breakdown on 32x64+40 and 64x64+40.
   - Odd-B backbone parity: 65x64+40 for s39_gate, s39_state, s39_comb vs s39_base.
   - Direct s39_pre gdn_prefill_fused_gated_q8 odd-T/boundary parity vs s39_base + paired micro timing.
   - Direct s39_gate w8a8_g128_qkvz_ba_gemm odd-M/guard parity vs s39_base + paired micro timing.
6. Verify winning gdn_prefill on Part 1 scored shapes (64x512, 1x16384) for s39_base vs s39_comb
   (plus paired interleaved check and odd-T check).

Verifies module isolation (backbone, quant_gemm, gdn_prefill, gdn_fused_epilogue, sage_attn,
slots), manifest SHA-256 hashes, Stage 35/37/38/39 feature flags, and exact gdnbench/cuda.py
hash12 for every loaded ctypes.CDLL (.so).
"""
import ast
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
OUT_PATH = Path("/tmp/l40s_stage39.json")
PROGRESS_PATH = Path("/tmp/l40s_stage39_progress.log")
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
    # Stage 39 keeps old gdn_decode.cu across ALL 5 variants (WARPS=8 excluded).
    has_gdn_dec_base = (
        ("template<bool Independent>\n__global__ void gdn_decode_kernel(" in dec_text)
        and ("gdn_decode_kernel<true, 8>" not in dec_text)
    )
    if not has_gdn_dec_base:
        raise RuntimeError(f"{nm}: gdn_decode.cu must stay at base WARPS=4 version")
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
    if spec["s38_prefill"]:
        if not has_gdn_pref_s38:
            raise RuntimeError(f"{nm}: expected s38_prefill=True flags, got {has_gdn_pref_s38}")
    else:
        if not has_gdn_pref_base:
            raise RuntimeError(f"{nm}: expected s38_prefill=False flags, got {has_gdn_pref_base}")
    return dict(
        has_gdn_dec_base=has_gdn_dec_base,
        has_gdn_pref_s38=has_gdn_pref_s38,
    )


def _audit_pre_flags(nm: str, spec: dict, fe_text: str) -> dict:
    has_pre = (
        ("def _gdn_scan_splitv_gated_kernel(" in fe_text)
        and ("def _splitv_epilogue_h128_q8_kernel(" in fe_text)
        and ("if num_sms >= 48 and T >= 512 and (B * T <= 32768):" in fe_text)
        and ("EVEN_T_EP: tl.constexpr = False," in fe_text)
    )
    if has_pre != spec["pre"]:
        raise RuntimeError(f"{nm}: expected pre={spec['pre']}, got {has_pre}")
    return dict(has_s39_pre=has_pre)


def _audit_gate_flags(nm: str, spec: dict, bb_text: str, qg_text: str) -> dict:
    has_qg_gate = (
        ("def _w8a8_g128_qkvz_ba_kernel(" in qg_text)
        and ("def w8a8_g128_qkvz_ba_gemm(" in qg_text)
    )
    base_call = 'w8a8_g128_gemm(nq, nsc, L["w_qkvz_q"], L["w_qkvz_sc"], self.gdn_packed)'
    has_bb_gate = ("w8a8_g128_qkvz_ba_gemm(" in bb_text) and (base_call not in bb_text)
    has_bb_base = ("w8a8_g128_qkvz_ba_gemm" not in bb_text) and (base_call in bb_text)
    if spec["gate"]:
        if not (has_qg_gate and has_bb_gate):
            raise RuntimeError(f"{nm}: expected gate=True, got qg={has_qg_gate} bb={has_bb_gate}")
    else:
        if not ((not has_qg_gate) and has_bb_base):
            raise RuntimeError(f"{nm}: expected gate=False, got qg={has_qg_gate} bb_base={has_bb_base}")
    return dict(has_s39_gate=(has_qg_gate and has_bb_gate))


def _audit_state_flags(nm: str, sub_dir: Path, spec: dict, bb_text: str, bk_text: str) -> dict:
    has_bk_win16 = "constexpr int GDN_WIN_W = 16;" in bk_text
    has_bk_win32 = "constexpr int GDN_WIN_W = 32;" in bk_text
    f16_path = sub_dir / "fp16_mma_win16_s39.cu"
    if spec["state"]:
        if not f16_path.is_file():
            raise RuntimeError(f"{nm}: missing fp16_mma_win16_s39.cu")
        f16_text = f16_path.read_text(encoding="utf-8")
        has_f16 = (
            ("constexpr int GDN_WIN_W = 16;" in f16_text)
            and ("constexpr int PAD_K = 24;" in f16_text)
            and ("a0_1" not in f16_text)
            and ("gdn_win16_flush_all18_fp16_mma_launch" in f16_text)
        )
        has_bb_state = (
            ("(n_gdn, B, d.lin_heads, 16, d.lin_dk)" in bb_text)
            and ("(n_gdn, B, d.lin_heads, 16, d.lin_dv)" in bb_text)
            and ("(n_gdn, B, d.lin_heads, 16)" in bb_text)
            and ("gdn_win16_flush_all18_fp16_mma_launch(" in bb_text)
            and ("_bk_lib.gdn_mega_win32_b64_launch(" in bb_text)
            and ("self._s0_hi_all = None" in bb_text)
            and ("gdn_win32_flush_all18_fp12_launch(" not in bb_text)
        )
        if not (has_bk_win16 and has_f16 and has_bb_state):
            raise RuntimeError(
                f"{nm}: expected state=True flags, got bk_w16={has_bk_win16} f16={has_f16} bb={has_bb_state}"
            )
        return dict(win_w=16, state_mode="win16_fp16_mma", has_s39_state=True)
    else:
        if f16_path.exists():
            raise RuntimeError(f"{nm}: unexpected fp16_mma_win16_s39.cu in state=False variant")
        has_bb_win32 = (
            ("(n_gdn, B, d.lin_heads, 32, d.lin_dk)" in bb_text)
            and ("(n_gdn, B, d.lin_heads, 32, d.lin_dv)" in bb_text)
            and ("(n_gdn, B, d.lin_heads, 32)" in bb_text)
            and ("gdn_win32_flush_all18_fp12_launch(" in bb_text)
            and ("_sf_lib.gdn_mega_win32_b64_fp12_launch(" in bb_text)
        )
        if not (has_bk_win32 and has_bb_win32):
            raise RuntimeError(
                f"{nm}: expected state=False flags, got bk_w32={has_bk_win32} bb_w32={has_bb_win32}"
            )
        return dict(win_w=32, state_mode="win32_fp12", has_s39_state=False)


def load_slots_and_audit(nm: str, spec: dict, expected_files: dict | None):
    """Load submission slots without constructing a full Backbone."""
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
        s38_prefill_flag=spec["s38_prefill"],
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

    fe_fn = bb_globs["gdn_prefill_fused_gated_q8"]
    fe_file = Path(fe_fn.__code__.co_filename).resolve()
    if not fe_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: gdn_prefill_fused_gated_q8 loaded from unexpected path {fe_file}")
    fe_mod = sys.modules.get("gdn_fused_epilogue")
    if fe_mod is None or Path(fe_mod.__file__).resolve() != fe_file:
        raise RuntimeError(f"{nm}: sys.modules['gdn_fused_epilogue'] mismatch vs {fe_file}")

    qkvz_ba_fn = bb_globs.get("w8a8_g128_qkvz_ba_gemm")
    if spec["gate"]:
        if qkvz_ba_fn is None:
            raise RuntimeError(f"{nm}: missing w8a8_g128_qkvz_ba_gemm in backbone globals")
        qb_file = Path(qkvz_ba_fn.__code__.co_filename).resolve()
        if qb_file != qgemm_file:
            raise RuntimeError(f"{nm}: w8a8_g128_qkvz_ba_gemm loaded from {qb_file} != {qgemm_file}")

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
    fe_text = fe_file.read_text(encoding="utf-8")
    qg_text = qgemm_file.read_text(encoding="utf-8")
    sage_text = sage_file.read_text(encoding="utf-8")
    sf_text = (sub_dir / "s0_fp10_win32.cu").read_text(encoding="utf-8")

    # Verify inherited Stage 35+37 invariants remain intact in all Stage 39 builds.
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
    pre_flags = _audit_pre_flags(nm, spec, fe_text)
    gate_flags = _audit_gate_flags(nm, spec, bb_text, qg_text)
    state_flags = _audit_state_flags(nm, sub_dir, spec, bb_text, bk_text)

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
    if spec["state"]:
        libs["f16m"] = _audit_cdll(nm, sub_dir, bb_globs["_f16m_lib"], "fp16_mma_win16_s39.cu", "fp16_mma_win16_s39_k")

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
        gdn_fused_epilogue_file=str(fe_file),
        gdn_fused_epilogue_sha256=sha256_file(fe_file),
        sage_attn_file=str(sage_file),
        sage_attn_sha256=sha256_file(sage_file),
        gdn_prefill_file=str(gp_file),
        gdn_prefill_sha256=sha256_file(gp_file),
        sage_attn_fn_id=id(sage_fn),
        gdn_prefill_fn_id=id(gp_fn),
        gdn_fused_epilogue_fn_id=id(fe_fn),
        qkvz_ba_fn_id=(id(qkvz_ba_fn) if qkvz_ba_fn is not None else None),
        has_gemm128_rule=True,
        has_s37_comb=True,
        fp10_flush_cap=fp10_cap,
        fp12_flush_cap=fp12_cap,
        s38_prefill_flag=spec["s38_prefill"],
        pre_flag=spec["pre"],
        gate_flag=spec["gate"],
        state_flag=spec["state"],
        **gdn_flags,
        **pre_flags,
        **gate_flags,
        **state_flags,
        has_i8r=("w_qkvz_rq" in m.layers[0]),
        has_proj6=("proj6" in m.layers[12]),
        libs=libs,
        sibling_files=sibling_files,
        backbone_globals_id=id(bb_globs),
        qgemm_fn_id=id(qgemm_fn),
    )
    handles = [
        bb_globs, qgemm_fn, sage_fn, gp_fn, fe_fn, sol_globs,
        bb_globs["_bk_lib"], bb_globs["_w6b_lib"], bb_globs["_w4_lib"], bb_globs["_sf_lib"],
        bb_globs["_i8r_lib"], sol_globs["_gdn_decode_lib"], sol_globs["_elem_conv_lib"], gp_globs["_solve_lib"],
    ]
    if qkvz_ba_fn is not None:
        handles.append(qkvz_ba_fn)
    if spec["state"]:
        handles.append(bb_globs["_f16m_lib"])
    return m, audit, tuple(handles)


def _summarize_step_boundaries(step_stats: list[dict], centers: tuple[int, ...], radius: int = 2) -> dict:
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
        if time.time() - report["_t0"] > 780:
            report["errors"][f"gate_{nm}"] = "skipped_time_budget"
            log_progress(report, f"[gate] skipped {nm} due to time budget")
            break
        try:
            exp_files = man_variants.get(nm, {}).get("files")
            m, audit, _ = load_and_audit(nm, specs[nm], exp_files, weights, dims)
            report["module_audit"]["gate"][nm] = audit
            log_progress(
                report,
                f"[gate] loaded {nm} s38p={audit['s38_prefill_flag']} pre={audit['pre_flag']} "
                f"gate={audit['gate_flag']} state={audit['state_flag']} W={audit['win_w']}({audit['state_mode']}) "
                f"bk={audit['libs']['bk']['so_hash12']}",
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
                     "win16_fp16_mma flushes AFTER k=15,31,47,63,79 (visible at k=16,32,48,64,80); "
                     "win32_fp12 flushes AFTER k=31,63 (visible at k=32,64).",
                boundaries=_summarize_step_boundaries(per_step_s32, (15, 31, 47, 63, 79), radius=2),
                per_step=[
                    dict(decode_step_k=st["decode_step_k"], n=st["n"], misses=st["misses"],
                         top1=(1.0 - st["misses"] / st["n"]), kl=(st["kl_sum"] / st["n"]))
                    for st in per_step_s32 if st["n"] > 0
                ],
            )
            summary = " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in rep.items())
            log_progress(report, f"[gate] {nm:10s} {'PASS' if all_ok else 'FAIL'}  {summary}")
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
            g = torch.Generator(device="cuda").manual_seed(seed_base + B + T + steps + it)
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
    b_ids = {id(x) for x in b_h}
    c_ids = {id(x) for x in c_h}
    shared = b_ids & c_ids
    if shared:
        raise RuntimeError(f"{b_nm} vs {c_nm}: shared handle object ids {shared}")
    for key in ("backbone_file", "quant_gemm_file", "gdn_fused_epilogue_file", "sage_attn_file", "gdn_prefill_file"):
        assert b_audit[key] != c_audit[key], f"{b_nm} vs {c_nm}: shared {key}"
    for key in ("sage_attn_fn_id", "gdn_prefill_fn_id", "gdn_fused_epilogue_fn_id"):
        assert b_audit[key] != c_audit[key], f"{b_nm} vs {c_nm}: shared {key}"
    for lk in ("bk", "w6b", "w4", "sf", "i8r", "gdn_dec", "elem_conv", "solve_tril"):
        assert b_audit["libs"][lk]["so_path"] != c_audit["libs"][lk]["so_path"]
    assert b_audit["libs"]["gdn_dec"]["so_hash12"] == c_audit["libs"]["gdn_dec"]["so_hash12"], (
        f"{b_nm} vs {c_nm}: gdn_decode.cu must be identical across Stage 39 variants"
    )
    if b_spec["s38_prefill"] != c_spec["s38_prefill"]:
        assert b_audit["gdn_prefill_sha256"] != c_audit["gdn_prefill_sha256"]
    if b_spec["pre"] != c_spec["pre"]:
        assert b_audit["gdn_fused_epilogue_sha256"] != c_audit["gdn_fused_epilogue_sha256"]
    if b_spec["gate"] != c_spec["gate"]:
        assert b_audit["quant_gemm_sha256"] != c_audit["quant_gemm_sha256"]
        assert b_audit["backbone_sha256"] != c_audit["backbone_sha256"]
    if b_spec["state"] != c_spec["state"]:
        assert b_audit["libs"]["bk"]["so_hash12"] != c_audit["libs"]["bk"]["so_hash12"]
        assert b_audit["backbone_sha256"] != c_audit["backbone_sha256"]
        assert b_audit["win_w"] != c_audit["win_w"]
        assert ("f16m" in c_audit["libs"]) != ("f16m" in b_audit["libs"])


@torch.no_grad()
def run_paired_pairs(pairs: list[tuple[str, str]], specs: dict, man_variants: dict, report: dict) -> None:
    from gdnbench import load_dims
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    comp_shapes = [
        ("1x4096x0", 1, 4096, 0, 2, 5),
        ("8x512x0", 8, 512, 0, 2, 5),
        ("1x512x32", 1, 512, 32, 2, 5),
        ("1x4096x32", 1, 4096, 32, 2, 5),
        ("32x256x32", 32, 256, 32, 2, 5),
    ]
    extra_base = [
        ("8x4096x0", 8, 4096, 0, 2, 4),
        ("64x1024x32", 64, 1024, 32, 2, 5),
        ("1x64x32", 1, 64, 32, 2, 5),
    ]
    extra_gt32 = [
        ("32x256x40", 32, 256, 40, 2, 4),
        ("64x256x40", 64, 256, 40, 2, 4),
    ]
    for b_nm, c_nm in pairs:
        if time.time() - report["_t0"] > 940:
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
                f"[paired L40S] {key} c(pre={c_audit['pre_flag']},gate={c_audit['gate_flag']},"
                f"state={c_audit['state_flag']},W={c_audit['win_w']})",
            )
            res = _time_paired_shapes(bm, cm, comp_shapes, seed_base=13900)
            if time.time() - report["_t0"] < 970:
                res.update(_time_paired_shapes(bm, cm, extra_base, seed_base=13930))
            if (specs[c_nm]["gate"] or specs[c_nm]["state"]) and (time.time() - report["_t0"] < 980):
                gt32_res = _time_paired_shapes(bm, cm, extra_gt32, seed_base=13960)
                res.update(gt32_res)
                report["batched_gt32_timing"][key] = gt32_res
            report["paired"][key] = res
            del bm, cm, b_h, c_h
            unload_all_cand_modules()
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
def _run_prefill_fe_checks(weights: dict, dims, specs: dict, man_variants: dict, report: dict) -> None:
    """Direct odd-T/boundary parity + paired micro timing for s39_pre gdn_prefill_fused_gated_q8."""
    from gdnbench.timing import L2Flush, Spin

    bm, b_audit, b_h = load_and_audit("s39_base", specs["s39_base"], man_variants.get("s39_base", {}).get("files"), weights, dims)
    unload_all_cand_modules()
    cm, c_audit, c_h = load_and_audit("s39_pre", specs["s39_pre"], man_variants.get("s39_pre", {}).get("files"), weights, dims)
    unload_all_cand_modules()
    _verify_pair_isolation("s39_base", "s39_pre", specs["s39_base"], specs["s39_pre"], b_audit, c_audit, b_h, c_h)
    report["module_audit"]["micro"]["gdn_fe_pre"] = {"base": b_audit, "cand": c_audit}

    b_fn = b_h[4]
    c_fn = c_h[4]
    assert b_fn is not c_fn
    L0 = bm.layers[0]
    A_log = L0["A_log"]
    dt_bias = L0["dt_bias"]
    norm_w = L0["norm_w"]
    h64_sign_bf = bm.h64_sign_bf
    eps = float(dims.eps)
    H, D = 16, 128
    C = 3 * H * D
    z_off = C
    pk_stride = C + H * D
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count

    def _pred_splitv(B: int, T: int) -> dict:
        if not (num_sms >= 48 and T >= 512 and B * T <= 32768):
            return dict(path="fallback")
        if B <= 4 and T >= 2048 and B * T <= 4096:
            return dict(path="fla")
        if B * H * 4 < num_sms:
            bv, bt, ns = 16, 64, 2
        elif T >= 512 and (B * H * 4 >= num_sms * 2):
            bv, bt, ns = 32, 32, 2
        elif B * H * 2 < num_sms:
            bv, bt, ns = 32, 64, 1
        else:
            bv, bt, ns = 32, 32, 2
        return dict(path="splitv", bv=bv, bt=bt, ns=ns, even_t=(T % bt == 0), even_t_ep=(T % 64 == 0))

    def _make_fe_inputs(B: int, T: int, seed: int):
        g = torch.Generator(device="cuda").manual_seed(seed)
        N = B * T
        qkv = (torch.randn((B, T, C), device="cuda", dtype=torch.float32, generator=g) * 0.5).to(torch.bfloat16)
        a = (torch.randn((B, T, H), device="cuda", dtype=torch.float32, generator=g) * 0.25).to(torch.bfloat16)
        b = (torch.randn((B, T, H), device="cuda", dtype=torch.float32, generator=g) * 0.25).to(torch.bfloat16)
        packed = (torch.randn((N, pk_stride), device="cuda", dtype=torch.float32, generator=g) * 0.5).to(torch.bfloat16)
        return qkv, a, b, packed

    parity_shapes = [
        (1, 512), (1, 513), (2, 511), (4, 513),
        (8, 511), (8, 512), (8, 513),
        (4, 2048), (8, 4096),
        (32, 513), (64, 511), (64, 512),
    ]
    parity_out = {}
    for j, (B, T) in enumerate(parity_shapes):
        lbl = f"{B}x{T}"
        if time.time() - report["_t0"] > 1050:
            parity_out[lbl] = dict(skipped="time_budget")
            continue
        try:
            qkv, a, b, packed = _make_fe_inputs(B, T, 39100 + j)
            N = B * T
            oq_b = torch.empty((N, H * D), device="cuda", dtype=torch.int8)
            os_b = torch.empty((N, H), device="cuda", dtype=torch.float32)
            S_b = torch.empty((B, H, D, D), device="cuda", dtype=torch.float16)
            oq_c = torch.empty_like(oq_b)
            os_c = torch.empty_like(os_b)
            S_c = torch.empty_like(S_b)
            b_fn(qkv, a, b, A_log, dt_bias, packed, norm_w, h64_sign_bf, oq_b, os_b, S_b, z_off, eps)
            c_fn(qkv, a, b, A_log, dt_bias, packed, norm_w, h64_sign_bf, oq_c, os_c, S_c, z_off, eps)
            torch.cuda.synchronize()
            fin = bool(torch.isfinite(os_b).all() and torch.isfinite(os_c).all() and torch.isfinite(S_b).all() and torch.isfinite(S_c).all())
            ds = (S_b.float() - S_c.float()).abs()
            dsc = (os_b - os_c).abs()
            dq = (oq_b.int() - oq_c.int()).abs()
            yb = oq_b.view(N, H, D).float() * os_b.unsqueeze(-1)
            yc = oq_c.view(N, H, D).float() * os_c.unsqueeze(-1)
            dy = (yb - yc).abs()
            parity_out[lbl] = dict(
                cfg=_pred_splitv(B, T),
                finite=fin,
                S_rel_l2=float(ds.norm() / max(S_b.float().norm().item(), 1e-30)),
                S_max_abs=float(ds.max()),
                S_bitwise=bool(torch.equal(S_b, S_c)),
                oq_exact_frac=float((dq == 0).float().mean()),
                oq_within1_frac=float((dq <= 1).float().mean()),
                oq_max_diff=int(dq.max()),
                osc_rel_l2=float(dsc.norm() / max(os_b.norm().item(), 1e-30)),
                y_rel_l2=float(dy.norm() / max(yb.norm().item(), 1e-30)),
                y_max_abs=float(dy.max()),
            )
            log_progress(
                report,
                f"[micro pre] {lbl:8s} {parity_out[lbl]['cfg']['path']:6s} fin={fin} "
                f"S_rel={parity_out[lbl]['S_rel_l2']:.2e} y_rel={parity_out[lbl]['y_rel_l2']:.2e} "
                f"oq_eq={parity_out[lbl]['oq_exact_frac']:.4f} oq_maxd={parity_out[lbl]['oq_max_diff']}",
            )
            del qkv, a, b, packed, oq_b, os_b, S_b, oq_c, os_c, S_c, yb, yc, ds, dsc, dq, dy
        except Exception as ex:
            parity_out[lbl] = dict(passed=False, error=repr(ex))
            report["errors"][f"micro_pre_{lbl}"] = repr(ex)
            log_progress(report, f"[ERROR] micro pre {lbl}: {ex}")
        torch.cuda.empty_cache()
    report["micro_pre_parity"] = parity_out

    flush, spin = L2Flush(), Spin(1.0)
    timed_shapes = [(1, 512), (8, 512), (4, 2048), (8, 4096), (64, 512), (1, 4096)]
    timing_out = {}
    for j, (B, T) in enumerate(timed_shapes):
        lbl = f"{B}x{T}"
        if time.time() - report["_t0"] > 1070:
            timing_out[lbl] = dict(skipped="time_budget")
            continue
        try:
            qkv, a, b, packed = _make_fe_inputs(B, T, 39200 + j)
            N = B * T
            oq_b = torch.empty((N, H * D), device="cuda", dtype=torch.int8)
            os_b = torch.empty((N, H), device="cuda", dtype=torch.float32)
            S_b = torch.empty((B, H, D, D), device="cuda", dtype=torch.float16)
            oq_c = torch.empty_like(oq_b)
            os_c = torch.empty_like(os_b)
            S_c = torch.empty_like(S_b)
            t_b, t_c = [], []
            warmup, nreps = 4, 21
            for it in range(warmup + nreps):
                order = ("b", "c") if (it % 2 == 0) else ("c", "b")
                for who in order:
                    flush()
                    spin()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    if who == "b":
                        b_fn(qkv, a, b, A_log, dt_bias, packed, norm_w, h64_sign_bf, oq_b, os_b, S_b, z_off, eps)
                    else:
                        c_fn(qkv, a, b, A_log, dt_bias, packed, norm_w, h64_sign_bf, oq_c, os_c, S_c, z_off, eps)
                    e1.record()
                    e1.synchronize()
                    if it >= warmup:
                        (t_b if who == "b" else t_c).append(e0.elapsed_time(e1))
            mb, mc = median(t_b), median(t_c)
            wins = sum(c < b for b, c in zip(t_b, t_c))
            ties = sum(c == b for b, c in zip(t_b, t_c))
            losses = sum(c > b for b, c in zip(t_b, t_c))
            timing_out[lbl] = dict(
                cfg=_pred_splitv(B, T),
                base_med_ms=mb, base_mad_ms=mad(t_b),
                cand_med_ms=mc, cand_mad_ms=mad(t_c),
                speedup=mb / mc,
                pair_ratio_med=median(b / c for b, c in zip(t_b, t_c)),
                wins=wins, ties=ties, losses=losses, reps=nreps,
                base_times_ms=t_b, cand_times_ms=t_c,
            )
            log_progress(
                report,
                f"[micro pre time] {lbl:8s} {mb:.4f}+-{mad(t_b):.4f}->{mc:.4f}+-{mad(t_c):.4f}ms "
                f"sp={mb/mc:.4f}x wins={wins}/{ties}/{losses}",
            )
            del qkv, a, b, packed, oq_b, os_b, S_b, oq_c, os_c, S_c
        except Exception as ex:
            timing_out[lbl] = dict(passed=False, error=repr(ex))
            report["errors"][f"micro_pre_time_{lbl}"] = repr(ex)
            log_progress(report, f"[ERROR] micro pre time {lbl}: {ex}")
        torch.cuda.empty_cache()
    report["micro_pre_timing"] = timing_out
    del flush, spin, bm, cm, b_h, c_h
    unload_all_cand_modules()
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def _run_gate_qkvz_ba_checks(weights: dict, dims, specs: dict, man_variants: dict, report: dict) -> None:
    """Direct odd-M/guard parity + paired micro timing for s39_gate w8a8_g128_qkvz_ba_gemm."""
    from gdnbench.timing import L2Flush, Spin

    bm, b_audit, b_h = load_and_audit("s39_base", specs["s39_base"], man_variants.get("s39_base", {}).get("files"), weights, dims)
    unload_all_cand_modules()
    cm, c_audit, c_h = load_and_audit("s39_gate", specs["s39_gate"], man_variants.get("s39_gate", {}).get("files"), weights, dims)
    unload_all_cand_modules()
    _verify_pair_isolation("s39_base", "s39_gate", specs["s39_base"], specs["s39_gate"], b_audit, c_audit, b_h, c_h)
    report["module_audit"]["micro"]["gate_qkvz_ba"] = {"base": b_audit, "cand": c_audit}

    b_bb_globs = b_h[0]
    c_bb_globs = c_h[0]
    w8a8_base_fn = b_bb_globs["w8a8_g128_gemm"]
    fused_fn = c_bb_globs["w8a8_g128_qkvz_ba_gemm"]
    L0 = bm.layers[0]
    w_q = L0["w_qkvz_q"]
    w_sc = L0["w_qkvz_sc"]
    w_ba = L0["w_ba"]
    w_ba_t = L0["w_ba_t"]
    N_full, K_full = int(w_q.shape[0]), int(w_q.shape[1])

    parity_out = {}
    cases = [
        ("M32_guard", 32, N_full, K_full, False),
        ("M64", 64, N_full, K_full, False),
        ("M65_odd", 65, N_full, K_full, False),
        ("M95_odd", 95, N_full, K_full, False),
        ("M127_odd", 127, N_full, K_full, False),
        ("M128", 128, N_full, K_full, False),
        ("M192", 192, N_full, K_full, False),
        ("M256", 256, N_full, K_full, False),
        ("M64_N8000_guard", 64, 8000, K_full, False),
        ("M64_fp16_guard", 64, N_full, K_full, True),
    ]
    for j, (lbl, M, N, K, use_fp16_ba) in enumerate(cases):
        try:
            g = torch.Generator(device="cuda").manual_seed(39300 + j)
            a_q = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8, generator=g)
            a_sc = torch.rand((M, K // 128), device="cuda", dtype=torch.float32, generator=g) * 0.05 + 0.001
            bx = (torch.randn((M, K), device="cuda", dtype=torch.float32, generator=g) * 0.5).to(
                torch.float16 if use_fp16_ba else torch.bfloat16
            )
            bq = w_q if (N == N_full and K == K_full) else w_q[:N, :K].contiguous()
            bsc = w_sc if (N == N_full and K == K_full) else w_sc[:N, :K // 128].contiguous()
            out_b = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            out_c = torch.empty_like(out_b)
            ba_b = torch.empty((M, 32), device="cuda", dtype=(torch.float16 if use_fp16_ba else torch.bfloat16))
            ba_c = torch.empty_like(ba_b)
            wba_use = w_ba.to(torch.float16) if use_fp16_ba else w_ba
            wba_t_use = wba_use.t() if use_fp16_ba else w_ba_t

            w8a8_base_fn(a_q, a_sc, bq, bsc, out_b, add_res=False)
            torch.mm(bx, wba_t_use, out=ba_b)
            fused_fn(a_q, a_sc, bq, bsc, out_c, bx, wba_use, ba_c)
            torch.cuda.synchronize()

            fin = bool(torch.isfinite(out_c).all() and torch.isfinite(ba_c).all())
            dqkvz = (out_b.float() - out_c.float()).abs()
            dba = (ba_b.float() - ba_c.float()).abs()
            parity_out[lbl] = dict(
                M=M, N=N, K=K, finite=fin,
                qkvz_bitwise=bool(torch.equal(out_b, out_c)),
                qkvz_max_abs=float(dqkvz.max()),
                qkvz_rel_l2=float(dqkvz.norm() / max(out_b.float().norm().item(), 1e-30)),
                ba_bitwise=bool(torch.equal(ba_b, ba_c)),
                ba_max_abs=float(dba.max()),
                ba_rel_l2=float(dba.norm() / max(ba_b.float().norm().item(), 1e-30)),
            )
            log_progress(
                report,
                f"[micro gate] {lbl:16s} fin={fin} qkvz_bw={parity_out[lbl]['qkvz_bitwise']} "
                f"qkvz_rel={parity_out[lbl]['qkvz_rel_l2']:.2e} ba_rel={parity_out[lbl]['ba_rel_l2']:.2e}",
            )
        except Exception as ex:
            parity_out[lbl] = dict(passed=False, error=repr(ex))
            report["errors"][f"micro_gate_{lbl}"] = repr(ex)
            log_progress(report, f"[ERROR] micro gate {lbl}: {ex}")
    report["micro_gate_parity"] = parity_out

    flush, spin = L2Flush(), Spin(1.0)
    timing_out = {}
    for j, M in enumerate((64, 128, 256)):
        lbl = f"M{M}"
        if time.time() - report["_t0"] > 1080:
            timing_out[lbl] = dict(skipped="time_budget")
            continue
        try:
            g = torch.Generator(device="cuda").manual_seed(39400 + j)
            a_q = torch.randint(-127, 127, (M, K_full), device="cuda", dtype=torch.int8, generator=g)
            a_sc = torch.rand((M, K_full // 128), device="cuda", dtype=torch.float32, generator=g) * 0.05 + 0.001
            bx = (torch.randn((M, K_full), device="cuda", dtype=torch.float32, generator=g) * 0.5).to(torch.bfloat16)
            out_b = torch.empty((M, N_full), device="cuda", dtype=torch.bfloat16)
            out_c = torch.empty_like(out_b)
            ba_b = torch.empty((M, 32), device="cuda", dtype=torch.bfloat16)
            ba_c = torch.empty_like(ba_b)
            t_b, t_c = [], []
            warmup, nreps = 6, 41
            for it in range(warmup + nreps):
                order = ("b", "c") if (it % 2 == 0) else ("c", "b")
                for who in order:
                    flush()
                    spin()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    if who == "b":
                        w8a8_base_fn(a_q, a_sc, w_q, w_sc, out_b, add_res=False)
                        torch.mm(bx, w_ba_t, out=ba_b)
                    else:
                        fused_fn(a_q, a_sc, w_q, w_sc, out_c, bx, w_ba, ba_c)
                    e1.record()
                    e1.synchronize()
                    if it >= warmup:
                        (t_b if who == "b" else t_c).append(e0.elapsed_time(e1))
            mb, mc = median(t_b), median(t_c)
            wins = sum(c < b for b, c in zip(t_b, t_c))
            ties = sum(c == b for b, c in zip(t_b, t_c))
            losses = sum(c > b for b, c in zip(t_b, t_c))
            timing_out[lbl] = dict(
                base_med_ms=mb, base_mad_ms=mad(t_b),
                cand_med_ms=mc, cand_mad_ms=mad(t_c),
                speedup=mb / mc,
                pair_ratio_med=median(b / c for b, c in zip(t_b, t_c)),
                wins=wins, ties=ties, losses=losses, reps=nreps,
                base_times_ms=t_b, cand_times_ms=t_c,
            )
            log_progress(
                report,
                f"[micro gate time] {lbl:4s} {mb:.4f}+-{mad(t_b):.4f}->{mc:.4f}+-{mad(t_c):.4f}ms "
                f"sp={mb/mc:.4f}x wins={wins}/{ties}/{losses}",
            )
        except Exception as ex:
            timing_out[lbl] = dict(passed=False, error=repr(ex))
            report["errors"][f"micro_gate_time_{lbl}"] = repr(ex)
            log_progress(report, f"[ERROR] micro gate time {lbl}: {ex}")
    report["micro_gate_timing"] = timing_out
    del flush, spin, bm, cm, b_h, c_h
    unload_all_cand_modules()
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_long_and_odd_probes(cands: list[str], specs: dict, man_variants: dict, report: dict) -> None:
    from gdnbench import baseline_slots, load_dims
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text(encoding="utf-8"))["token_ids"]
    seq = (tokens * ((34000 // len(tokens)) + 1))[:33000]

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
        ("1x1024+8", torch.tensor([seq[:1024]], device="cuda"), torch.tensor([seq[1024:1032]], device="cuda")),
        ("8x512+8", torch.tensor([seq[i * 512:(i + 1) * 512] for i in range(8)], device="cuda"),
         torch.tensor([seq[(i + 1) * 512:(i + 1) * 512 + 8] for i in range(8)], device="cuda")),
        ("8x4096+8", torch.tensor([seq[i * 4096:(i + 1) * 4096] for i in range(8)], device="cuda"),
         torch.tensor([seq[(i + 1) * 4096:(i + 1) * 4096 + 8] for i in range(8)], device="cuda")),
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
        if time.time() - report["_t0"] > 1030:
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
                report["long_parity"][nm][lnm] = dict(
                    n=n, misses=e, top1=(1.0 - e / n), kl=(kls / n), finite=True,
                )
                if per_step:
                    merge_probes[nm][lnm] = dict(
                        note="0-indexed decode_step_k (j=k+1). win16_fp16_mma flushes AFTER k=15,31 (visible at k=16,32); win32_fp12 AFTER k=31 (visible at k=32).",
                        boundaries=_summarize_step_boundaries(per_step, (15, 31), radius=2),
                        per_step=[
                            dict(decode_step_k=st["decode_step_k"], n=st["n"], misses=st["misses"],
                                 top1=(1.0 - st["misses"] / st["n"]), kl=(st["kl_sum"] / st["n"]))
                            for st in per_step
                        ],
                    )
            log_progress(
                report,
                f"[long] {nm:10s} " + " ".join(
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

    # Odd-B>=64 40-step backbone parity (65x64+40): s39_gate, s39_state, s39_comb vs s39_base logits
    if mem_available_gb() >= 6.0 and time.time() - report["_t0"] < 1030:
        try:
            p65, c65 = make_batch(65, 64, 40)
            bm, b_audit, b_h = load_and_audit("s39_base", specs["s39_base"], man_variants.get("s39_base", {}).get("files"), weights, dims)
            bm._release_workspace()
            y = bm.prefill(p65, 104)
            base_buf = [y.cpu()]
            for j in range(40):
                base_buf.append(bm.decode(c65[:, j]).cpu())
            bm._release_workspace()
            del bm, b_h
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            odd65_out = {}
            for nm in ("s39_gate", "s39_state", "s39_comb"):
                if time.time() - report["_t0"] > 1050:
                    odd65_out[nm] = dict(skipped="time_budget")
                    continue
                try:
                    cm, c_audit, c_h = load_and_audit(nm, specs[nm], man_variants.get(nm, {}).get("files"), weights, dims)
                    cm._release_workspace()
                    y = cm.prefill(p65, 104)
                    n = e = 0
                    kls = 0.0
                    for j in range(len(base_buf)):
                        if j > 0:
                            y = cm.decode(c65[:, j - 1])
                        ok, _, kl, fin = _compare(base_buf[j].cuda(), y, dims.vocab)
                        assert fin, f"non-finite logits on 65x64+40 {nm} j={j}"
                        n += len(ok)
                        e += int((~ok).sum())
                        kls += float(kl.sum())
                    odd65_out[nm] = dict(vs="s39_base", n=n, misses=e, top1=(1.0 - e / n), kl=(kls / n), finite=True)
                    log_progress(report, f"[odd65 vs base] {nm:10s} {e}/{n} top1={1.0 - e / n:.6f} kl={kls / n:.6f}")
                    cm._release_workspace()
                    del cm, c_h
                    unload_all_cand_modules()
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception as ex:
                    odd65_out[nm] = dict(passed=False, error=repr(ex))
                    report["errors"][f"odd65_{nm}"] = repr(ex)
                    log_progress(report, f"[ERROR] odd65 {nm}: {ex}")
                    unload_all_cand_modules()
                    gc.collect()
                    torch.cuda.empty_cache()
            report["odd65_parity_vs_base"] = odd65_out
            del base_buf, p65, c65
            save_partial(report)
        except Exception as ex:
            report["errors"]["odd65_setup"] = repr(ex)
            log_progress(report, f"[ERROR] odd65 setup: {ex}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()

    # Direct new-path odd-size / boundary parity + paired micro timing
    if time.time() - report["_t0"] < 1050:
        try:
            _run_prefill_fe_checks(weights, dims, specs, man_variants, report)
            save_partial(report)
        except Exception as ex:
            report["errors"]["micro_pre"] = repr(ex)
            log_progress(report, f"[ERROR] micro_pre: {ex}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)

    if time.time() - report["_t0"] < 1070:
        try:
            _run_gate_qkvz_ba_checks(weights, dims, specs, man_variants, report)
            save_partial(report)
        except Exception as ex:
            report["errors"]["micro_gate"] = repr(ex)
            log_progress(report, f"[ERROR] micro_gate: {ex}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)

    del weights
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_gdn_prefill_verify(specs: dict, man_variants: dict, report: dict) -> None:
    """Verify winning Stage 38 gdn_prefill.py on the 2 scored Part 1 shapes (64x512, 1x16384)."""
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

    ref_fn = baseline_slots().gdn_prefill
    flush, spin = L2Flush(), Spin(1.0)
    scored_shapes = [(64, 512), (1, 16384)]

    verify_out = {}
    b_slots, b_audit, b_h = load_slots_and_audit("s39_base", specs["s39_base"], man_variants.get("s39_base", {}).get("files"))
    unload_all_cand_modules()
    c_slots, c_audit, c_h = load_slots_and_audit("s39_comb", specs["s39_comb"], man_variants.get("s39_comb", {}).get("files"))
    unload_all_cand_modules()
    assert b_h[1] is not c_h[1] and b_h[2] is not c_h[2]
    assert b_audit["gdn_prefill_sha256"] != c_audit["gdn_prefill_sha256"]
    assert b_audit["libs"]["gdn_dec"]["so_hash12"] == c_audit["libs"]["gdn_dec"]["so_hash12"]
    report["module_audit"]["gdn_prefill_verify"] = {"base": b_audit, "cand": c_audit}

    for nm, fn in (("s39_base", b_slots.gdn_prefill), ("s39_comb", c_slots.gdn_prefill)):
        rows = []
        for j, s in enumerate(scored_shapes):
            s_str = shape_str(s)
            args = make_inputs("gdn_prefill", s, params, seed=39500 + j)
            ok, metrics = check_case(fn, "gdn_prefill", args)
            row = dict(shape=s_str, passed=bool(ok), metrics=metrics)
            if ok:
                t, terr = time_shape("gdn_prefill", fn, ref_fn, s, params, flush, spin, quick=False)
                if terr:
                    row["passed"] = False
                    row["error"] = terr
                else:
                    b_ms = t["baseline"]["median_ms"]
                    s_ms = t["submission"]["median_ms"]
                    row.update(baseline_ms=b_ms, submission_ms=s_ms, speedup=b_ms / s_ms, reps=t["baseline"]["reps"])
                    log_progress(report, f"[gdn_prefill verify] {nm:8s} {s_str:>8s} PASS {s_ms:.4f}ms ({b_ms/s_ms:.2f}x)")
            rows.append(row)
            del args
            torch.cuda.empty_cache()
        verify_out[nm] = rows

    # Paired interleaved check on (64, 512) and (1, 16384)
    inplace = SPEC["gdn_prefill"]["inplace"]
    paired_out = {}
    for s in scored_shapes:
        s_str = shape_str(s)
        sets = [make_inputs("gdn_prefill", s, params, seed=39600 + k) for k in range(2)]
        refs = [reference_outputs("gdn_prefill", a) for a in sets]
        work_b = [clone_args(a) for a in sets]
        work_c = [clone_args(a) for a in sets]
        cb_a, cc_a = clone_args(sets[0]), clone_args(sets[0])
        outs_b = run_slot(b_slots.gdn_prefill, "gdn_prefill", cb_a)
        outs_c = run_slot(c_slots.gdn_prefill, "gdn_prefill", cc_a)
        torch.cuda.synchronize()
        bw_eq = all(torch.equal(ob, oc) for ob, oc in zip(outs_b, outs_c))
        ok_b, _ = compare("gdn_prefill", outs_b, refs[0])
        ok_c, _ = compare("gdn_prefill", outs_c, refs[0])
        del cb_a, cc_a, outs_b, outs_c
        t_b, t_c = [], []
        warmup, nreps = 4, 21
        for it in range(warmup + nreps):
            si = it % 2
            order = ("b", "c") if (it % 2 == 0) else ("c", "b")
            for who in order:
                wb = work_b[si] if who == "b" else work_c[si]
                for i in inplace:
                    wb[i].copy_(sets[si][i])
                fn = b_slots.gdn_prefill if who == "b" else c_slots.gdn_prefill
                flush()
                spin()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                fn(*wb)
                e1.record()
                e1.synchronize()
                if it >= warmup:
                    (t_b if who == "b" else t_c).append(e0.elapsed_time(e1))
        mb, mc = median(t_b), median(t_c)
        wins = sum(c < b for b, c in zip(t_b, t_c))
        ties = sum(c == b for b, c in zip(t_b, t_c))
        losses = sum(c > b for b, c in zip(t_b, t_c))
        paired_out[s_str] = dict(
            base_ok=bool(ok_b), cand_ok=bool(ok_c), bitwise_eq=bw_eq,
            base_med_ms=mb, base_mad_ms=mad(t_b),
            cand_med_ms=mc, cand_mad_ms=mad(t_c),
            speedup=mb / mc,
            pair_ratio_med=median(b / c for b, c in zip(t_b, t_c)),
            wins=wins, ties=ties, losses=losses, reps=nreps,
        )
        log_progress(
            report,
            f"[gdn_prefill paired] {s_str:>8s} bw={bw_eq} {mb:.4f}->{mc:.4f}ms sp={mb/mc:.4f}x wins={wins}/{ties}/{losses}",
        )
        del sets, refs, work_b, work_c
        torch.cuda.empty_cache()

    report["gdn_prefill_verify"] = dict(scoring=verify_out, paired=paired_out)
    del flush, spin, b_slots, c_slots, b_h, c_h
    unload_all_cand_modules()
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    t0 = time.time()
    sys.path.insert(0, str(HERE))
    cands = json.loads(os.environ["S39_CANDS"])
    pairs = [tuple(x) for x in json.loads(os.environ["S39_PAIRS"])]
    specs = json.loads(os.environ["S39_SPECS"])
    manifest = json.loads(os.environ["S39_MANIFEST"])
    man_variants = manifest.get("variants", {})

    report = {
        "_t0": t0,
        "env": verify_l40s(),
        "cands": cands,
        "specs": specs,
        "pairs": [list(p) for p in pairs],
        "build_manifest": manifest,
        "eval": {},
        "gate": {},
        "merge_boundary_s32": {},
        "paired": {},
        "batched_gt32_timing": {},
        "long_parity": {},
        "merge_boundary_long": {},
        "odd65_parity_vs_base": {},
        "micro_pre_parity": {},
        "micro_pre_timing": {},
        "micro_gate_parity": {},
        "micro_gate_timing": {},
        "gdn_prefill_verify": {},
        "module_audit": {"gate": {}, "paired": {}, "long_parity": {}, "micro": {}, "gdn_prefill_verify": {}},
        "errors": {},
        "progress": [],
    }
    log_progress(report, f"Stage 39 L40S start: cands={cands} pairs={[list(p) for p in pairs]}")
    save_partial(report)

    print("\n=== [1/5] Full official evaluate.py (s39_base + s39_comb, 58/58 kernels + dev E2E) ===", flush=True)
    for nm in ("s39_base", "s39_comb"):
        if time.time() - t0 > 420:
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

    comb_ev = report["eval"].get("s39_comb")
    comb_ok = bool(
        comb_ev
        and comb_ev.get("e2e", {}).get("correctness", {}).get("passed")
        and all(v.get("passed") for v in comb_ev.get("kernels", {}).values())
    )
    if not comb_ok:
        for nm in ("s39_state", "s39_pre"):
            if time.time() - t0 > 460:
                break
            out_f = f"/tmp/eval_{nm}.json"
            log_progress(report, f"[eval] s39_comb incomplete/failed -> fallback evaluate.py on {nm}")
            try:
                subprocess.run(
                    ["python", "evaluate.py", str(CAND_ROOT / nm), "--out", out_f],
                    cwd=str(HERE),
                    check=True,
                )
                data = json.loads(Path(out_f).read_text(encoding="utf-8"))
                report["eval"][nm] = data
                e = data["e2e"]
                log_progress(
                    report,
                    f"[eval] {nm:10s} geomean={e['speedup']:.4f}x  "
                    f"dev={e['correctness']['mismatches']}({e['correctness']['kl_mean']:.5f})",
                )
                save_partial(report)
            except Exception as ex:
                report["errors"][f"eval_{nm}"] = repr(ex)
                log_progress(report, f"[ERROR] eval {nm}: {ex}")
                save_partial(report)

    print("\n=== [2/5] 7-Group Accuracy Gate — ALL 5 VARIANTS (L40S, Torch 2.14.0) ===", flush=True)
    try:
        run_gate_all(cands, specs, man_variants, report)
    except Exception as ex:
        report["errors"]["gate"] = repr(ex)
        log_progress(report, f"[ERROR] gate: {ex}")
        save_partial(report)

    print("\n=== [3/5] Paired Interleaved E2E Timing (L40S, 5 scored + affected + B32>32 + B1 short) ===", flush=True)
    try:
        run_paired_pairs(pairs, specs, man_variants, report)
    except Exception as ex:
        report["errors"]["paired"] = repr(ex)
        log_progress(report, f"[ERROR] paired: {ex}")
        save_partial(report)

    if time.time() - t0 < 1030:
        print("\n=== [4/5] Long-Context, B>=64 40-Step, Odd-Size & New-Path Micro Probes (L40S) ===", flush=True)
        try:
            run_long_and_odd_probes(cands, specs, man_variants, report)
        except Exception as ex:
            report["errors"]["long_and_odd"] = repr(ex)
            log_progress(report, f"[ERROR] long_and_odd: {ex}")
            save_partial(report)
    else:
        report["errors"]["long_and_odd"] = "skipped_time_budget"
        log_progress(report, "[long_and_odd] skipped due to time budget")

    if time.time() - t0 < 1090:
        print("\n=== [5/5] Verify Winning gdn_prefill on Scored Part 1 Shapes (64x512, 1x16384) ===", flush=True)
        try:
            run_gdn_prefill_verify(specs, man_variants, report)
            save_partial(report)
        except Exception as ex:
            report["errors"]["gdn_prefill_verify"] = repr(ex)
            log_progress(report, f"[ERROR] gdn_prefill_verify: {ex}")
            save_partial(report)
    else:
        report["errors"]["gdn_prefill_verify"] = "skipped_time_budget"
        log_progress(report, "[gdn_prefill_verify] skipped due to time budget")

    log_progress(report, f"[done] Stage 39 L40S sweep finished in {round(time.time() - t0, 1)} s")
    save_partial(report)


if __name__ == "__main__":
    main()
