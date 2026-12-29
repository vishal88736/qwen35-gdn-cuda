"""Single-session Modal L40S Stage 37 ablation runner (executes inside /root/handout).

Strictly labels all results as NVIDIA L40S (never L4 or RTX 4050).
Preserves partial JSON and progress log after every step.

Runs:
1. GPU/toolchain verification (asserts NVIDIA L40S >= 40 GB, prints torch/cuda/nvcc/triton).
2. Full private-weight evaluate.py (58/58 kernel checks + 4 dev E2E scenarios) for all
   4 Stage 37 variants (exact s35_gemm128 base, decode, prefill, comb).
3. Independent 7-group accuracy gate (dev, b1_stress, b1_stress_2 [heldout32.json],
   s32_810/1234/2025/31415), tie-aware top-1 >= 0.984 and mean KL <= 0.005 on EACH group.
4. Paired interleaved timing on 5 scored + 2 dev shapes (medians, MAD, wins, raw times)
   for base vs comb, base vs decode, and base vs prefill (32 decode steps after untimed prefill).
5. Long-context & batched >32 decode parity probes vs BF16 reference
   (1x4096+32, 8x512+8, 1x1024+8, 32x64+40, 64x64+40).
6. Short focused, exception-isolated, time-bounded Stage 37 extra probes:
   - Isolated CUDA decode split sweep (32/64/96/128) at B=1, max_len=4096 incl. merge
     baseline vs conditional on same data (with exact scratch allocation per split count).
   - Odd-T prefill parity test for folded GQA SageAttention2 vs baseline and BF16 SDPA.
   - Optional budget-gated 32x256x40 / 64x256x40 paired decode timing for base vs comb.

Verifies module isolation (including attention modules), source SHA-256 hashes, AST/regex
feature flags, and exact gdnbench/cuda.py hash12 for every loaded ctypes.CDLL (.so).
"""
import ast
import ctypes
import gc
import hashlib
import importlib.util
import json
import math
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
OUT_PATH = Path("/tmp/l40s_stage37.json")
PROGRESS_PATH = Path("/tmp/l40s_stage37_progress.log")
CAND_MOD_NAMES = (
    "backbone",
    "quant_gemm",
    "gdn_prefill",
    "gdn_fused_epilogue",
    "sage_attn",
    "batched_lm32",
    "submission_solution",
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
        label="NVIDIA L40S (NOT L4, NOT RTX 4050)",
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


def load_and_audit(nm: str, spec: dict, expected_files: dict | None, weights: dict, dims):
    from gdnbench import load_submission

    unload_all_cand_modules()
    leftover = [k for k in CAND_MOD_NAMES if k in sys.modules]
    if leftover:
        raise RuntimeError(f"Stale candidate modules present before loading {nm}: {leftover}")

    sub_dir = (CAND_ROOT / nm).resolve()
    if expected_files:
        for fn, exp_sha in expected_files.items():
            got_sha = sha256_file(sub_dir / fn)
            if got_sha != exp_sha:
                raise RuntimeError(f"{nm}: uploaded {fn} sha256 {got_sha} != manifest {exp_sha}")

    sub = load_submission(str(sub_dir))
    m = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)

    bb_globs = m.__class__.__init__.__globals__
    bb_file = Path(bb_globs["__file__"]).resolve()
    if not bb_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: backbone loaded from unexpected path {bb_file}")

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

    # Verify s35_gemm128 512 flush caps remain unchanged.
    fp10_cap = parse_fpn_flush_cap(sf_text, "fp10")
    fp12_cap = parse_fpn_flush_cap(sf_text, "fp12")
    if fp10_cap != 512 or fp12_cap != 512:
        raise RuntimeError(f"{nm}: unexpected flush caps fp10={fp10_cap}, fp12={fp12_cap} (expected 512/512)")

    # Verify exact Stage 37 feature flags.
    has_cond_rescale = (
        ("Conditional rescale (FlashAttention-4, arXiv:2603.05451)" in bk_text)
        and (bk_text.count("if (t != t_start && m_new == m)") == 2)
    )
    has_adapt_splits = (
        ("def _choose_num_splits(B: int, num_sms: int, max_len: int = 0) -> int:" in bb_text)
        and ("cap = min(96, max(32, max_len // 64))" in bb_text)
        and ("_choose_num_splits(B, self.num_sms, max_len)" in bb_text)
    )
    has_base_splits = (
        ("def _choose_num_splits(B: int, num_sms: int) -> int:" in bb_text)
        and ("_choose_num_splits(B, self.num_sms)" in bb_text)
    )
    if (has_cond_rescale != spec["decode"]) or (has_adapt_splits != spec["decode"]) or (has_base_splits == spec["decode"]):
        raise RuntimeError(
            f"{nm}: decode flag mismatch cond={has_cond_rescale} adapt={has_adapt_splits} "
            f"base_splits={has_base_splits} spec={spec['decode']}"
        )

    has_fold2 = (
        ("def _sage2_attn_prefill_gqa_fold2_kernel(" in sage_text)
        and ("use_fold2 = (" in sage_text)
    )
    if has_fold2 != spec["prefill"]:
        raise RuntimeError(f"{nm}: prefill flag mismatch fold2={has_fold2} spec={spec['prefill']}")

    # Audit every loaded ctypes.CDLL .so matches exact hash12 and lives in sub_dir.
    libs = {
        "bk": _audit_cdll(nm, sub_dir, bb_globs["_bk_lib"], "backbone_kernels.cu", "backbone_k"),
        "w6b": _audit_cdll(nm, sub_dir, bb_globs["_w6b_lib"], "w6_b1_lib.cu", "w6_b1_k"),
        "w4": _audit_cdll(nm, sub_dir, bb_globs["_w4_lib"], "w4_lm25.cu", "w4_lm25_k"),
        "sf": _audit_cdll(nm, sub_dir, bb_globs["_sf_lib"], "s0_fp10_win32.cu", "s0_fp10_win32_k"),
        "i8r": _audit_cdll(nm, sub_dir, bb_globs["_i8r_lib"], "i8_row_s34.cu", "i8_row_s34_k"),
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
        sage_attn_fn_id=id(sage_fn),
        has_gemm128_rule=True,
        fp10_flush_cap=fp10_cap,
        fp12_flush_cap=fp12_cap,
        decode_flag=spec["decode"],
        prefill_flag=spec["prefill"],
        has_decode_cond_rescale=has_cond_rescale,
        has_decode_adaptive_splits=has_adapt_splits,
        has_prefill_fold2=has_fold2,
        has_i8r=("w_qkvz_rq" in m.layers[0]),
        has_proj6=("proj6" in m.layers[12]),
        libs=libs,
        sibling_files=sibling_files,
        backbone_globals_id=id(bb_globs),
        qgemm_fn_id=id(qgemm_fn),
    )
    handles = (
        bb_globs, qgemm_fn, sage_fn,
        bb_globs["_bk_lib"], bb_globs["_w6b_lib"], bb_globs["_w4_lib"], bb_globs["_sf_lib"],
    )
    return m, audit, handles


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

    for nm in cands:
        if time.time() - report["_t0"] > 800:
            report["errors"][f"gate_{nm}"] = "skipped_time_budget"
            log_progress(report, f"[gate] skipped {nm} due to time budget")
            break
        try:
            exp_files = man_variants.get(nm, {}).get("files")
            m, audit, _ = load_and_audit(nm, specs[nm], exp_files, weights, dims)
            report["module_audit"]["gate"][nm] = audit
            log_progress(
                report,
                f"[gate] loaded {nm} dec={audit['decode_flag']} pre={audit['prefill_flag']} "
                f"bk={audit['libs']['bk']['so_hash12']} sage={audit['sage_attn_sha256'][:12]}",
            )
            stats = {}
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
            summary = " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in rep.items())
            log_progress(report, f"[gate] {nm:18s} {'PASS' if all_ok else 'FAIL'}  {summary}")
            save_partial(report)
        except Exception as e:
            report["errors"][f"gate_{nm}"] = repr(e)
            log_progress(report, f"[ERROR] gate {nm}: {e}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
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
    assert b_audit["sage_attn_fn_id"] != c_audit["sage_attn_fn_id"]
    for lk in ("bk", "w6b", "w4", "sf", "i8r"):
        assert b_audit["libs"][lk]["so_path"] != c_audit["libs"][lk]["so_path"]
    if b_spec["decode"] != c_spec["decode"]:
        assert b_audit["libs"]["bk"]["so_hash12"] != c_audit["libs"]["bk"]["so_hash12"]
        assert b_audit["libs"]["bk"]["so_sha256"] != c_audit["libs"]["bk"]["so_sha256"]
        assert b_audit["backbone_sha256"] != c_audit["backbone_sha256"]
    if b_spec["prefill"] != c_spec["prefill"]:
        assert b_audit["sage_attn_sha256"] != c_audit["sage_attn_sha256"]


@torch.no_grad()
def run_paired_pairs(pairs: list[tuple[str, str]], specs: dict, man_variants: dict, report: dict) -> None:
    from gdnbench import load_dims
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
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
        if time.time() - report["_t0"] > 980:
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
                f"[paired L40S] {key} b(dec={b_audit['decode_flag']},pre={b_audit['prefill_flag']}) "
                f"c(dec={c_audit['decode_flag']},pre={c_audit['prefill_flag']})",
            )
            report["paired"][key] = _time_paired_shapes(bm, cm, shapes, seed_base=13700)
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
    # Offset each batch row cleanly across seq so rows differ and cover >32 batch & >32 decode steps.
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
    # Include B=64 (>32 batch) AND >32 decode steps if host RAM comfortably holds ~1.3 GB ref buffer.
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

    for nm in cands:
        if time.time() - report["_t0"] > 1060:
            report["errors"][f"long_{nm}"] = "skipped_time_budget"
            log_progress(report, f"[long] skipped {nm} due to time budget")
            break
        try:
            m, audit, _ = load_and_audit(nm, specs[nm], man_variants.get(nm, {}).get("files"), weights, dims)
            report["module_audit"]["long_parity"][nm] = audit
            report["long_parity"][nm] = {}
            for lnm, p, c in long_cases:
                m._release_workspace()
                y = m.prefill(p, p.shape[1] + c.shape[1])
                n = e = 0
                kls = 0.0
                for j in range(len(refs[lnm])):
                    if j > 0:
                        y = m.decode(c[:, j - 1])
                    ok, _, kl, fin = _compare(refs[lnm][j].cuda(), y, dims.vocab)
                    assert fin, f"non-finite logits on long {nm} {lnm} j={j}"
                    n += len(ok)
                    e += int((~ok).sum())
                    kls += float(kl.sum())
                top1 = 1.0 - e / n
                kl_mean = kls / n
                report["long_parity"][nm][lnm] = dict(
                    n=n, misses=e, top1=top1, kl=kl_mean, finite=True,
                )
            log_progress(
                report,
                f"[long] {nm:18s} " + " ".join(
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
    del refs
    gc.collect()
    torch.cuda.empty_cache()

    # Optional budget-gated paired timing probe for batched >32 decode (B=64, >32 steps).
    if time.time() - report["_t0"] < 1050 and len(cands) >= 2:
        b_nm, c_nm = cands[0], cands[1]
        key = f"{b_nm}_vs_{c_nm}"
        try:
            bm, b_audit, b_h = load_and_audit(b_nm, specs[b_nm], man_variants.get(b_nm, {}).get("files"), weights, dims)
            unload_all_cand_modules()
            cm, c_audit, c_h = load_and_audit(c_nm, specs[c_nm], man_variants.get(c_nm, {}).get("files"), weights, dims)
            unload_all_cand_modules()
            _verify_pair_isolation(b_nm, c_nm, specs[b_nm], specs[c_nm], b_audit, c_audit, b_h, c_h)
            log_progress(report, f"[probe timing] {key} batched >32 decode (64x256x40, 32x256x40)")
            report["batched_gt32_timing"][key] = _time_paired_shapes(
                bm, cm,
                [("32x256x40", 32, 256, 40, 2, 4), ("64x256x40", 64, 256, 40, 2, 4)],
                seed_base=13970,
            )
            del bm, cm, b_h, c_h
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
        except Exception as ex:
            report["errors"]["batched_gt32_timing"] = repr(ex)
            log_progress(report, f"[ERROR] batched_gt32_timing: {ex}")
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)

    del weights
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_isolated_decode_sweep(report: dict) -> None:
    """Isolated CUDA splitkv+merge sweep at B=1, max_len=4096 (ns=32/64/96/128), base vs conditional."""
    from gdnbench.cuda import load_cuda, ptr, stream

    t_probe = time.time()
    base_dir = (CAND_ROOT / "s37_base").resolve()
    dec_dir = (CAND_ROOT / "s37_decode").resolve()
    lib_b = load_cuda([str(base_dir / "backbone_kernels.cu")], name="backbone_k")
    lib_c = load_cuda([str(dec_dir / "backbone_kernels.cu")], name="backbone_k")
    lib_b.attn_decode_gqa_gated_q8_launch.restype = ctypes.c_int
    lib_c.attn_decode_gqa_gated_q8_launch.restype = ctypes.c_int
    audit_b = _audit_cdll("s37_base", base_dir, lib_b, "backbone_kernels.cu", "backbone_k")
    audit_c = _audit_cdll("s37_decode", dec_dir, lib_c, "backbone_kernels.cu", "backbone_k")
    assert audit_b["so_path"] != audit_c["so_path"]
    assert audit_b["so_hash12"] != audit_c["so_hash12"]

    B, max_len = 1, 4096
    splits_list = (32, 64, 96, 128)
    g = torch.Generator(device="cuda").manual_seed(3701)
    q_in = torch.randn((B, 8, 256), device="cuda", dtype=torch.bfloat16, generator=g)
    qkv = torch.randn((B, 5120), device="cuda", dtype=torch.bfloat16, generator=g)
    ck = torch.randint(-127, 128, (B, 2, max_len, 256), device="cuda", dtype=torch.int8, generator=g)
    cv = torch.randint(-127, 128, (B, 2, max_len, 256), device="cuda", dtype=torch.int8, generator=g)
    cks = (torch.rand((B, 2, max_len, 4), device="cuda", dtype=torch.float32, generator=g) * 0.04 + 0.01).to(torch.bfloat16)
    cvs = (torch.rand((B, 2, max_len, 4), device="cuda", dtype=torch.float32, generator=g) * 0.04 + 0.01).to(torch.bfloat16)
    pos_buf = torch.tensor([max_len - 1], device="cuda", dtype=torch.int32)
    l2_flush = torch.empty((32 * 1024 * 1024,), device="cuda", dtype=torch.float32)  # 128 MB

    # Also prepare a front-peak key tensor to exercise non-first m_new == m skips heavily.
    ck_fp = ck.clone()
    ck_fp[:, :, 0, :] = 127
    q_fp = torch.ones((B, 8, 256), device="cuda", dtype=torch.bfloat16) * 0.5

    def call_launch(lib, q_t, ck_t, po, plse, out, ns: int) -> None:
        s = stream()
        rc = lib.attn_decode_gqa_gated_q8_launch(
            ptr(q_t), ptr(ck_t), ptr(cks), ptr(cv), ptr(cvs),
            ptr(qkv), ptr(pos_buf), ptr(po), ptr(plse), ptr(out),
            ctypes.c_int(B), ctypes.c_int(max_len), ctypes.c_int(ns), s,
        )
        if rc != 0:
            raise RuntimeError(f"attn_decode_gqa_gated_q8_launch failed rc={rc} ns={ns}")

    res = {
        "shape": {"B": B, "max_len": max_len, "seq_len": max_len, "splits": list(splits_list)},
        "libs": {"base": audit_b, "cond": audit_c},
        "notes": "Includes splitkv stage1 + attn_decode_merge_gated_kernel; exact per-ns scratch allocated. L2 flush buffer = 128 MB.",
        "by_splits": {},
        "front_peak_parity": {},
    }
    ref_out32 = None
    for ns in splits_list:
        if time.time() - t_probe > 45:
            res["truncated"] = f"stopped_before_ns_{ns}_time_budget"
            break
        # Correct, dedicated scratch allocation per split count and kernel.
        po_b = torch.empty((B, 8, ns, 256), device="cuda", dtype=torch.float32)
        plse_b = torch.empty((B, 8, ns), device="cuda", dtype=torch.float32)
        po_c = torch.empty((B, 8, ns, 256), device="cuda", dtype=torch.float32)
        plse_c = torch.empty((B, 8, ns), device="cuda", dtype=torch.float32)
        out_b = torch.empty((B, 2048), device="cuda", dtype=torch.bfloat16)
        out_c = torch.empty((B, 2048), device="cuda", dtype=torch.bfloat16)

        # Parity check on random data.
        call_launch(lib_b, q_in, ck, po_b, plse_b, out_b, ns)
        call_launch(lib_c, q_in, ck, po_c, plse_c, out_c, ns)
        torch.cuda.synchronize()
        assert torch.isfinite(out_b).all() and torch.isfinite(out_c).all(), f"non-finite output ns={ns}"
        assert torch.isfinite(po_b).all() and torch.isfinite(po_c).all(), f"non-finite partial_o ns={ns}"
        assert torch.isfinite(plse_b).all() and torch.isfinite(plse_c).all(), f"non-finite partial_lse ns={ns}"
        if ref_out32 is None:
            ref_out32 = out_b.float().clone()
        diff_bc = (out_b.float() - out_c.float()).abs()
        diff_po = (po_b - po_c).abs()
        diff_lse = (plse_b - plse_c).abs()
        diff_b_ref32 = (out_b.float() - ref_out32).abs()
        diff_c_ref32 = (out_c.float() - ref_out32).abs()

        # Front-peak parity check.
        call_launch(lib_b, q_fp, ck_fp, po_b, plse_b, out_b, ns)
        call_launch(lib_c, q_fp, ck_fp, po_c, plse_c, out_c, ns)
        torch.cuda.synchronize()
        fp_diff = (out_b.float() - out_c.float()).abs()
        res["front_peak_parity"][str(ns)] = dict(
            finite=bool(torch.isfinite(out_b).all() and torch.isfinite(out_c).all()),
            max_abs=float(fp_diff.max()),
            mean_abs=float(fp_diff.mean()),
            bitwise_eq=bool(torch.equal(out_b, out_c)),
        )

        # Warm-L2 timing (inner=10 calls per CUDA event window).
        warmup, nreps, inner = 15, 40, 10
        warm_b, warm_c = [], []
        for it in range(warmup + nreps):
            order = ("b", "c") if it % 2 == 0 else ("c", "b")
            for who in order:
                lib = lib_b if who == "b" else lib_c
                po = po_b if who == "b" else po_c
                plse = plse_b if who == "b" else plse_c
                out = out_b if who == "b" else out_c
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(inner):
                    call_launch(lib, q_in, ck, po, plse, out, ns)
                e1.record()
                e1.synchronize()
                if it >= warmup:
                    (warm_b if who == "b" else warm_c).append(e0.elapsed_time(e1) * 1000.0 / inner)

        # Cold-L2 timing (128 MB flush outside event window, 1 call per event window).
        cwarmup, creps = 10, 40
        cold_b, cold_c = [], []
        for it in range(cwarmup + creps):
            order = ("b", "c") if it % 2 == 0 else ("c", "b")
            for who in order:
                lib = lib_b if who == "b" else lib_c
                po = po_b if who == "b" else po_c
                plse = plse_b if who == "b" else plse_c
                out = out_b if who == "b" else out_c
                l2_flush.zero_()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                call_launch(lib, q_in, ck, po, plse, out, ns)
                e1.record()
                e1.synchronize()
                if it >= cwarmup:
                    (cold_b if who == "b" else cold_c).append(e0.elapsed_time(e1) * 1000.0)

        def summarize(tb, tc):
            mb, mc = median(tb), median(tc)
            return dict(
                base_med_us=mb, base_mad_us=mad(tb),
                cond_med_us=mc, cond_mad_us=mad(tc),
                speedup=mb / mc,
                wins=sum(c < b for b, c in zip(tb, tc)),
                ties=sum(c == b for b, c in zip(tb, tc)),
                losses=sum(c > b for b, c in zip(tb, tc)),
                reps=len(tb),
                base_us=tb, cond_us=tc,
            )

        res["by_splits"][str(ns)] = dict(
            scratch_bytes_partial_o=po_b.numel() * po_b.element_size(),
            scratch_bytes_partial_lse=plse_b.numel() * plse_b.element_size(),
            parity=dict(
                out_max_abs=float(diff_bc.max()),
                out_mean_abs=float(diff_bc.mean()),
                out_bitwise_eq=bool(torch.equal(out_b, out_c)),
                partial_o_max_abs=float(diff_po.max()),
                partial_lse_max_abs=float(diff_lse.max()),
                base_vs_ns32_max_abs=float(diff_b_ref32.max()),
                cond_vs_ns32_max_abs=float(diff_c_ref32.max()),
            ),
            warm_l2=summarize(warm_b, warm_c),
            cold_l2=summarize(cold_b, cold_c),
        )
        w = res["by_splits"][str(ns)]["warm_l2"]
        c = res["by_splits"][str(ns)]["cold_l2"]
        log_progress(
            report,
            f"[iso decode] ns={ns:3d} warm={w['base_med_us']:.2f}+-{w['base_mad_us']:.2f}->"
            f"{w['cond_med_us']:.2f}+-{w['cond_mad_us']:.2f}us ({w['speedup']:.4f}x,{w['wins']}/{w['reps']}) "
            f"cold={c['base_med_us']:.2f}+-{c['base_mad_us']:.2f}->"
            f"{c['cond_med_us']:.2f}+-{c['cond_mad_us']:.2f}us ({c['speedup']:.4f}x,{c['wins']}/{c['reps']}) "
            f"max_abs={float(diff_bc.max()):.3e}",
        )

    del l2_flush, q_in, qkv, ck, cv, cks, cvs, ck_fp, q_fp, pos_buf
    report["isolated_decode_sweep"] = res
    gc.collect()
    torch.cuda.empty_cache()


def _load_isolated_sage(mod_name: str, py_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def run_odd_prefill_parity(report: dict) -> None:
    """Compare folded GQA SageAttention2 (s37_prefill) vs baseline (s37_base) and BF16 SDPA on odd/even T."""
    t_probe = time.time()
    base_path = (CAND_ROOT / "s37_base" / "sage_attn.py").resolve()
    pre_path = (CAND_ROOT / "s37_prefill" / "sage_attn.py").resolve()
    base_mod = _load_isolated_sage("_s37_iso_sage_base", base_path)
    pre_mod = _load_isolated_sage("_s37_iso_sage_prefill", pre_path)
    fn_b = base_mod.sage_attn_prefill_gqa
    fn_p = pre_mod.sage_attn_prefill_gqa
    assert sha256_file(base_path) != sha256_file(pre_path)

    cases = [
        (1, 1, False), (1, 17, False), (1, 63, False), (1, 64, False),
        (1, 65, False), (1, 127, False), (1, 129, False), (1, 193, False),
        (1, 513, False), (2, 129, False),
        (1, 63, True), (1, 65, True), (1, 129, True), (1, 513, True), (2, 129, True),
    ]
    rows = []
    scale_log2e = 0.0625 * math.log2(math.e)
    for idx, (B, T, use_bb_path) in enumerate(cases):
        if time.time() - t_probe > 45:
            rows.append({"skipped_remaining_from": f"{B}x{T}_bb{int(use_bb_path)}"})
            break
        g = torch.Generator(device="cuda").manual_seed(3750 + idx)
        q = torch.randn((B, 8, T, 256), device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn((B, 2, T, 256), device="cuda", dtype=torch.bfloat16, generator=g)
        v = torch.randn((B, 2, T, 256), device="cuda", dtype=torch.bfloat16, generator=g)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True, scale=0.0625
        ).float()
        if use_bb_path:
            qf = q.float()
            amax = qf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            q_i8 = (qf * (127.0 / amax)).round().clamp(-127, 127).to(torch.int8).contiguous()
            q_sc = ((amax.squeeze(-1) / 127.0) * scale_log2e).contiguous()
            k_mean = k.mean(dim=2, dtype=torch.float32).contiguous()
            v_amax = v.abs().amax(dim=2).float().clamp(min=1e-12).contiguous()
            out_b = fn_b(None, k, v, q_i8=q_i8, q_sc=q_sc, q_i8_ready=True, k_mean=k_mean, v_amax=v_amax)
            out_p = fn_p(None, k, v, q_i8=q_i8, q_sc=q_sc, q_i8_ready=True, k_mean=k_mean, v_amax=v_amax)
        else:
            out_b = fn_b(q, k, v)
            out_p = fn_p(q, k, v)
        torch.cuda.synchronize()
        fin_b = bool(torch.isfinite(out_b).all())
        fin_p = bool(torch.isfinite(out_p).all())
        fb, fp = out_b.float(), out_p.float()
        diff_bp = (fb - fp).abs()
        diff_b_ref = (fb - ref).abs()
        diff_p_ref = (fp - ref).abs()
        rel_b = float((fb - ref).norm() / ref.norm().clamp(min=1e-12))
        rel_p = float((fp - ref).norm() / ref.norm().clamp(min=1e-12))
        rows.append(dict(
            B=B, T=T, backbone_v_amax_path=use_bb_path,
            finite_base=fin_b, finite_fold2=fin_p,
            base_vs_fold2_max_abs=float(diff_bp.max()),
            base_vs_fold2_mean_abs=float(diff_bp.mean()),
            base_vs_fold2_bitwise_eq=bool(torch.equal(out_b, out_p)),
            base_vs_sdpa_max_abs=float(diff_b_ref.max()),
            base_vs_sdpa_mean_abs=float(diff_b_ref.mean()),
            base_vs_sdpa_rel_l2=rel_b,
            fold2_vs_sdpa_max_abs=float(diff_p_ref.max()),
            fold2_vs_sdpa_mean_abs=float(diff_p_ref.mean()),
            fold2_vs_sdpa_rel_l2=rel_p,
        ))
    all_fin = all(r.get("finite_base", True) and r.get("finite_fold2", True) for r in rows)
    max_bp = max((r["base_vs_fold2_max_abs"] for r in rows if "base_vs_fold2_max_abs" in r), default=0.0)
    max_p_ref = max((r["fold2_vs_sdpa_max_abs"] for r in rows if "fold2_vs_sdpa_max_abs" in r), default=0.0)
    report["odd_prefill_parity"] = dict(
        base_file=str(base_path), base_sha256=sha256_file(base_path),
        prefill_file=str(pre_path), prefill_sha256=sha256_file(pre_path),
        all_finite=all_fin, max_base_vs_fold2=max_bp, max_fold2_vs_sdpa=max_p_ref,
        cases=rows,
    )
    log_progress(
        report,
        f"[odd prefill] n={len(rows)} all_finite={all_fin} "
        f"max(base vs fold2)={max_bp:.4e} max(fold2 vs sdpa)={max_p_ref:.4e}",
    )
    sys.modules.pop("_s37_iso_sage_base", None)
    sys.modules.pop("_s37_iso_sage_prefill", None)
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    t0 = time.time()
    sys.path.insert(0, str(HERE))
    cands = json.loads(os.environ["S37_CANDS"])
    pairs = [tuple(x) for x in json.loads(os.environ["S37_PAIRS"])]
    specs = json.loads(os.environ["S37_SPECS"])
    manifest = json.loads(os.environ["S37_MANIFEST"])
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
        "paired": {},
        "long_parity": {},
        "isolated_decode_sweep": {},
        "odd_prefill_parity": {},
        "batched_gt32_timing": {},
        "module_audit": {"gate": {}, "paired": {}, "long_parity": {}},
        "errors": {},
        "progress": [],
    }
    log_progress(report, f"Stage 37 L40S start: cands={cands} pairs={[list(p) for p in pairs]}")
    save_partial(report)

    print("\n=== [1/5] Full evaluate.py (private weights, 58/58 kernels + E2E) ===", flush=True)
    for nm in cands:
        if time.time() - t0 > 650:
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
            log_progress(
                report,
                f"[eval] {nm:18s} geomean={e['speedup']:.4f}x  {t}  "
                f"dev={e['correctness']['mismatches']}({e['correctness']['kl_mean']:.5f})",
            )
            save_partial(report)
        except Exception as ex:
            report["errors"][f"eval_{nm}"] = repr(ex)
            log_progress(report, f"[ERROR] eval {nm}: {ex}")
            save_partial(report)

    print("\n=== [2/5] 7-Group Correctness Gate (L40S, Torch 2.14.0) ===", flush=True)
    try:
        run_gate_all(cands, specs, man_variants, report)
    except Exception as ex:
        report["errors"]["gate"] = repr(ex)
        log_progress(report, f"[ERROR] gate: {ex}")
        save_partial(report)

    print("\n=== [3/5] Paired Interleaved Timing (L40S, 5 scored + 2 dev shapes) ===", flush=True)
    try:
        run_paired_pairs(pairs, specs, man_variants, report)
    except Exception as ex:
        report["errors"]["paired"] = repr(ex)
        log_progress(report, f"[ERROR] paired: {ex}")
        save_partial(report)

    if time.time() - t0 < 1040:
        print("\n=== [4/5] Long-Context & Batched >32 Decode Probes (L40S) ===", flush=True)
        try:
            run_long_and_batched_probes(cands, specs, man_variants, report)
        except Exception as ex:
            report["errors"]["long_parity"] = repr(ex)
            log_progress(report, f"[ERROR] long_parity: {ex}")
            save_partial(report)
    else:
        report["errors"]["long_parity"] = "skipped_time_budget"
        log_progress(report, "[long] skipped due to time budget")

    print("\n=== [5/5] Stage 37 Extra Focused Probes (L40S) ===", flush=True)
    if time.time() - t0 < 1130:
        try:
            run_isolated_decode_sweep(report)
            save_partial(report)
        except Exception as ex:
            report["errors"]["isolated_decode_sweep"] = repr(ex)
            log_progress(report, f"[ERROR] isolated_decode_sweep: {ex}")
            save_partial(report)
    else:
        report["errors"]["isolated_decode_sweep"] = "skipped_time_budget"
        log_progress(report, "[iso decode] skipped due to time budget")

    if time.time() - t0 < 1140:
        try:
            run_odd_prefill_parity(report)
            save_partial(report)
        except Exception as ex:
            report["errors"]["odd_prefill_parity"] = repr(ex)
            log_progress(report, f"[ERROR] odd_prefill_parity: {ex}")
            save_partial(report)
    else:
        report["errors"]["odd_prefill_parity"] = "skipped_time_budget"
        log_progress(report, "[odd prefill] skipped due to time budget")

    log_progress(report, f"[done] Stage 37 L40S sweep finished in {round(time.time() - t0, 1)} s")
    save_partial(report)


if __name__ == "__main__":
    main()
