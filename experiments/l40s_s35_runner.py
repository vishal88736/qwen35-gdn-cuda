"""Single-session Modal L40S Stage 35 2x2 ablation runner (executes inside /root/handout).

Strictly labels all results as NVIDIA L40S (never L4). Preserves partial results after every step.
Skips unrelated microbenches; prioritizes s35_s34_base vs s35_comb.

Runs:
1. GPU/toolchain verification (asserts NVIDIA L40S >= 40 GB, prints torch/cuda/nvcc/triton).
2. Full private-weight evaluate.py (58/58 kernel checks + 4 dev E2E scenarios) for all 4 variants
   in priority order (base, comb, gemm128, fg256).
3. 7-group accuracy gate (dev, b1_stress, b1_stress_2 [heldout32.json], s32_810/1234/2025/31415),
   tie-aware top-1 >= 0.984 and mean KL <= 0.005 on EACH group.
4. Paired interleaved timing on 5 scored + 2 dev shapes (medians, MAD, wins, raw times),
   with base vs comb FIRST, then isolated variants completing the 2x2 factorial.
5. Extra long-context parity vs BF16 reference (1x4096+32, 8x512+8, and 1x1024+8).

Also verifies cryptographic/module uniqueness of every loaded candidate (distinct sys.modules,
sys.path cleanup, quant_gemm.py SHA-256 + w8a8_i8_row_gemm source check, s0_fp10_win32.cu
SHA-256 + exact gdnbench/cuda.py hash12 of the ctypes.CDLL .so loaded + fp12 flush cap check).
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
OUT_PATH = Path("/tmp/l40s_stage35.json")
CAND_MOD_NAMES = (
    "backbone",
    "quant_gemm",
    "gdn_prefill",
    "gdn_fused_epilogue",
    "sage_attn",
    "batched_lm32",
    "submission_solution",
)


def save_partial(report):
    report["wall_seconds"] = round(time.time() - report["_t0"], 1)
    clean = {k: v for k, v in report.items() if k != "_t0"}
    OUT_PATH.write_text(json.dumps(clean, indent=2, default=str), encoding="utf-8")


def mad(xs):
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


def verify_l40s():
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
        label="NVIDIA L40S (NOT L4)",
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
    )


def unload_all_cand_modules():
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


def load_and_audit(nm: str, spec: dict, weights: dict, dims):
    from gdnbench import load_submission

    unload_all_cand_modules()
    leftover = [k for k in CAND_MOD_NAMES if k in sys.modules]
    if leftover:
        raise RuntimeError(f"Stale candidate modules present before loading {nm}: {leftover}")

    sub_dir = (CAND_ROOT / nm).resolve()
    sub = load_submission(str(sub_dir))
    m = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)

    # Use __init__ (undecorated) instead of @torch.no_grad()-wrapped prefill
    bb_globs = m.__class__.__init__.__globals__
    bb_file = Path(bb_globs["__file__"]).resolve()
    if not bb_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: backbone loaded from unexpected path {bb_file}")

    qgemm_fn = bb_globs["w8a8_i8_row_gemm"]
    qgemm_file = Path(qgemm_fn.__code__.co_filename).resolve()
    if not qgemm_file.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: w8a8_i8_row_gemm loaded from unexpected path {qgemm_file}")
    qgemm_src = read_fn_source_ast(qgemm_file, "w8a8_i8_row_gemm")
    has_128_rule = "1024 <= M <= 8192" in qgemm_src
    if has_128_rule != bool(spec["gemm128"]):
        raise RuntimeError(f"{nm}: has_128_rule={has_128_rule} != spec gemm128={spec['gemm128']}")

    sf_lib = bb_globs["_sf_lib"]
    sf_so = Path(sf_lib._name).resolve()
    if not sf_so.is_relative_to(sub_dir):
        raise RuntimeError(f"{nm}: _sf_lib loaded from unexpected path {sf_so}")
    cu_path = sub_dir / "s0_fp10_win32.cu"
    cu_text = cu_path.read_text(encoding="utf-8")
    fp10_cap = parse_fpn_flush_cap(cu_text, "fp10")
    fp12_cap = parse_fpn_flush_cap(cu_text, "fp12")
    exp_cap = 256 if spec["fg256"] else 512
    if fp10_cap != 512:
        raise RuntimeError(f"{nm}: unexpected fp10_flush_cap={fp10_cap} (expected 512)")
    if fp12_cap != exp_cap:
        raise RuntimeError(f"{nm}: fp12_flush_cap={fp12_cap} != expected {exp_cap}")
    exp_h12 = expected_cuda_hash12(cu_path)
    if sf_so.name != f"s0_fp10_win32_k_{exp_h12}.so":
        raise RuntimeError(f"{nm}: loaded {sf_so.name}, expected s0_fp10_win32_k_{exp_h12}.so")

    # Verify sibling module paths too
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
        quant_gemm_file=str(qgemm_file),
        quant_gemm_sha256=sha256_file(qgemm_file),
        has_128_rule=has_128_rule,
        s0_cu_sha256=sha256_file(cu_path),
        fp10_flush_cap=fp10_cap,
        fp12_flush_cap=fp12_cap,
        sf_so_path=str(sf_so),
        sf_so_hash12=exp_h12,
        sf_so_sha256=sha256_file(sf_so),
        has_i8r=("w_qkvz_rq" in m.layers[0]),
        has_proj6=("proj6" in m.layers[12]),
        sibling_files=sibling_files,
        backbone_globals_id=id(bb_globs),
        qgemm_fn_id=id(qgemm_fn),
        sf_lib_id=id(sf_lib),
    )
    return m, audit, (bb_globs, qgemm_fn, sf_lib)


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
def run_gate_all(cands: list[str], specs: dict, report):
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
        if time.time() - report["_t0"] > 790:
            report["errors"][f"gate_{nm}"] = "skipped_time_budget"
            break
        try:
            m, audit, _ = load_and_audit(nm, specs[nm], weights, dims)
            report["module_audit"]["gate"][nm] = audit
            print(
                f"[gate] loaded {nm} has_i8r={audit['has_i8r']} has_proj6={audit['has_proj6']} "
                f"128rule={audit['has_128_rule']} fp12cap={audit['fp12_flush_cap']} so={audit['sf_so_hash12']}",
                flush=True,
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
            save_partial(report)
            summary = " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in rep.items())
            print(f"[gate] {nm:14s} {'PASS' if all_ok else 'FAIL'}  {summary}", flush=True)
        except Exception as e:
            report["errors"][f"gate_{nm}"] = repr(e)
            print(f"[ERROR] gate {nm}: {e}", flush=True)
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
    del refs, weights
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_paired_pairs(pairs: list[tuple[str, str]], specs: dict, report):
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
        if time.time() - report["_t0"] > 1040:
            report["errors"][f"paired_{b_nm}_vs_{c_nm}"] = "skipped_time_budget"
            break
        key = f"{b_nm}_vs_{c_nm}"
        report["paired"][key] = {}
        try:
            bm, b_audit, (b_globs, b_qg, b_sf) = load_and_audit(b_nm, specs[b_nm], weights, dims)
            unload_all_cand_modules()
            cm, c_audit, (c_globs, c_qg, c_sf) = load_and_audit(c_nm, specs[c_nm], weights, dims)
            unload_all_cand_modules()

            # Prove simultaneous loaded objects are distinct and match expected variant diffs
            assert b_globs is not c_globs
            assert b_qg is not c_qg
            assert b_sf is not c_sf
            assert b_audit["sf_so_path"] != c_audit["sf_so_path"]
            assert b_audit["quant_gemm_file"] != c_audit["quant_gemm_file"]
            if specs[b_nm]["fg256"] != specs[c_nm]["fg256"]:
                assert b_audit["sf_so_hash12"] != c_audit["sf_so_hash12"]
                assert b_audit["sf_so_sha256"] != c_audit["sf_so_sha256"]
            if specs[b_nm]["gemm128"] != specs[c_nm]["gemm128"]:
                assert b_audit["quant_gemm_sha256"] != c_audit["quant_gemm_sha256"]
                assert b_audit["has_128_rule"] != c_audit["has_128_rule"]

            report["module_audit"]["paired"][key] = {"base": b_audit, "cand": c_audit}
            print(
                f"\n[paired L40S] {key}  "
                f"b(128={b_audit['has_128_rule']},cap={b_audit['fp12_flush_cap']},so={b_audit['sf_so_hash12']})  "
                f"c(128={c_audit['has_128_rule']},cap={c_audit['fp12_flush_cap']},so={c_audit['sf_so_hash12']})",
                flush=True,
            )
            for lbl, B, T, steps, warmup, nreps in shapes:
                t_b, t_c = [], []
                for it in range(warmup + nreps):
                    g = torch.Generator(device="cuda").manual_seed(11500 + B + T + it)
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
                        assert torch.isfinite(o).all()
                        if it >= warmup:
                            (t_b if who == "b" else t_c).append(e0.elapsed_time(e1))
                        m._release_workspace()
                mb, mc = median(t_b), median(t_c)
                bmad, cmad = mad(t_b), mad(t_c)
                wins = sum(c < b for b, c in zip(t_b, t_c))
                ties = sum(c == b for b, c in zip(t_b, t_c))
                losses = sum(c > b for b, c in zip(t_b, t_c))
                pair_ratios = [b / c for b, c in zip(t_b, t_c)]
                report["paired"][key][lbl] = dict(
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
            del bm, cm, b_globs, b_qg, b_sf, c_globs, c_qg, c_sf
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
        except Exception as e:
            report["errors"][f"paired_{key}"] = repr(e)
            print(f"[ERROR] paired {key}: {e}", flush=True)
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
    del weights
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_long_parity(cands: list[str], specs: dict, report):
    from gdnbench import baseline_slots, load_dims
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text(encoding="utf-8"))["token_ids"]
    seq = (tokens * ((4200 // len(tokens)) + 1))[:4128]
    long_cases = [
        ("1x4096+32", torch.tensor([seq[:4096]], device="cuda"), torch.tensor([seq[4096:4128]], device="cuda")),
        ("8x512+8", torch.tensor([seq[i * 512:(i + 1) * 512] for i in range(8)], device="cuda"),
         torch.tensor([seq[(i + 1) * 512:(i + 1) * 512 + 8] for i in range(8)], device="cuda")),
        ("1x1024+8", torch.tensor([seq[:1024]], device="cuda"), torch.tensor([seq[1024:1032]], device="cuda")),
    ]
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
        if time.time() - report["_t0"] > 1140:
            report["errors"][f"long_{nm}"] = "skipped_time_budget"
            break
        try:
            m, audit, _ = load_and_audit(nm, specs[nm], weights, dims)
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
            print(
                f"[long] {nm:14s} " + " ".join(
                    f"{k}={v['misses']}/{v['n']}({v['kl']:.6f})"
                    for k, v in report["long_parity"][nm].items()
                ),
                flush=True,
            )
            m._release_workspace()
            del m
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
        except Exception as ex:
            report["errors"][f"long_{nm}"] = repr(ex)
            print(f"[ERROR] long {nm}: {ex}", flush=True)
            unload_all_cand_modules()
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
    del weights
    gc.collect()
    torch.cuda.empty_cache()


def main():
    t0 = time.time()
    sys.path.insert(0, str(HERE))
    cands = json.loads(os.environ["S35_CANDS"])
    pairs = [tuple(x) for x in json.loads(os.environ["S35_PAIRS"])]
    specs = json.loads(os.environ["S35_SPECS"])
    report = {
        "_t0": t0,
        "env": verify_l40s(),
        "cands": cands,
        "specs": specs,
        "pairs": [list(p) for p in pairs],
        "eval": {},
        "gate": {},
        "paired": {},
        "long_parity": {},
        "module_audit": {"gate": {}, "paired": {}, "long_parity": {}},
        "errors": {},
    }
    save_partial(report)

    print("\n=== [1/4] Full evaluate.py (private weights, 58/58 kernels + E2E) ===", flush=True)
    for nm in cands:
        if time.time() - t0 > 620:
            report["errors"][f"eval_{nm}"] = "skipped_time_budget"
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
            print(
                f"[eval] {nm:14s} geomean={e['speedup']:.4f}x  {t}  "
                f"dev={e['correctness']['mismatches']}({e['correctness']['kl_mean']:.5f})",
                flush=True,
            )
            save_partial(report)
        except Exception as ex:
            report["errors"][f"eval_{nm}"] = repr(ex)
            print(f"[ERROR] eval {nm}: {ex}", flush=True)
            save_partial(report)

    print("\n=== [2/4] 7-Group Correctness Gate (L40S, Torch 2.14.0) ===", flush=True)
    try:
        run_gate_all(cands, specs, report)
    except Exception as ex:
        report["errors"]["gate"] = repr(ex)
        print(f"[ERROR] gate: {ex}", flush=True)
        save_partial(report)

    print("\n=== [3/4] Paired Interleaved Timing (L40S, 5 scored + 2 dev shapes; base vs comb first) ===", flush=True)
    try:
        run_paired_pairs(pairs, specs, report)
    except Exception as ex:
        report["errors"]["paired"] = repr(ex)
        print(f"[ERROR] paired: {ex}", flush=True)
        save_partial(report)

    if time.time() - t0 < 1090:
        print("\n=== [4/4] Extra Long-Context Parity (L40S, skipping unrelated microbenches) ===", flush=True)
        try:
            run_long_parity(cands, specs, report)
        except Exception as ex:
            report["errors"]["long_parity"] = repr(ex)
            print(f"[ERROR] long_parity: {ex}", flush=True)
            save_partial(report)
    else:
        report["errors"]["long_parity"] = "skipped_time_budget"

    save_partial(report)
    print(f"\n[done] Stage 35 L40S sweep finished in {report['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
