"""Unified single-session NVIDIA L4 sweep runner (executed inside /root/handout on Modal)."""
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import torch

HERE = Path("/root/handout")
CAND_ROOT = Path("/root/candidates")
CANDS = [
    "stage29_w4_dn_fp12",
    "stage29_w5_k512_dn_fp12",
    "stage29_w5_k512_dn_fp12_bt16",
    "stage28_w4_dn_fp10",
]


def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)


def verify_l4():
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    print(f"[env] nvidia-smi: {info}", flush=True)
    name_part = info.split(",")[0].strip().upper()
    mem_mib = int(info.split(",")[2].strip().split()[0])
    allow_l40s = os.environ.get("ALLOW_L40S") == "1"
    if allow_l40s:
        if ("L40S" not in name_part and "L4" not in name_part) or mem_mib < 20000:
            raise RuntimeError(f"GPU check failed (expected L4 or L40S >=20GB): {info!r}")
    else:
        if "L4" not in name_part or "L40" in name_part or mem_mib < 20000:
            raise RuntimeError(f"Strict L4 24GB check failed: {info!r}")
    p = torch.cuda.get_device_properties(0)
    import triton
    return dict(
        nvidia_smi=info,
        gpu=p.name,
        sms=p.multi_processor_count,
        vram_mb=round(p.total_memory / 1048576, 1),
        l2_mb=round(p.L2_cache_size / 1048576, 1),
        cc=f"{p.major}.{p.minor}",
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
    )


def run_stress_all():
    sys.path.insert(0, str(HERE))
    from gdnbench import baseline_slots, load_dims, load_submission
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text())["token_ids"]
    b32_810 = make_test_set([tokens], [(32, 256, 96)], seed=810)["batches"][0]
    b32_1234 = make_test_set([tokens], [(32, 256, 96)], seed=1234)["batches"][0]
    b32_2025 = make_test_set([tokens], [(32, 256, 96)], seed=2025)["batches"][0]
    b1_cases = make_test_set([tokens], [(1, 64, 256), (1, 192, 256), (1, 384, 256), (1, 512, 256)], seed=4201)["batches"]

    tests = [("dev", p, c) for p, c in load_test_set()]
    for nm, bc in (("s32_810", b32_810), ("s32_1234", b32_1234), ("s32_2025", b32_2025)):
        tests.append((nm, torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda")))
    for bc in b1_cases:
        tests.append(("b1_stress", torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda")))

    refs = []
    for name, prompt, cont in tests:
        steps = cont.T if name != "dev" else cont.T[:-1]
        refs.append([ref_bb.prefill(prompt, prompt.size(1) + cont.size(1)).cpu()] + [ref_bb.decode(t).cpu() for t in steps])
        ref_bb.cache = None
    del ref_bb
    gc.collect()
    torch.cuda.empty_cache()

    out = {}
    for nm in CANDS:
        sub_dir = CAND_ROOT / nm
        prev = set(sys.modules)
        m = load_submission(str(sub_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
        stats = {}
        for (tname, prompt, cont), rlist in zip(tests, refs):
            m._release_workspace()
            for j, ref in enumerate(rlist):
                logits = m.decode(cont[:, j - 1]) if j else m.prefill(prompt, prompt.size(1) + cont.size(1))
                if tname != "dev" and j == 0:
                    continue
                ok, _, div, fin = _compare(ref.cuda(), logits, dims.vocab)
                assert fin, f"non-finite logits on {nm} {tname} j={j}"
                st = stats.setdefault(tname, [0, 0, 0.0])
                st[0] += len(prompt)
                st[1] += int((~ok).sum())
                st[2] += float(div.sum())
        m._release_workspace()
        del m
        for k in set(sys.modules) - prev:
            loc = getattr(sys.modules[k], "__file__", None)
            if loc and Path(loc).resolve().is_relative_to(sub_dir.resolve()):
                del sys.modules[k]
        gc.collect()
        torch.cuda.empty_cache()
        r = {k: {"positions": p, "misses": ms_, "top1": 1.0 - ms_ / p, "kl": ks / p} for k, (p, ms_, ks) in stats.items()}
        out[nm] = r
        dv, s1, s2, s3, sb = r["dev"], r["s32_810"], r["s32_1234"], r["s32_2025"], r["b1_stress"]
        ok_g = (dv["top1"] >= 0.9854 and dv["kl"] <= 0.00174 and s1["misses"] <= 44 and s1["kl"] <= 0.00174)
        print(f"[stress] {nm:28s} {'PASS' if ok_g else 'FAIL'}  dev={dv['kl']:.6f}({dv['misses']:2d})  "
              f"810={s1['kl']:.6f}({s1['misses']:2d})  1234={s2['kl']:.6f}({s2['misses']:2d})  "
              f"2025={s3['kl']:.6f}({s3['misses']:2d})  s1={sb['kl']:.6f}({sb['misses']:2d})", flush=True)
    del weights
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_paired_matrix():
    sys.path.insert(0, str(HERE))
    from gdnbench import load_dims, load_submission
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    pairs = [
        ("stage28_w4_dn_fp10", "stage29_w4_dn_fp12"),
        ("stage29_w4_dn_fp12", "stage29_w5_k512_dn_fp12"),
        ("stage29_w5_k512_dn_fp12", "stage29_w5_k512_dn_fp12_bt16"),
    ]
    shapes = [
        ("1x4096x0", 1, 4096, 0, 2, 5),
        ("8x512x0", 8, 512, 0, 2, 5),
        ("8x4096x0", 8, 4096, 0, 2, 4),
        ("1x512x32", 1, 512, 32, 2, 5),
        ("1x4096x32", 1, 4096, 32, 2, 5),
        ("32x256x32", 32, 256, 32, 2, 5),
        ("64x1024x32", 64, 1024, 32, 2, 4),
    ]
    out = {}
    for b_nm, c_nm in pairs:
        b_dir, c_dir = CAND_ROOT / b_nm, CAND_ROOT / c_nm
        prev_b = set(sys.modules)
        bm = load_submission(str(b_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
        for k in set(sys.modules) - prev_b:
            loc = getattr(sys.modules[k], "__file__", None)
            if loc and Path(loc).resolve().is_relative_to(b_dir.resolve()):
                del sys.modules[k]
        prev_c = set(sys.modules)
        cm = load_submission(str(c_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
        for k in set(sys.modules) - prev_c:
            loc = getattr(sys.modules[k], "__file__", None)
            if loc and Path(loc).resolve().is_relative_to(c_dir.resolve()):
                del sys.modules[k]
        key = f"{b_nm}_vs_{c_nm}"
        out[key] = {}
        print(f"\n[paired] {key}", flush=True)
        for lbl, B, T, steps, warmup, nreps in shapes:
            t_b, t_c = [], []
            for it in range(warmup + nreps):
                g = torch.Generator(device="cuda").manual_seed(500 + B + T + it)
                prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
                ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
                order = (("b", "c") if it % 2 == 0 else ("c", "b"))
                for who in order:
                    m = bm if who == "b" else cm
                    m._release_workspace()
                    e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    if steps == 0:
                        torch.cuda.synchronize()
                        e0.record(); o = m.prefill(prompt, T); e1.record(); e1.synchronize()
                    else:
                        m.prefill(prompt, T + steps)
                        m.decode(ids[0]); m.decode(ids[1])
                        m.prefill(prompt, T + steps)
                        torch.cuda.synchronize()
                        e0.record()
                        for tok in ids:
                            o = m.decode(tok)
                        e1.record(); e1.synchronize()
                    assert torch.isfinite(o).all()
                    if it >= warmup:
                        (t_b if who == "b" else t_c).append(e0.elapsed_time(e1))
                    m._release_workspace()
            mb, mc = median(t_b), median(t_c)
            out[key][lbl] = dict(base_med=mb, base_mad=mad(t_b), cand_med=mc, cand_mad=mad(t_c),
                                 speedup=mb / mc, wins=sum(c < b for b, c in zip(t_b, t_c)), reps=nreps)
            print(f"  {lbl:12s} {mb:8.3f}±{mad(t_b):.3f} -> {mc:8.3f}±{mad(t_c):.3f}  sp={mb/mc:.4f}x  wins={sum(c < b for b, c in zip(t_b, t_c))}/{nreps}", flush=True)
            torch.cuda.empty_cache()
        del bm, cm
        gc.collect()
        torch.cuda.empty_cache()
    del weights
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    report = {"env": verify_l4(), "eval": {}, "probe": {}, "stress": {}, "paired": {}, "splitt_fla": {}, "errors": {}}

    # 1) Full evaluate.py (private weights, no --share-weights) on all 4 candidates
    for nm in CANDS:
        out_f = f"/tmp/eval_{nm}.json"
        print(f"\n=== [evaluate.py] {nm} ===", flush=True)
        try:
            subprocess.run(
                ["python", "evaluate.py", str(CAND_ROOT / nm), "--out", out_f],
                cwd=str(HERE), check=True,
            )
            report["eval"][nm] = json.loads(Path(out_f).read_text())
        except Exception as e:
            report["errors"][f"eval_{nm}"] = repr(e)
            print(f"[ERROR] eval {nm}: {e}", flush=True)

    # 2) Stress accuracy matrix (dev + 3x B32 96-step + B1 stress) on L4
    print("\n=== [stress accuracy] ===", flush=True)
    try:
        report["stress"] = run_stress_all()
    except Exception as e:
        report["errors"]["stress"] = repr(e)
        print(f"[ERROR] stress: {e}", flush=True)

    # 3) Full l4_scoring_probe.py (Part 1 full 58/58 shapes + Part 2 final E2E + Part 3 + Part 4)
    for nm in ("stage29_w4_dn_fp12", "stage29_w5_k512_dn_fp12"):
        out_f = f"/tmp/probe_{nm}.json"
        print(f"\n=== [l4_scoring_probe.py] {nm} ===", flush=True)
        try:
            subprocess.run(
                ["python", "l4_scoring_probe.py", str(CAND_ROOT / nm), "--out", out_f],
                cwd=str(HERE), check=True,
            )
            report["probe"][nm] = json.loads(Path(out_f).read_text())
        except Exception as e:
            report["errors"][f"probe_{nm}"] = repr(e)
            print(f"[ERROR] probe {nm}: {e}", flush=True)

    # 4) Paired interleaved L4 timing matrix across all 4 candidates and final shapes
    print("\n=== [paired timing matrix] ===", flush=True)
    try:
        report["paired"] = run_paired_matrix()
    except Exception as e:
        report["errors"]["paired"] = repr(e)
        print(f"[ERROR] paired: {e}", flush=True)

    # 5) Split-T & FLA chunk_h benchmark on 58 SMs
    print("\n=== [Split-T / FLA 58-SM benchmark] ===", flush=True)
    try:
        subprocess.run(
            ["python", str(HERE / "experiments/l4_splitt_bench.py"), str(CAND_ROOT / "stage29_w4_dn_fp12"), "/tmp/l4_splitt.json"],
            cwd=str(HERE), check=True,
        )
        report["splitt_fla"] = json.loads(Path("/tmp/l4_splitt.json").read_text())
    except Exception as e:
        report["errors"]["splitt_fla"] = repr(e)
        print(f"[ERROR] splitt_fla: {e}", flush=True)

    report["wall_seconds"] = round(time.time() - t0, 1)
    Path("/tmp/l4_unified_sweep.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\n[done] Unified L4 sweep finished in {report['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
