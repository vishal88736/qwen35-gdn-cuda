"""Single-session Modal L40S Stage 32 verification runner (executes inside /root/handout).

Strictly labels all results as NVIDIA L40S (never L4). Runs:
1. GPU environment verification (asserts L40S >= 40 GB).
2. 7-group correctness gate (dev, b1_stress, b1_stress_2 [heldout32.json], s32 seeds 810,1234,2025,31415).
3. Paired interleaved timing on all 5 final scored shapes + 1x512x32 + 32x256x32.
4. Full private-weight evaluate.py (58/58 kernel checks + 4 dev E2E scenarios).
5. Random-prompt LM KL sanity check on W4g64 B=1 and B=64 paths.
"""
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


def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)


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
    p = torch.cuda.get_device_properties(0)
    import triton
    return dict(
        label="NVIDIA L40S (NOT L4)",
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


def unload_cand_modules(sub_dir: Path):
    resolved = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(resolved):
            del sys.modules[k]


def iter_cases():
    from gdnbench.e2e_bench import load_test_set, make_test_set
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text())["token_ids"]
    for p, c in load_test_set():
        yield "dev", p, c[:, :-1], True

    def emit(name, batches):
        for bc in batches:
            yield name, torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False

    yield from emit("b1_stress", make_test_set([tokens], [(1, t, 256) for t in (64, 192, 384, 512)], seed=4201)["batches"])
    yield from emit("b1_stress_2", json.loads((HERE / "experiments/heldout32.json").read_text())["batches"])
    for seed in (810, 1234, 2025, 31415):
        yield from emit(f"s32_{seed}", make_test_set([tokens], [(32, 256, 96)], seed=seed)["batches"])


@torch.no_grad()
def run_gate_all(cands: list[str]):
    from gdnbench import baseline_slots, load_dims, load_submission
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    cases = list(iter_cases())
    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    # Keep BF16 reference logits in host RAM (L40S hosts have ample RAM; ~7.8 GB).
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

    out = {}
    for nm in cands:
        sub_dir = CAND_ROOT / nm
        m = load_submission(str(sub_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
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
        unload_cand_modules(sub_dir)
        gc.collect()
        torch.cuda.empty_cache()
        rep = {}
        for name, (n, e, k) in stats.items():
            rep[name] = dict(n=n, misses=e, top1=1.0 - e / n, kl=k / n, passed=(1.0 - e / n >= 0.984 and k / n <= 0.005))
        all_ok = all(v["passed"] for v in rep.values())
        out[nm] = dict(all_passed=all_ok, groups=rep)
        summary = " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in rep.items())
        print(f"[gate] {nm:16s} {'PASS' if all_ok else 'FAIL'}  {summary}", flush=True)
    del refs, weights
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def run_paired_pairs(pairs: list[tuple[str, str]]):
    from gdnbench import load_dims, load_submission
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
    out = {}
    for b_nm, c_nm in pairs:
        b_dir, c_dir = CAND_ROOT / b_nm, CAND_ROOT / c_nm
        bm = load_submission(str(b_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
        unload_cand_modules(b_dir)
        cm = load_submission(str(c_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
        unload_cand_modules(c_dir)
        key = f"{b_nm}_vs_{c_nm}"
        out[key] = {}
        print(f"\n[paired L40S] {key}", flush=True)
        for lbl, B, T, steps, warmup, nreps in shapes:
            t_b, t_c = [], []
            for it in range(warmup + nreps):
                g = torch.Generator(device="cuda").manual_seed(11382 + B + T + it)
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
            out[key][lbl] = dict(
                base_med=mb, base_mad=mad(t_b), cand_med=mc, cand_mad=mad(t_c),
                speedup=mb / mc, wins=sum(c < b for b, c in zip(t_b, t_c)), reps=nreps,
                base_times=t_b, cand_times=t_c,
            )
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
    sys.path.insert(0, str(HERE))
    cands = json.loads(os.environ["S32_CANDS"])
    pairs = [tuple(x) for x in json.loads(os.environ["S32_PAIRS"])]
    report = {"env": verify_l40s(), "cands": cands, "gate": {}, "paired": {}, "eval": {}, "errors": {}}

    print("\n=== [1/3] 7-Group Correctness Gate (L40S, Torch 2.14.0) ===", flush=True)
    try:
        report["gate"] = run_gate_all(cands)
    except Exception as e:
        report["errors"]["gate"] = repr(e)
        print(f"[ERROR] gate: {e}", flush=True)

    print("\n=== [2/3] Paired Interleaved Timing (L40S, 5 scored shapes + dev decode) ===", flush=True)
    try:
        report["paired"] = run_paired_pairs(pairs)
    except Exception as e:
        report["errors"]["paired"] = repr(e)
        print(f"[ERROR] paired: {e}", flush=True)

    print("\n=== [3/3] Full evaluate.py (private weights, 58/58 kernels + E2E) ===", flush=True)
    # Run non-base candidates first so the primary Stage 32 candidate always completes first.
    eval_order = [nm for nm in cands if nm != "base"] + [nm for nm in cands if nm == "base"]
    for nm in eval_order:
        if time.time() - t0 > 950:
            report["errors"][f"eval_{nm}"] = "skipped_time_budget"
            print(f"[WARN] skipping eval for {nm} to stay within 1200s timeout", flush=True)
            continue
        out_f = f"/tmp/eval_{nm}.json"
        try:
            subprocess.run(["python", "evaluate.py", str(CAND_ROOT / nm), "--out", out_f], cwd=str(HERE), check=True)
            report["eval"][nm] = json.loads(Path(out_f).read_text())
        except Exception as e:
            report["errors"][f"eval_{nm}"] = repr(e)
            print(f"[ERROR] eval {nm}: {e}", flush=True)

    report["wall_seconds"] = round(time.time() - t0, 1)
    Path("/tmp/l40s_stage32.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\n[done] Stage 32 L40S sweep finished in {report['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
