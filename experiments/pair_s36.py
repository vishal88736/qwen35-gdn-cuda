"""Paired interleaved local RTX 4050 timings vs exact Stage 34 across 5 scored + 32x256x32."""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import json
import math
import sys
import time
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

BUILD_ROOT = Path("experiments/.build/s36")
OUT_PATH = Path("experiments/results/stage36/pair_4050.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def unload(sub_dir: Path):
    r = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(r):
            del sys.modules[k]


def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)


@torch.no_grad()
def run_once(m, prompt, ids, steps):
    m._release_workspace()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    if steps == 0:
        torch.cuda.synchronize()
        e0.record()
        o = m.prefill(prompt, prompt.shape[1])
        e1.record()
        e1.synchronize()
    else:
        max_len = prompt.shape[1] + steps
        m.prefill(prompt, max_len)
        m.decode(ids[0])
        m.decode(ids[1])
        m.prefill(prompt, max_len)
        torch.cuda.synchronize()
        e0.record()
        for tok in ids:
            o = m.decode(tok)
        e1.record()
        e1.synchronize()
    assert torch.isfinite(o).all(), "non-finite logits"
    ms = e0.elapsed_time(e1)
    m._release_workspace()
    return ms


@torch.no_grad()
def pair_one(b_nm: str, c_nm: str, shapes, weights_cpu: dict, dims):
    b_dir, c_dir = BUILD_ROOT / b_nm, BUILD_ROOT / c_nm
    print(f"\n[pair 4050] {b_nm} vs {c_nm}", flush=True)
    bm = cm = None
    out = {}
    for lbl, B, T, steps, warmup, nreps, prefer_resident in shapes:
        tb, tc = [], []
        mode = "both_resident" if prefer_resident else "reload_interleaved"
        try:
            if mode == "both_resident":
                if bm is None:
                    w_gpu = {k: v.to("cuda", non_blocking=False) for k, v in weights_cpu.items()}
                    bm = load_submission(str(b_dir)).backbone(dict(w_gpu), dims)
                    unload(b_dir)
                    cm = load_submission(str(c_dir)).backbone(dict(w_gpu), dims)
                    unload(c_dir)
                    del w_gpu
                    torch.cuda.empty_cache()
                for it in range(warmup + nreps):
                    g = torch.Generator(device="cuda").manual_seed(36400 + B + T + it)
                    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
                    ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
                    for who in (("b", "c") if it % 2 == 0 else ("c", "b")):
                        ms = run_once(bm if who == "b" else cm, prompt, ids, steps)
                        if it >= warmup:
                            (tb if who == "b" else tc).append(ms)
            else:
                if bm is not None or cm is not None:
                    del bm, cm
                    bm = cm = None
                    gc.collect(); torch.cuda.empty_cache()
                for it in range(warmup + nreps):
                    g = torch.Generator(device="cuda").manual_seed(36400 + B + T + it)
                    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
                    ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
                    for who in (("b", "c") if it % 2 == 0 else ("c", "b")):
                        sdir = b_dir if who == "b" else c_dir
                        w_gpu = {k: v.to("cuda", non_blocking=False) for k, v in weights_cpu.items()}
                        m = load_submission(str(sdir)).backbone(w_gpu, dims)
                        del w_gpu
                        ms = run_once(m, prompt, ids, steps)
                        del m
                        unload(sdir)
                        gc.collect(); torch.cuda.empty_cache()
                        if it >= warmup:
                            (tb if who == "b" else tc).append(ms)
                    del prompt, ids
            mb, mc = median(tb), median(tc)
            wins = sum(c < b for b, c in zip(tb, tc))
            out[lbl] = dict(
                mode=mode,
                base_med_ms=round(mb, 4), base_mad_ms=round(mad(tb), 4),
                cand_med_ms=round(mc, 4), cand_mad_ms=round(mad(tc), 4),
                delta_ms=round(mc - mb, 4),
                speedup=round(mb / mc, 5), wins=wins, reps=nreps,
                base_times_ms=[round(x, 4) for x in tb],
                cand_times_ms=[round(x, 4) for x in tc],
            )
            print(
                f"  {lbl:12s} [{mode:18s}] {mb:8.3f}±{mad(tb):.3f} -> {mc:8.3f}±{mad(tc):.3f}  "
                f"d={mc-mb:+.3f} ms  sp={mb/mc:.4f}x  wins={wins}/{nreps}",
                flush=True,
            )
        except torch.OutOfMemoryError as ex:
            del bm, cm
            bm = cm = None
            gc.collect(); torch.cuda.empty_cache()
            out[lbl] = dict(mode=mode, error=f"OOM: {str(ex)[:200]}")
            print(f"  {lbl:12s} [{mode:18s}] OOM: {str(ex)[:140]}", flush=True)

    if bm is not None or cm is not None:
        del bm, cm
        gc.collect(); torch.cuda.empty_cache()
    scored_keys = [k for k in ("1x4096x0", "8x512x0", "8x4096x0", "1x4096x32", "64x1024x32") if k in out and "speedup" in out[k]]
    geo_s = math.exp(sum(math.log(out[k]["speedup"]) for k in scored_keys) / len(scored_keys)) if scored_keys else None
    all_sps = [v["speedup"] for v in out.values() if "speedup" in v]
    geo_a = math.exp(sum(math.log(s) for s in all_sps) / len(all_sps)) if all_sps else None
    print(f"  -> {len(scored_keys)}/5 scored geomean={geo_s:.5f}x  all({len(all_sps)})={geo_a:.5f}x" if geo_s else "  -> incomplete", flush=True)
    return dict(shapes=out, geomean_scored=round(geo_s, 5) if geo_s else None, geomean_all=round(geo_a, 5) if geo_a else None, n_scored=len(scored_keys))


def main():
    t0 = time.time()
    dims = load_dims()
    p = torch.cuda.get_device_properties(0)
    env = dict(
        gpu=p.name, sms=p.multi_processor_count,
        vram_mb=round(p.total_memory / 1048576, 1),
        l2_mb=round(p.L2_cache_size / 1048576, 1),
        torch=torch.__version__, cuda=torch.version.cuda,
        alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    )
    weights_cpu = {k: v.cpu() for k, v in load_weights().items()}
    torch.cuda.empty_cache()

    all_shapes = {
        "1x4096x0": ("1x4096x0", 1, 4096, 0, 2, 7, True),
        "8x512x0": ("8x512x0", 8, 512, 0, 2, 7, True),
        "1x4096x32": ("1x4096x32", 1, 4096, 32, 2, 7, True),
        "32x256x32": ("32x256x32", 32, 256, 32, 2, 7, True),
        "8x4096x0": ("8x4096x0", 8, 4096, 0, 1, 3, False),
        "64x1024x32": ("64x1024x32", 64, 1024, 32, 1, 3, False),
    }

    which = sys.argv[1:] or ["s36_b1_stream", "s36_no_h3584", "s36_win16", "s36_comb"]
    plan = {
        "s36_b1_stream": ["1x4096x32", "1x4096x0", "8x512x0", "32x256x32"],
        "s36_no_h3584": ["1x4096x0", "8x512x0", "8x4096x0"],
        "s36_win16": ["32x256x32", "64x1024x32"],
        "s36_b1_noh3584": ["1x4096x0", "8x512x0", "8x4096x0", "1x4096x32", "32x256x32", "64x1024x32"],
        "s36_nh_win16": ["1x4096x0", "8x512x0", "8x4096x0", "1x4096x32", "32x256x32", "64x1024x32"],
        "s36_comb": ["1x4096x0", "8x512x0", "8x4096x0", "1x4096x32", "32x256x32", "64x1024x32"],
    }
    res = {"env": env, "pairs": {}}
    if OUT_PATH.exists():
        try:
            old = json.loads(OUT_PATH.read_text())
            res["pairs"].update(old.get("pairs", {}))
        except Exception:
            pass
    for c in which:
        sh = [all_shapes[k] for k in plan[c]]
        res["pairs"][f"s34_ref_vs_{c}"] = pair_one("s34_ref", c, sh, weights_cpu, dims)
        res["wall_seconds"] = round(time.time() - t0, 1)
        OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"[done] saved {OUT_PATH} in {res['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
