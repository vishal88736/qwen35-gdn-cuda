"""Paired interleaved local RTX 4050 timings vs frozen Stage 34 across 5 scored shapes.

5 scored shapes: 1x4096x0, 8x512x0, 8x4096x0, 1x4096x32, 64x1024x32.
Reports medians, MADs, speedups, wins/reps, and 5-scored geomean.
Uses both-resident interleaved timing when two models + activations fit in 6 GiB VRAM;
falls back cleanly to CPU-weight reload-interleaved timing per rep (same alternating
b/c vs c/b order!) for memory-heavy shapes (e.g. 8x4096x0, 64x1024x32) and logs the mode.
"""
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

BUILD_ROOT = Path("experiments/.build/s35")
OUT_PATH = Path("experiments/results/stage35/pair_4050.json")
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

    # First check if both fit resident for smaller shapes; larger shapes use reload-interleaved.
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
                    g = torch.Generator(device="cuda").manual_seed(35400 + B + T + it)
                    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
                    ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
                    order = ("b", "c") if it % 2 == 0 else ("c", "b")
                    for who in order:
                        ms = run_once(bm if who == "b" else cm, prompt, ids, steps)
                        if it >= warmup:
                            (tb if who == "b" else tc).append(ms)
            else:
                if bm is not None or cm is not None:
                    del bm, cm
                    bm = cm = None
                    gc.collect()
                    torch.cuda.empty_cache()
                # Reload-interleaved: keep weights on CPU, load & time one model at a time in alternating order.
                for it in range(warmup + nreps):
                    g = torch.Generator(device="cuda").manual_seed(35400 + B + T + it)
                    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
                    ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
                    order = ("b", "c") if it % 2 == 0 else ("c", "b")
                    for who in order:
                        sdir = b_dir if who == "b" else c_dir
                        w_gpu = {k: v.to("cuda", non_blocking=False) for k, v in weights_cpu.items()}
                        m = load_submission(str(sdir)).backbone(w_gpu, dims)
                        del w_gpu
                        ms = run_once(m, prompt, ids, steps)
                        del m
                        unload(sdir)
                        gc.collect()
                        torch.cuda.empty_cache()
                        if it >= warmup:
                            (tb if who == "b" else tc).append(ms)
                    del prompt, ids
            mb, mc = median(tb), median(tc)
            wins = sum(c < b for b, c in zip(tb, tc))
            out[lbl] = dict(
                mode=mode,
                base_med_ms=round(mb, 4), base_mad_ms=round(mad(tb), 4),
                cand_med_ms=round(mc, 4), cand_mad_ms=round(mad(tc), 4),
                speedup=round(mb / mc, 5), wins=wins, reps=nreps,
                base_times_ms=[round(x, 4) for x in tb],
                cand_times_ms=[round(x, 4) for x in tc],
            )
            print(
                f"  {lbl:12s} [{mode:18s}] {mb:8.3f}±{mad(tb):.3f} -> {mc:8.3f}±{mad(tc):.3f}  "
                f"sp={mb/mc:.4f}x  wins={wins}/{nreps}",
                flush=True,
            )
        except torch.OutOfMemoryError as ex:
            del bm, cm
            bm = cm = None
            gc.collect()
            torch.cuda.empty_cache()
            out[lbl] = dict(mode=mode, error=f"OOM: {str(ex)[:200]}")
            print(f"  {lbl:12s} [{mode:18s}] OOM: {str(ex)[:140]}", flush=True)

    if bm is not None or cm is not None:
        del bm, cm
        gc.collect()
        torch.cuda.empty_cache()

    sps = [v["speedup"] for v in out.values() if "speedup" in v]
    geo = math.exp(sum(math.log(s) for s in sps) / len(sps)) if sps else None
    print(f"  -> {len(sps)}/{len(shapes)} shapes measured, geomean={geo:.5f}x" if geo else "  -> no shapes completed", flush=True)
    return dict(shapes=out, geomean_measured=round(geo, 5) if geo else None, n_measured=len(sps))


def main():
    t0 = time.time()
    dims = load_dims()
    p = torch.cuda.get_device_properties(0)
    env = dict(
        gpu=p.name, sms=p.multi_processor_count,
        vram_mb=round(p.total_memory / 1048576, 1),
        l2_mb=round(p.L2_cache_size / 1048576, 1),
        torch=torch.__version__, cuda=torch.version.cuda,
    )
    weights_cpu = {k: v.cpu() for k, v in load_weights().items()}
    torch.cuda.empty_cache()

    # Exact 5 scored shapes (same as Stage 34 L40S 5-scored set):
    # 1x4096x0, 8x512x0, 8x4096x0, 1x4096x32, 64x1024x32.
    # For RTX 4050 6 GiB: small shapes run both_resident; 8x4096x0 & 64x1024x32 use reload_interleaved.
    shapes = [
        ("1x4096x0", 1, 4096, 0, 2, 5, True),
        ("8x512x0", 8, 512, 0, 2, 5, True),
        ("1x4096x32", 1, 4096, 32, 2, 5, True),
        ("8x4096x0", 8, 4096, 0, 1, 3, False),
        ("64x1024x32", 64, 1024, 32, 1, 3, False),
    ]
    # Allow CLI filter of pairs
    which = sys.argv[1:] or ["tile", "deltalog"]
    res = {"env": env, "pairs": {}}
    if "tile" in which:
        res["pairs"]["s34_ref_vs_s35_tile_tuned"] = pair_one("s34_ref", "s35_tile_tuned", shapes, weights_cpu, dims)
    if "deltalog" in which:
        # DeltaLog flush triggers only at B>=32; still time all 5 scored shapes as requested.
        res["pairs"]["s34_ref_vs_s35_deltalog_g256"] = pair_one("s34_ref", "s35_deltalog_g256", shapes, weights_cpu, dims)
    res["wall_seconds"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"[done] saved {OUT_PATH} in {res['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
