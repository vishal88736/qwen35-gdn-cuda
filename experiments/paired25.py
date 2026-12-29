"""Paired interleaved timing comparison between compact21 and Stage 25 candidate(s) across all 7 shapes."""
import gc
import json
import sys
from pathlib import Path
from statistics import median

import torch
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)

def clear_sub(sub_dir: Path, prev: set):
    for k in set(sys.modules) - prev:
        loc = getattr(sys.modules[k], "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(sub_dir.resolve()):
            del sys.modules[k]

dims = load_dims()
weights = load_weights()

cand_name = sys.argv[1] if len(sys.argv) > 1 else "stage25_w5_dngt"
base_dir = Path("experiments/.build/compact21")
cand_dir = Path("experiments/.build") / cand_name

prev_b = set(sys.modules)
base_m = load_submission(str(base_dir)).backbone(dict(weights), dims)
# Avoid module cache collision for backbone/quant_gemm/etc. when loading second submission!
# Remove module names loaded from base_dir while keeping references alive inside base_m's methods.
base_cls_mods = [k for k in set(sys.modules) - prev_b]
clear_sub(base_dir, prev_b)
prev_c = set(sys.modules)
cand_m = load_submission(str(cand_dir)).backbone(dict(weights), dims)
del weights
gc.collect()
torch.cuda.empty_cache()

shapes = [
    ("1x4096x0", 1, 4096, 0, 2, 6),
    ("8x512x0", 8, 512, 0, 2, 6),
    ("8x4096x0", 8, 4096, 0, 2, 6),
    ("1x512x32", 1, 512, 32, 2, 6),
    ("1x4096x32", 1, 4096, 32, 2, 6),
    ("32x256x32", 32, 256, 32, 2, 6),
]

report = {"base": str(base_dir), "cand": str(cand_dir), "shapes": {}}
for label, B, T, steps, warmup, pairs in shapes:
    t_b, t_c = [], []
    for it in range(warmup + pairs):
        g = torch.Generator(device="cuda").manual_seed(500 + B + T + it)
        prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
        ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
        order = (("base", "cand") if it % 2 == 0 else ("cand", "base"))
        for who in order:
            m = base_m if who == "base" else cand_m
            m._release_workspace()
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            if steps == 0:
                torch.cuda.synchronize()
                e0.record()
                out = m.prefill(prompt, T)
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
                    out = m.decode(tok)
                e1.record()
                e1.synchronize()
            assert torch.isfinite(out).all()
            if it >= warmup:
                (t_b if who == "base" else t_c).append(e0.elapsed_time(e1))
            m._release_workspace()
    mb, mc = median(t_b), median(t_c)
    sp = mb / mc
    report["shapes"][label] = {
        "base_ms": t_b, "cand_ms": t_c,
        "base_med": mb, "base_mad": mad(t_b),
        "cand_med": mc, "cand_mad": mad(t_c),
        "speedup": sp,
        "cand_wins": sum(c < b for b, c in zip(t_b, t_c)),
    }
    print(f"{label:12s} base={mb:8.3f}±{mad(t_b):.3f}  cand={mc:8.3f}±{mad(t_c):.3f}  "
          f"sp={sp:.4f}x  wins={sum(c < b for b, c in zip(t_b, t_c))}/{pairs}", flush=True)
    torch.cuda.empty_cache()

out_p = Path("experiments/results") / f"paired25_{cand_name}.json"
out_p.write_text(json.dumps(report, indent=2) + "\n")
