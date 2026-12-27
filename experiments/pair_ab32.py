"""Direct paired interleaved timing between any two tags in experiments/.build/s32/."""
import gc
import json
import statistics as st
import sys
from pathlib import Path

import torch
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

ROOT = Path("experiments/.build/s32")
tag_a, tag_b = sys.argv[1], sys.argv[2]
shapes_arg = sys.argv[3:] if len(sys.argv) > 3 else ["1x4096x32", "64x1024x32", "1x4096x0", "8x512x0", "8x4096x0"]
out = Path(f"experiments/results/stage32/ab_{tag_a}_vs_{tag_b}.json")

weights = load_weights()


def load(tag):
    path = (ROOT / tag).resolve()
    model = load_submission(str(path)).backbone(dict(weights), load_dims())
    for key, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve().is_relative_to(path):
            del sys.modules[key]
    return model


a, b = load(tag_a), load(tag_b)
del weights


def share(x, y):
    if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.stride() == y.stride() and torch.equal(x, y):
        return x
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        return tuple(share(l, r) for l, r in zip(x, y))
    return y


for x, y in zip(a.layers, b.layers):
    for k in x.keys() & y.keys():
        y[k] = share(x[k], y[k])
for k in ("lm_q", "lm_sc", "lm_w5_lo4", "lm_w5_hi1", "lm_w5_sc", "lm4", "sc4", "embed"):
    if hasattr(a, k) and hasattr(b, k):
        setattr(b, k, share(getattr(a, k), getattr(b, k)))
gc.collect()
torch.cuda.empty_cache()

ALL = [(1, 4096, 32), (32, 256, 32), (64, 1024, 32), (1, 4096, 0), (8, 512, 0), (8, 4096, 0)]
report = {}
for B, T, D in ALL:
    name = f"{B}x{T}x{D}"
    if name not in shapes_arg:
        continue
    ts = [[], []]
    nrep = 6 if D else 4
    for i in range(nrep + 1):
        g = torch.Generator(device="cuda").manual_seed(21382 + i)
        p = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
        ids = torch.randint(1000, 150000, (D, B), device="cuda", generator=g).unbind()
        for k in (i % 2, 1 - i % 2):
            m = (a, b)[k]
            if D:
                m.prefill(p, T + D)
                for t in ids[:2]:
                    m.decode(t)
                m.prefill(p, T + D)
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0.record()
            if D:
                for t in ids:
                    y = m.decode(t)
            else:
                y = m.prefill(p, T)
            t1.record()
            t1.synchronize()
            if i:
                ts[k].append(t0.elapsed_time(t1))
            assert torch.isfinite(y).all()
            m._release_workspace()
            del y
    med = list(map(st.median, ts))
    mad = [st.median(abs(x - v) for x in r) for v, r in zip(med, ts)]
    wins = sum(y < x for x, y in zip(*ts))
    report[name] = dict(times=ts, med=med, mad=mad, wins=wins, n=nrep, delta_ms=med[1] - med[0], speedup=med[0] / med[1])
    print(f"{name:12s} {tag_a}={med[0]:.3f}±{mad[0]:.3f}  {tag_b}={med[1]:.3f}±{mad[1]:.3f}  delta={med[1]-med[0]:+.3f} ms  sp={med[0]/med[1]:.4f}x  wins={wins}/{nrep}", flush=True)
    out.write_text(json.dumps(report, indent=2))
    torch.cuda.empty_cache()
