"""Single-model B64 ctx1024 timing (avoids 2-model VRAM OOM on 6 GiB RTX 4050)."""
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

name = sys.argv[1]
sub_dir = Path("experiments/.build") / name
dims = load_dims()
weights = load_weights()
m = load_submission(str(sub_dir)).backbone(dict(weights), dims)
del weights
gc.collect()
torch.cuda.empty_cache()

B, T, steps, warmup, reps = 64, 1024, 32, 2, 6
ts = []
for it in range(warmup + reps):
    g = torch.Generator(device="cuda").manual_seed(900 + it)
    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
    ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind()
    m._release_workspace()
    m.prefill(prompt, T + steps)
    m.decode(ids[0])
    m.decode(ids[1])
    m.prefill(prompt, T + steps)
    e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    e0.record()
    for tok in ids:
        out = m.decode(tok)
    e1.record()
    e1.synchronize()
    assert torch.isfinite(out).all()
    if it >= warmup:
        ts.append(e0.elapsed_time(e1))
    m._release_workspace()

res = {"model": name, "shape": "64x1024x32", "ms": ts, "med": median(ts), "mad": mad(ts), "ms_per_step": median(ts) / steps}
print(f"{name:30s} 64x1024x32: {median(ts):.3f}±{mad(ts):.3f} ms ({median(ts)/steps:.3f} ms/step)", flush=True)
p = Path("experiments/results/b64_single.json")
rep = json.loads(p.read_text()) if p.exists() else {}
rep[name] = res
p.write_text(json.dumps(rep, indent=2) + "\n")
