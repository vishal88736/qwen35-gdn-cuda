"""Profile stage26_w4_dn_fusgdn across all 4 dev scenarios with torch.profiler (GPU kernel breakdown)."""
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

dims = load_dims()
weights = load_weights()
sub_dir = Path("experiments/.build") / (sys.argv[1] if len(sys.argv) > 1 else "stage26_w4_dn_fusgdn")
m = load_submission(str(sub_dir)).backbone(dict(weights), dims)
del weights
gc.collect()
torch.cuda.empty_cache()

def prof(label, fn):
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as p:
        fn()
    torch.cuda.synchronize()
    agg = defaultdict(lambda: [0, 0.0])
    tot = 0.0
    for e in p.key_averages():
        t = getattr(e, "device_time_total", 0.0) or getattr(e, "self_device_time_total", 0.0)
        if t > 0:
            nm = e.key[:65]
            agg[nm][0] += e.count
            agg[nm][1] += t / 1000.0
            tot += t / 1000.0
    print(f"\n=== {label} (sum={tot:.3f} ms) ===", flush=True)
    for nm, (cnt, ms) in sorted(agg.items(), key=lambda x: -x[1][1])[:18]:
        print(f"  {ms:7.3f} ms ({100*ms/tot:5.1f}%)  x{cnt:4d}  {nm}", flush=True)

for label, B, T, steps in [("prefill_1x4096", 1, 4096, 0), ("prefill_8x512", 8, 512, 0), ("decode_1x512x1", 1, 512, 1), ("decode_32x256x1", 32, 256, 1)]:
    g = torch.Generator(device="cuda").manual_seed(123 + B + T)
    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
    m._release_workspace()
    if steps == 0:
        m.prefill(prompt, T)
        torch.cuda.synchronize()
        prof(label, lambda: m.prefill(prompt, T))
    else:
        ids = torch.randint(1000, 150000, (10, B), device="cuda", generator=g).unbind()
        m.prefill(prompt, T + 32)
        for t in ids[:4]:
            m.decode(t)
        torch.cuda.synchronize()
        prof(label, lambda: m.decode(ids[5]))
    m._release_workspace()
