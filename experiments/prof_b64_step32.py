"""Profile 1 decode step at B=64 ctx=1024 to inspect batched W4g64 LM head + rerank_hist_cap cost."""
import gc
import sys
from collections import defaultdict
import torch
from torch.profiler import ProfilerActivity, profile
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

sub_dir = sys.argv[1] if len(sys.argv) > 1 else "experiments/.build/s32/w8qd_w4_lm4b"
B, T = int(sys.argv[2]) if len(sys.argv) > 2 else 64, int(sys.argv[3]) if len(sys.argv) > 3 else 1024

dims = load_dims()
weights = load_weights()
m = load_submission(sub_dir).backbone(dict(weights), dims)
del weights
gc.collect()
torch.cuda.empty_cache()

g = torch.Generator(device="cuda").manual_seed(999)
p = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
ids = torch.randint(1000, 150000, (6, B), device="cuda", generator=g).unbind()
m.prefill(p, T + 32)
for t in ids[:3]:
    m.decode(t)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
    m.decode(ids[4])
    torch.cuda.synchronize()
m._release_workspace()

agg = defaultdict(lambda: [0, 0.0])
tot = 0.0
for e in prof.key_averages():
    t = getattr(e, "device_time_total", 0.0) or getattr(e, "self_device_time_total", 0.0)
    if t > 0:
        nm = e.key[:70]
        agg[nm][0] += e.count
        agg[nm][1] += t / 1000.0
        tot += t / 1000.0
print(f"=== {sub_dir} {B}x{T} decode step sum={tot:.3f} ms ===", flush=True)
for nm, (cnt, ms) in sorted(agg.items(), key=lambda x: -x[1][1])[:20]:
    print(f"  {ms:7.3f} ms ({100*ms/tot:5.1f}%) x{cnt:3d}  {nm}", flush=True)
