"""Profile prefill B=8 T=4096 (8x4096x0) kernel breakdown on local RTX 4050."""
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

sub_dir = sys.argv[1] if len(sys.argv) > 1 else "experiments/.build/s32/base"
out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "experiments/results/stage32/prof_b8t4096.json")

dims = load_dims()
weights = load_weights()
m = load_submission(sub_dir).backbone(dict(weights), dims)
del weights
gc.collect()
torch.cuda.empty_cache()

B, T = 8, 4096
g = torch.Generator(device="cuda").manual_seed(11382)
p = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)

# Warmup
for _ in range(2):
    m._release_workspace()
    y = m.prefill(p, T)
    torch.cuda.synchronize()
    del y

with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
    y = m.prefill(p, T)
    torch.cuda.synchronize()
del y
m._release_workspace()

agg = defaultdict(lambda: [0, 0.0])
tot = 0.0
for e in prof.key_averages():
    t = getattr(e, "device_time_total", 0.0) or getattr(e, "self_device_time_total", 0.0)
    if t > 0:
        nm = e.key
        agg[nm][0] += e.count
        agg[nm][1] += t / 1000.0
        tot += t / 1000.0

def bucket(nm):
    low = nm.lower()
    if "_w8a8_g128_mlp_swiglu" in low:
        return "w8a8_mlp_gu_fused"
    if "_w8a8_g128_gemm" in low:
        return "w8a8_gemm"
    if "gemm" in low or "cublas" in low or "nvjet" in low or "cutlass" in low:
        return "other_gemm_ba"
    if "_gdn_" in low or "solve_tril" in low or "gdn_scan" in low or "gdn_kkt" in low:
        return "gdn_prefill"
    if "sage" in low or "attn_prep_prefill" in low or "attn_gate_epilogue" in low:
        return "sage_attn"
    if "conv1d" in low:
        return "conv1d"
    if "rmsnorm" in low:
        return "rmsnorm"
    if "lm_" in low or "rerank" in low or "w5g64" in low or "w4g64" in low:
        return "lm_head"
    return "other"

buckets = defaultdict(float)
rows = []
for nm, (cnt, ms) in sorted(agg.items(), key=lambda x: -x[1][1]):
    b = bucket(nm)
    buckets[b] += ms
    rows.append(dict(name=nm[:90], bucket=b, count=cnt, ms=round(ms, 3), pct=round(100.0 * ms / tot, 2)))

gemm_ms = buckets["w8a8_gemm"] + buckets["w8a8_mlp_gu_fused"]
report = dict(
    sub=sub_dir,
    total_ms=round(tot, 3),
    gemm_w8a8_ms=round(gemm_ms, 3),
    gemm_w8a8_pct=round(100.0 * gemm_ms / tot, 2),
    buckets={k: dict(ms=round(v, 3), pct=round(100.0 * v / tot, 2)) for k, v in sorted(buckets.items(), key=lambda x: -x[1])},
    kernels=rows[:25],
)
out_path.write_text(json.dumps(report, indent=2))
print(f"=== {sub_dir} 8x4096x0 total={tot:.3f} ms | W8A8 GEMMs={gemm_ms:.3f} ms ({100*gemm_ms/tot:.1f}%) ===", flush=True)
for k, v in report["buckets"].items():
    print(f"  {k:20s}: {v['ms']:8.3f} ms ({v['pct']:5.1f}%)", flush=True)
print("--- top kernels ---", flush=True)
for r in rows[:15]:
    print(f"  {r['ms']:8.3f} ms ({r['pct']:5.1f}%) x{r['count']:4d} [{r['bucket']}] {r['name']}", flush=True)
