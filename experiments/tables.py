"""Append local timing and acceptance tables to the report."""
import json
from statistics import median
from pathlib import Path

folder = Path("experiments/results")
def load(name):
    return json.loads((folder / (name + ".json")).read_text())

def spread(a):
    m = median(a)
    return f"{m:.4f} ± {median(abs(x-m) for x in a):.4f}"

print("""
### Full development runs

Latency in ms, decode per step. Each run uses its own measured reference. In particular the B1 reference varied substantially. Compare paired times before attributing changes to code.

| Run | P1 | P8 | D1 | D32 | Geomean | Tie-aware | Mean KL | Kernel cases passed | Internal gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|""")
for name in ("frozen","layout_full","warp_full","batched_full","rescore_full","window_full","direct_full"):
    d = load(name)
    e = d["e2e"]
    c = e["correctness"]
    passed = c["finite"] and c["top1"] >= .9854 and c["kl_mean"] <= .00174
    cases = [v["ok"] for slot in d["kernels"].values() for v in slot["correctness"]]
    times = "|".join(str(r["submission_ms"]) for r in e["timing"])
    print(f"|{name}|{times}|{e['speedup']:.4f}×|{c['top1']:.7f}|{c['kl_mean']:.10f}|{sum(cases)}/{len(cases)}|{'pass' if passed and all(cases) else 'fail'}|")

print("""
### Decode dispatch comparison

Six alternating pairs, 32 CUDA graph steps, median ± median absolute deviation in ms. Same packed prefill in both. The 33rd step checks finiteness after the flush. It does not establish long-horizon reference accuracy.

| Batch × context | Original dispatch | Revised dispatch | Speed ratio |
|---|---:|---:|---:|""")
for variant, file in [("rescore","batch"), ("window","window_batch"), ("direct","direct_batch")]:
    for key, row in load(file).items():
        a,b = row['base'],row['final']
        print(f"|{variant} {key}|{spread(a)}|{spread(b)}|{median(a)/median(b):.3f}×|")

print("""
### Longer decode check

B32 ctx256 with 96 teacher-forced steps and three flush boundaries. A separate text sequence sampled from the local evaluation corpus. Counts exclude prefill. The conservative retention rule here requires both aggregate stress metrics and both development metrics to pass.

| Trial | Top-1 | KL | Misses out of 3072 | Stress gates |
|---|---:|---:|---:|---|""")
for name in ("frozen","retained","rescore","window","direct"):
    rows = load(name + "_stress")
    assert len(rows)==96
    misses = sum(row[0] for row in rows)
    top1 = 1-misses/3072
    kl = sum(row[1] for row in rows)/96
    print(f"|{name}|{top1:.7f}|{kl:.10f}|{misses}|{'pass' if top1>=.9854 and kl<=.00174 else 'fail'}|")

print("""
### Local shape checks for retained and rejected trials

Independent profile runs, median ± MAD in ms. Nine kernel samples after cache eviction, three model prompt samples after warmup, decode for all 32 steps. The three largest kernel reference computations were split along independent rows to fit 6 GB. Timings use full shapes. Peak allocated memory is a PyTorch measurement. Part 1 source is unchanged, so small changes there indicate run variation.

| Shape | Points | Frozen | Retained | Peak MiB | Rescore | Peak MiB | Window | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|""")
a,b = load("frozen_profile"),load("final_profile")
w = load("window_profile")
r = load("retained_profile")
for group,weights in [('slots',[10,5,10,5,2,2,2,1,2,1]),('scenarios',[5,5,10,10,10,0,0])]:
    for key,pts in zip(a[group],weights,strict=True):
        x,y = a[group][key],b[group][key]
        field = 'samples' if group=='slots' else 'ms'
        z = w[group][key]
        retained = r[group][key]
        print(f"|{key}|{pts}|{spread(x[field])}|{spread(retained[field])}|{retained['peak_mib']:.1f}|{spread(y[field])}|{y['peak_mib']:.1f}|{spread(z[field])}|{z['peak_mib']:.1f}|")
