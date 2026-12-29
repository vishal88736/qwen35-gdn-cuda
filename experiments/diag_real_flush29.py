"""Check logit diff distribution at step 32 (s28 vs s29) and compare with 1e-5 perturbation vs scalar."""
import gc
import json
import sys
from pathlib import Path

import torch
from gdnbench import load_dims, load_submission
from gdnbench.e2e_bench import make_test_set
from gdnbench.weights import load_weights

dims = load_dims()
weights = load_weights()
tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
bc = make_test_set([tokens], [(32, 256, 96)], seed=810)["batches"][0]
prompt = torch.tensor(bc["prompt"], device="cuda")
cont = torch.tensor(bc["continuation"], device="cuda")

def run_to_32(sub_name):
    prev = set(sys.modules)
    m = load_submission(f"experiments/.build/{sub_name}").backbone(dict(weights), dims)
    m.prefill(prompt, 256 + 96)
    for j in range(32):
        m.decode(cont[:, j])
    hi_after = m._s0_hi_all.cpu().clone()
    lo_after = m._s0_lo_all.cpu().clone()
    eb_after = m._s0_eb_all.cpu().clone()
    out32 = m.decode(cont[:, 32]).float().cpu()
    m._release_workspace()
    del m
    for k in set(sys.modules) - prev:
        loc = getattr(sys.modules[k], "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(Path(f"experiments/.build/{sub_name}").resolve()):
            del sys.modules[k]
    gc.collect()
    torch.cuda.empty_cache()
    return hi_after, lo_after, eb_after, out32

for fmt in ("fp10", "fp12"):
    h28, l28, e28, o28 = run_to_32(f"stage28_w4_dn_{fmt}")
    h29, l29, e29, o29 = run_to_32(f"stage29_w4_dn_{fmt}")
    print(f"\n=== {fmt} AFTER REAL STEP 31 FLUSH ===", flush=True)
    print(f"  s0_hi byte diffs: {int((h28 != h29).sum())} / {h28.numel()} ({float((h28 != h29).float().mean()):.6e})", flush=True)
    print(f"  s0_lo byte diffs: {int((l28 != l29).sum())} / {l28.numel()} ({float((l28 != l29).float().mean()):.6e})", flush=True)
    print(f"  s0_eb byte diffs: {int((e28 != e29).sum())}", flush=True)
    d = (o29 - o28).abs()
    print(f"  step32 logits: rel_l2={float(d.norm()/o28.norm()):.6e}  mean_abs={float(d.mean()):.6e}  "
          f"p99={float(d.quantile(0.99)):.6f}  max={float(d.max()):.6f}  frac_gt_0.05={float((d > 0.05).float().mean()):.6e}", flush=True)
    # Check per-batch-row max diff and per-layer hi byte diff!
    layer_diffs = ((h28 != h29).view(18, -1).sum(dim=1)).tolist()
    print(f"  per-layer hi diffs: {layer_diffs}", flush=True)
    b_diffs = ((h28 != h29).view(18, 32, -1).sum(dim=(0, 2))).tolist()
    print(f"  per-batch hi diffs: {b_diffs}", flush=True)
    l_max = d.max(dim=-1).values.tolist()
    print(f"  per-batch logit max: {[round(x, 3) for x in l_max[:8]]} ... max={max(l_max):.4f}", flush=True)
