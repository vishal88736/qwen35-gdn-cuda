"""Compare stage28 vs stage29 step-by-step on s32_810 (steps 0..95) to isolate exact divergence step."""
import gc
import json
import sys
from pathlib import Path

import torch
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _compare, make_test_set
from gdnbench.weights import load_weights

dims = load_dims()
weights = load_weights()
ref_bb = SlotBackbone(weights, dims, baseline_slots())
tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
bc = make_test_set([tokens], [(32, 256, 96)], seed=810)["batches"][0]
prompt = torch.tensor(bc["prompt"], device="cuda")
cont = torch.tensor(bc["continuation"], device="cuda")
refs = [ref_bb.prefill(prompt, 256 + 96).cpu()] + [ref_bb.decode(t).cpu() for t in cont.T]
del ref_bb
gc.collect()
torch.cuda.empty_cache()

def run_steps(sub_name, fmt):
    prev = set(sys.modules)
    m = load_submission(f"experiments/.build/{sub_name}").backbone(dict(weights), dims)
    m.prefill(prompt, 256 + 96)
    per_step = []
    logits_snap = {}
    for j in range(96):
        logits = m.decode(cont[:, j])
        ok, _, div, fin = _compare(refs[j + 1].cuda(), logits, dims.vocab)
        assert fin
        per_step.append((int((~ok).sum()), float(div.sum())))
        if j in (30, 31, 32, 63, 64, 95):
            logits_snap[j] = logits.float().cpu()
    del m
    for k in set(sys.modules) - prev:
        loc = getattr(sys.modules[k], "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(Path(f"experiments/.build/{sub_name}").resolve()):
            del sys.modules[k]
    gc.collect()
    torch.cuda.empty_cache()
    return per_step, logits_snap

for fmt in ("fp10", "fp12"):
    s28, l28 = run_steps(f"stage28_w4_dn_{fmt}", fmt)
    s29, l29 = run_steps(f"stage29_w4_dn_{fmt}", fmt)
    print(f"\n=== {fmt}: s28 vs s29 (96 steps) ===", flush=True)
    for w0, w1, lbl in ((0, 31, "0..30"), (31, 32, "31(flush)"), (32, 63, "32..62"), (63, 64, "63(flush)"), (64, 96, "64..95")):
        m28 = sum(x[0] for x in s28[w0:w1]); k28 = sum(x[1] for x in s28[w0:w1]) / ((w1 - w0) * 32)
        m29 = sum(x[0] for x in s29[w0:w1]); k29 = sum(x[1] for x in s29[w0:w1]) / ((w1 - w0) * 32)
        print(f"  {lbl:10s}  s28={k28:.6f}({m28:2d})  s29={k29:.6f}({m29:2d})", flush=True)
    for j in (30, 31, 32, 63, 64, 95):
        print(f"  logits max_diff step {j}: {float((l29[j] - l28[j]).abs().max()):.6f}", flush=True)
