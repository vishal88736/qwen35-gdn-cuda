"""Isolate why 112 byte diffs in S0 produced 1.05% logit rel_l2 at step 32."""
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

def run_check(sub_name, override_s0=None, override_win=None):
    prev = set(sys.modules)
    m = load_submission(f"experiments/.build/{sub_name}").backbone(dict(weights), dims)
    m.prefill(prompt, 256 + 96)
    for j in range(32):
        m.decode(cont[:, j])
    s0 = (m._s0_hi_all.cpu().clone(), m._s0_lo_all.cpu().clone(), m._s0_eb_all.cpu().clone())
    win_s = (m._win_k_all.cpu().clone(), m._win_u_all.cpu().clone(), m._win_g_all.cpu().clone(), m.win_pos.cpu().clone())
    if override_s0 is not None:
        m._s0_hi_all.copy_(override_s0[0].cuda())
        m._s0_lo_all.copy_(override_s0[1].cuda())
        m._s0_eb_all.copy_(override_s0[2].cuda())
    # Run decode(32) twice via snapshot
    out32 = m.decode(cont[:, 32]).float().cpu()
    m._release_workspace()
    del m
    for k in set(sys.modules) - prev:
        loc = getattr(sys.modules[k], "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(Path(f"experiments/.build/{sub_name}").resolve()):
            del sys.modules[k]
    gc.collect()
    torch.cuda.empty_cache()
    return s0, win_s, out32

s0_28a, w28a, o28a = run_check("stage28_w4_dn_fp12")
s0_28b, w28b, o28b = run_check("stage28_w4_dn_fp12")
s0_29,  w29,  o29  = run_check("stage29_w4_dn_fp12")
_, _, o28_with_29s0 = run_check("stage28_w4_dn_fp12", override_s0=s0_29)
_, _, o29_with_28s0 = run_check("stage29_w4_dn_fp12", override_s0=s0_28a)

def cmp(label, a, b):
    d = (a - b).abs()
    print(f"  {label:28s}: rel_l2={float(d.norm()/a.norm()):.6e}  mean_abs={float(d.mean()):.6e}  max={float(d.max()):.6f}", flush=True)

cmp("28a vs 28b (determinism)", o28a, o28b)
cmp("28a vs 29 (orig)", o28a, o29)
cmp("28a vs 28_with_29s0", o28a, o28_with_29s0)
cmp("28a vs 29_with_28s0", o28a, o29_with_28s0)
cmp("29 vs 28_with_29s0", o29, o28_with_29s0)
print("s0_28a vs s0_28b hi diffs:", int((s0_28a[0] != s0_28b[0]).sum()), flush=True)
print("s0_28a vs s0_29  hi diffs:", int((s0_28a[0] != s0_29[0]).sum()), "lo diffs:", int((s0_28a[1] != s0_29[1]).sum()), flush=True)
print("win_pos 28a/29:", w28a[3].tolist(), w29[3].tolist(), flush=True)
print("win_g diff:", float((w28a[2] - w29[2]).abs().max()), flush=True)
# Check actual magnitude of hi byte diffs in s0_28a vs s0_29!
diff_mask = (s0_28a[0] != s0_29[0])
print("Sample hi diff values 28a:", s0_28a[0][diff_mask][:10].tolist(), "vs 29:", s0_29[0][diff_mask][:10].tolist(), flush=True)
