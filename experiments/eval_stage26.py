"""Evaluate Stage 26 candidates on dev (1712), b32_stress (3072), b1_stress (1024)."""
import gc
import json
import sys
from pathlib import Path

import torch
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
from gdnbench.weights import load_weights

dims = load_dims()
weights = load_weights()
ref_bb = SlotBackbone(weights, dims, baseline_slots())
tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
b32_case = make_test_set([tokens], [(32, 256, 96)], seed=810)["batches"][0]
b1_cases = make_test_set([tokens], [(1, 64, 256), (1, 192, 256), (1, 384, 256), (1, 512, 256)], seed=4201)["batches"]

tests = [("dev", p, c) for p, c in load_test_set()]
tests.append(("b32_stress", torch.tensor(b32_case["prompt"], device="cuda"), torch.tensor(b32_case["continuation"], device="cuda")))
for bc in b1_cases:
    tests.append(("b1_stress", torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda")))

refs = []
for name, prompt, cont in tests:
    steps = cont.T if name != "dev" else cont.T[:-1]
    refs.append([ref_bb.prefill(prompt, prompt.size(1) + cont.size(1)).cpu()] + [ref_bb.decode(t).cpu() for t in steps])
    ref_bb.cache = None
del ref_bb
gc.collect()
torch.cuda.empty_cache()
print("References ready (dev 1712, b32_stress 3072, b1_stress 1024)", flush=True)


def clear_sub_modules(sub_dir: Path, prev: set):
    for k in set(sys.modules) - prev:
        loc = getattr(sys.modules[k], "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(sub_dir.resolve()):
            del sys.modules[k]


def eval_accuracy(sub_dir: Path):
    prev = set(sys.modules)
    m = load_submission(str(sub_dir)).backbone(dict(weights), dims)
    stats = {}
    for (name, prompt, cont), rlist in zip(tests, refs):
        m._release_workspace()
        for j, ref in enumerate(rlist):
            logits = m.decode(cont[:, j - 1]) if j else m.prefill(prompt, prompt.size(1) + cont.size(1))
            if name != "dev" and j == 0:
                continue
            ok, _, div, fin = _compare(ref.cuda(), logits, dims.vocab)
            assert fin
            st = stats.setdefault(name, [0, 0, 0.0])
            st[0] += len(prompt)
            st[1] += int((~ok).sum())
            st[2] += float(div.sum())
    m._release_workspace()
    del m
    clear_sub_modules(sub_dir, prev)
    gc.collect()
    torch.cuda.empty_cache()
    return {k: {"positions": p, "misses": ms_, "top1": 1.0 - ms_ / p, "kl": ks / p} for k, (p, ms_, ks) in stats.items()}


report_path = Path("experiments/results/stage26_acc.json")
report = json.loads(report_path.read_text()) if ("--resume" in sys.argv and report_path.exists()) else {}
pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]
names = pos_args if pos_args else [
    "stage26_w5_k512_dn",
    "stage26_w5_k1024_dngt",
    "stage26_w4_k2048_dn",
    "stage26_w4_dn_fusgdn",
    "stage26_w4_dngt_attn37",
    "stage26_w4_dngtout_attn37",
    "stage26_w5_k1024_dngtout_a37",
    "stage26_w4_dn_w8a8b32",
]
for nm in names:
    if nm in report:
        continue
    r = eval_accuracy(Path("experiments/.build") / nm)
    report[nm] = r
    dv, s32, s1 = r["dev"], r["b32_stress"], r["b1_stress"]
    ok_gate = (dv["top1"] >= 0.9854 and dv["kl"] <= 0.00174 and s32["misses"] <= 44 and s32["kl"] <= 0.00174)
    print(f"{nm:30s} {'PASS' if ok_gate else 'FAIL'}  dev={dv['kl']:.6f}({dv['misses']:2d})  "
          f"s32={s32['kl']:.6f}({s32['misses']:2d}/3072)  s1={s1['kl']:.6f}({s1['misses']:2d}/1024)", flush=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
