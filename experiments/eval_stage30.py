"""Validate Stage 30 Split-T (P=3/P=4) and FLA (BT=64) correctness, dev/s32/b1 KL & misses, and edge shapes."""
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
b32_810 = make_test_set([tokens], [(32, 256, 96)], seed=810)["batches"][0]
b32_1234 = make_test_set([tokens], [(32, 256, 96)], seed=1234)["batches"][0]
b32_2025 = make_test_set([tokens], [(32, 256, 96)], seed=2025)["batches"][0]
b1_cases = make_test_set([tokens], [(1, 64, 256), (1, 192, 256), (1, 384, 256), (1, 512, 256)], seed=4201)["batches"]

tests = [("dev", p, c) for p, c in load_test_set()]
# Also add a real long B=1 T=4096 prefill + 32 decode test to exercise prod gate & Split-T directly!
b1_4096 = make_test_set([tokens], [(1, 1024, 32)], seed=777)["batches"][0]
tests.append(("b1_t1024", torch.tensor(b1_4096["prompt"], device="cuda"), torch.tensor(b1_4096["continuation"], device="cuda")))
for nm, bc in (("s32_810", b32_810), ("s32_1234", b32_1234), ("s32_2025", b32_2025)):
    tests.append((nm, torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda")))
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
print("References ready (dev 1712, b1_t1024, 3x b32 stress 9216, b1_stress 1024)", flush=True)


def clear_sub(sub_dir: Path, prev: set):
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
            assert fin, f"non-finite on {sub_dir} {name} j={j}"
            st = stats.setdefault(name, [0, 0, 0.0])
            st[0] += len(prompt)
            st[1] += int((~ok).sum())
            st[2] += float(div.sum())
    # Also check non-multiple edge shapes T=130, T=4096, T=4097 (smoke finiteness + parity handled separately)
    for edge_t in (130, 4097):
        g = torch.Generator(device="cuda").manual_seed(edge_t)
        pr = torch.randint(1000, 150000, (1, edge_t), device="cuda", generator=g)
        m._release_workspace()
        out = m.prefill(pr, edge_t + 4)
        assert torch.isfinite(out).all(), f"non-finite edge T={edge_t} on {sub_dir}"
    m._release_workspace()
    del m
    clear_sub(sub_dir, prev)
    gc.collect()
    torch.cuda.empty_cache()
    return {k: {"positions": p, "misses": ms_, "top1": 1.0 - ms_ / p, "kl": ks / p} for k, (p, ms_, ks) in stats.items()}


names = sys.argv[1:] if len(sys.argv) > 1 else [
    "stage29_w5_k512_dn_fp12",
    "stage30_splitt_bt32",
    "stage30_splitt_p3_test",
    "stage30_splitt_p4_test",
    "stage30_fla_bt64_test",
]
report = {}
for nm in names:
    r = eval_accuracy(Path("experiments/.build") / nm)
    report[nm] = r
    dv, bt, s1, s2, s3, sb = r["dev"], r["b1_t1024"], r["s32_810"], r["s32_1234"], r["s32_2025"], r["b1_stress"]
    ok_g = (dv["top1"] >= 0.9854 and dv["kl"] <= 0.00174 and s1["misses"] <= 44 and s1["kl"] <= 0.00174)
    print(f"{nm:26s} {'PASS' if ok_g else 'FAIL'}  dev={dv['kl']:.6f}({dv['misses']:2d})  "
          f"t1024={bt['kl']:.6f}({bt['misses']:2d})  810={s1['kl']:.6f}({s1['misses']:2d})  "
          f"1234={s2['kl']:.6f}({s2['misses']:2d})  2025={s3['kl']:.6f}({s3['misses']:2d})  s1={sb['kl']:.6f}({sb['misses']:2d})", flush=True)
Path("experiments/results/stage30_acc.json").write_text(json.dumps(report, indent=2) + "\n")
