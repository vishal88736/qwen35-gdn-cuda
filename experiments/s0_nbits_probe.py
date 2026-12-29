"""Probe 9/10/11/12-bit symmetric INT and g16/g8 INT8 & FP8 E4M3/FP10 on win32 S0 (B>=32),
checking dev (1712), b32_stress seed=810 (3072), AND unseen b32_stress seed=1234 (3072)."""
import gc
import json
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

tests = [("dev", p, c) for p, c in load_test_set()]
tests.append(("s32_810", torch.tensor(b32_810["prompt"], device="cuda"), torch.tensor(b32_810["continuation"], device="cuda")))
tests.append(("s32_1234", torch.tensor(b32_1234["prompt"], device="cuda"), torch.tensor(b32_1234["continuation"], device="cuda")))

refs = []
for name, prompt, cont in tests:
    steps = cont.T if name != "dev" else cont.T[:-1]
    refs.append([ref_bb.prefill(prompt, prompt.size(1) + cont.size(1)).cpu()] + [ref_bb.decode(t).cpu() for t in steps])
    ref_bb.cache = None
del ref_bb
gc.collect()
torch.cuda.empty_cache()

def q_int(x: torch.Tensor, bits: int, group_k: int = 128) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    sh = x.shape
    xg = x.view(*sh[:-2], 128 // group_k, group_k, sh[-1])
    sc = xg.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / float(qmax)
    sc = sc.half().float().clamp_min_(1e-30)
    return ((xg / sc).round().clamp(-qmax, qmax) * sc).view(sh).half()

def q_fp_e4m3(x: torch.Tensor, group_k: int = 128) -> torch.Tensor:
    sh = x.shape
    xg = x.view(*sh[:-2], 128 // group_k, group_k, sh[-1])
    sc = xg.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / 448.0
    sc = sc.half().float().clamp_min_(1e-30)
    return ((xg / sc).to(torch.float8_e4m3fn).float() * sc).view(sh).half()

def q_fp_e5m2(x: torch.Tensor, group_k: int = 128) -> torch.Tensor:
    sh = x.shape
    xg = x.view(*sh[:-2], 128 // group_k, group_k, sh[-1])
    sc = xg.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / 57344.0
    sc = sc.half().float().clamp_min_(1e-30)
    return ((xg / sc).to(torch.float8_e5m2).float() * sc).view(sh).half()

m = load_submission("experiments/.build/stage26_w4_dn_fusgdn").backbone(dict(weights), dims)
del weights
gc.collect()
torch.cuda.empty_cache()

base_dev = [0, 0, 0.0]
for (name, prompt, cont), rlist in zip(tests, refs):
    if name == "dev" and prompt.size(0) < 32:
        m._release_workspace()
        for j, ref in enumerate(rlist):
            logits = m.decode(cont[:, j - 1]) if j else m.prefill(prompt, prompt.size(1) + cont.size(1))
            ok, _, div, fin = _compare(ref.cuda(), logits, dims.vocab)
            assert fin
            base_dev[0] += len(prompt); base_dev[1] += int((~ok).sum()); base_dev[2] += float(div.sum())

configs = [
    ("fp16", 302.0, lambda x: x),
    ("i8_g16_k", 169.9, lambda x: q_int(x, 8, 16)),
    ("i8_g8_k", 188.7, lambda x: q_int(x, 8, 8)),
    ("i9_per_v", 172.2, lambda x: q_int(x, 9, 128)),
    ("i9_g64_k", 174.6, lambda x: q_int(x, 9, 64)),
    ("i9_g32_k", 179.3, lambda x: q_int(x, 9, 32)),
    ("i10_per_v", 191.1, lambda x: q_int(x, 10, 128)),
    ("i10_g64_k", 193.5, lambda x: q_int(x, 10, 64)),
    ("i12_per_v", 228.8, lambda x: q_int(x, 12, 128)),
    ("fp8_e4m3_g16", 169.9, lambda x: q_fp_e4m3(x, 16)),
    ("fp8_e4m3_g32", 160.4, lambda x: q_fp_e4m3(x, 32)),
]

report = {}
for nm, mb, fn in configs:
    stats = {"dev": list(base_dev), "s32_810": [0, 0, 0.0], "s32_1234": [0, 0, 0.0]}
    for (name, prompt, cont), rlist in zip(tests, refs):
        if prompt.size(0) < 32:
            continue
        m._release_workspace()
        for j, ref in enumerate(rlist):
            if j == 0:
                logits = m.prefill(prompt, prompt.size(1) + cont.size(1))
                if nm != "fp16":
                    m._win_s0_all.copy_(fn(m._win_s0_all.float()))
            else:
                logits = m.decode(cont[:, j - 1])
                if nm != "fp16" and j % 32 == 0:
                    m._win_s0_all.copy_(fn(m._win_s0_all.float()))
            if name != "dev" and j == 0:
                continue
            ok, _, div, fin = _compare(ref.cuda(), logits, dims.vocab)
            assert fin
            st = stats[name]
            st[0] += len(prompt); st[1] += int((~ok).sum()); st[2] += float(div.sum())
    dv, s1, s2 = stats["dev"], stats["s32_810"], stats["s32_1234"]
    dkl, k1, k2 = dv[2]/dv[0], s1[2]/s1[0], s2[2]/s2[0]
    ok_g = (dv[1] <= 24 and dkl <= 0.00174 and s1[1] <= 44 and k1 <= 0.00174)
    print(f"{nm:14s} ({mb:5.1f}MB) {'PASS' if ok_g else 'FAIL'}  "
          f"dev={dkl:.6f}({dv[1]:2d})  810={k1:.6f}({s1[1]:2d})  1234={k2:.6f}({s2[1]:2d})", flush=True)
    report[nm] = {"mb": mb, "dev_kl": dkl, "dev_miss": dv[1], "s810_kl": k1, "s810_miss": s1[1], "s1234_kl": k2, "s1234_miss": s2[1], "pass": ok_g}

Path("experiments/results/s0_nbits_probe.json").write_text(json.dumps(report, indent=2) + "\n")
