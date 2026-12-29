"""Quick accuracy probe: quantize win32 S0 (B>=32) to symmetric INT8 (per-v, per-k, g32, g16)
or FP8 E4M3 (per-v) at prefill and every 32-step flush on dev (1712) + b32_stress (3072)."""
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

tests = [("dev", p, c) for p, c in load_test_set()]
tests.append(("b32_stress", torch.tensor(b32_case["prompt"], device="cuda"), torch.tensor(b32_case["continuation"], device="cuda")))
# Only need B>=32 batches to measure win32 S0 impact (combine unchanged B<32 from baseline!)
refs = []
for name, prompt, cont in tests:
    steps = cont.T if name != "dev" else cont.T[:-1]
    refs.append([ref_bb.prefill(prompt, prompt.size(1) + cont.size(1)).cpu()] + [ref_bb.decode(t).cpu() for t in steps])
    ref_bb.cache = None
del ref_bb
gc.collect()
torch.cuda.empty_cache()

def q_s0(s: torch.Tensor, mode: str) -> torch.Tensor:
    # s: [n_gdn, B, H, D, D] fp16
    x = s.float()
    if mode == "fp16":
        return s
    if mode == "i8_per_v":
        sc = x.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / 127.0
        sc = sc.half().float().clamp_min_(1e-30)
        return ((x / sc).round().clamp(-127, 127) * sc).half()
    if mode == "i8_per_k":
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12) / 127.0
        sc = sc.half().float().clamp_min_(1e-30)
        return ((x / sc).round().clamp(-127, 127) * sc).half()
    if mode == "i8_g32_k":
        sh = x.shape
        xg = x.view(*sh[:-2], 4, 32, sh[-1])
        sc = xg.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / 127.0
        sc = sc.half().float().clamp_min_(1e-30)
        return ((xg / sc).round().clamp(-127, 127) * sc).view(sh).half()
    if mode == "i8_g64_k":
        sh = x.shape
        xg = x.view(*sh[:-2], 2, 64, sh[-1])
        sc = xg.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / 127.0
        sc = sc.half().float().clamp_min_(1e-30)
        return ((xg / sc).round().clamp(-127, 127) * sc).view(sh).half()
    if mode == "i8_g32_v":
        sh = x.shape
        xg = x.view(*sh[:-1], 4, 32)
        sc = xg.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12) / 127.0
        sc = sc.half().float().clamp_min_(1e-30)
        return ((xg / sc).round().clamp(-127, 127) * sc).view(sh).half()
    if mode == "i8_g64_v":
        sh = x.shape
        xg = x.view(*sh[:-1], 2, 64)
        sc = xg.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12) / 127.0
        sc = sc.half().float().clamp_min_(1e-30)
        return ((xg / sc).round().clamp(-127, 127) * sc).view(sh).half()
    if mode == "i8_per_h":
        sc = x.abs().amax(dim=(-2, -1), keepdim=True).clamp_min_(1e-12) / 127.0
        sc = sc.half().float().clamp_min_(1e-30)
        return ((x / sc).round().clamp(-127, 127) * sc).half()
    if mode == "fp8_per_v":
        sc = x.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / 448.0
        sc = sc.half().float().clamp_min_(1e-30)
        q = (x / sc).to(torch.float8_e4m3fn)
        return (q.float() * sc).half()
    raise ValueError(mode)

m = load_submission("experiments/.build/stage26_w4_dn_fusgdn").backbone(dict(weights), dims)
del weights
gc.collect()
torch.cuda.empty_cache()

# Measure non-B32 dev rows once
base_dev = [0, 0, 0.0]
for (name, prompt, cont), rlist in zip(tests, refs):
    if name == "dev" and prompt.size(0) < 32:
        m._release_workspace()
        for j, ref in enumerate(rlist):
            logits = m.decode(cont[:, j - 1]) if j else m.prefill(prompt, prompt.size(1) + cont.size(1))
            ok, _, div, fin = _compare(ref.cuda(), logits, dims.vocab)
            assert fin
            base_dev[0] += len(prompt); base_dev[1] += int((~ok).sum()); base_dev[2] += float(div.sum())

print(f"B<32 dev fixed: pos={base_dev[0]} miss={base_dev[1]} kl_sum={base_dev[2]:.6f}", flush=True)

modes = ["fp16", "i8_per_h", "i8_per_v", "i8_per_k", "i8_g64_k", "i8_g32_k", "i8_g64_v", "i8_g32_v", "fp8_per_v"]
report = {}
for mode in modes:
    dv = list(base_dev)
    s32 = [0, 0, 0.0]
    for (name, prompt, cont), rlist in zip(tests, refs):
        if prompt.size(0) < 32:
            continue
        m._release_workspace()
        for j, ref in enumerate(rlist):
            if j == 0:
                logits = m.prefill(prompt, prompt.size(1) + cont.size(1))
                # Quantize S0 right after prefill (before decode starts)
                m._win_s0_all.copy_(q_s0(m._win_s0_all, mode))
            else:
                logits = m.decode(cont[:, j - 1])
                # After every 32nd decode step (win_pos wrapped back to 0), re-quantize flushed S0!
                if j % 32 == 0:
                    m._win_s0_all.copy_(q_s0(m._win_s0_all, mode))
            if name == "b32_stress" and j == 0:
                continue
            ok, _, div, fin = _compare(ref.cuda(), logits, dims.vocab)
            assert fin
            st = dv if name == "dev" else s32
            st[0] += len(prompt); st[1] += int((~ok).sum()); st[2] += float(div.sum())
    dkl, skl = dv[2] / dv[0], s32[2] / s32[0]
    ok_g = (dv[1] <= 24 and dkl <= 0.00174 and s32[1] <= 44 and skl <= 0.00174)
    print(f"{mode:12s} {'PASS' if ok_g else 'FAIL'}  dev={dkl:.6f}({dv[1]:2d}/24)  s32={skl:.6f}({s32[1]:2d}/44)", flush=True)
    report[mode] = {"dev_kl": dkl, "dev_miss": dv[1], "s32_kl": skl, "s32_miss": s32[1], "pass": ok_g}

Path("experiments/results/s0_i8_probe.json").write_text(json.dumps(report, indent=2) + "\n")
