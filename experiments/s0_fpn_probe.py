"""Probe scale-free truncated FP16 (E5M3=9b, E5M4=10b, E5M5=11b, E5M6=12b) and E4M5=10b
on heavy-tailed win32 S0 (max=12.05, p99.9=0.345) across dev, s32_810, and unseen s32_1234!"""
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

def q_fp_trunc_rn(s_h: torch.Tensor, drop_bits: int) -> torch.Tensor:
    # Exact IEEE round-to-nearest-even-ish truncation of FP16 mantissa (drop bottom drop_bits bits)
    # Operates directly on uint16 bit pattern (zero scales, zero amax!).
    u = s_h.view(torch.int16).to(torch.int32) & 0xFFFF
    round_bias = 1 << (drop_bits - 1)
    # Clamp exponent so rounding never turns finite max (0x7BFF) into Inf (0x7C00)
    sign = u & 0x8000
    mag = u & 0x7FFF
    rmag = (mag + round_bias) & (~((1 << drop_bits) - 1))
    rmag = torch.clamp(rmag, max=0x7C00 - (1 << drop_bits))
    out = (sign | rmag).to(torch.int16).view(torch.float16)
    return out

def q_e4m5(s_h: torch.Tensor) -> torch.Tensor:
    # E4M5 = 1 sign + 4 exp (exp range [-7..+8], i.e. 0.0078..512? No, bias 11 -> max 31.75, min subnorm ~1.5e-5!)
    # Simply scale by 2^4=16 (or bias shift: clamp mag >= 2^-10) -> drop 5 mantissa bits!
    # Wait: even simpler, E4M5 has exp in [-10..4] (max 31.75) vs max |S0|=14.17!
    x = s_h.float()
    ax = x.abs().clamp(max=31.0)
    # Flush very tiny values below E4M5 min normal (2^-10 = 9.76e-4) to subnorm/zero, else round to 5 mantissa bits
    exp = torch.floor(torch.log2(ax.clamp_min(2.0 ** -10)))
    step = torch.exp2(exp - 5.0)
    yq = torch.round(x.clamp(-31.0, 31.0) / step) * step
    return yq.half()

def q_e4m4(s_h: torch.Tensor) -> torch.Tensor:
    x = s_h.float()
    ax = x.abs().clamp(max=31.0)
    exp = torch.floor(torch.log2(ax.clamp_min(2.0 ** -10)))
    step = torch.exp2(exp - 4.0)
    return (torch.round(x.clamp(-31.0, 31.0) / step) * step).half()

def q_e4m4_sc(s_h: torch.Tensor) -> torch.Tensor:
    # E4M4 with per-v_col power-of-2 / fp16 scale? No, test E4M3-style per-(g64,k) scale with 4 mantissa bits!
    sh = s_h.shape
    xg = s_h.float().view(*sh[:-2], 2, 64, sh[-1])
    sc = (xg.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / 15.0)
    y = xg / sc
    ay = y.abs()
    exp = torch.floor(torch.log2(ay.clamp_min(2.0 ** -11)))
    step = torch.exp2(exp - 4.0)
    return (torch.round(y / step) * step * sc).view(sh).half()

def q_int(s_h: torch.Tensor, bits: int, gk: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    sh = s_h.shape
    xg = s_h.float().view(*sh[:-2], 128 // gk, gk, sh[-1])
    sc = (xg.abs().amax(dim=-2, keepdim=True).clamp_min_(1e-12) / float(qmax)).half().float().clamp_min_(1e-30)
    return ((xg / sc).round().clamp(-qmax, qmax) * sc).view(sh).half()

def q_fp8_trunc_e5m2(s_h: torch.Tensor) -> torch.Tensor:
    return q_fp_trunc_rn(s_h, 8)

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
    ("fp8_e5m2", 151.0, lambda x: q_fp8_trunc_e5m2(x)),
    ("fp9_e5m3", 169.9, lambda x: q_fp_trunc_rn(x, 7)),
    ("fp9_e4m4", 169.9, lambda x: q_e4m4(x)),
    ("fp10_e5m4", 188.7, lambda x: q_fp_trunc_rn(x, 6)),
    ("fp10_e4m5", 188.7, lambda x: q_e4m5(x)),
    ("fp11_e5m5", 207.6, lambda x: q_fp_trunc_rn(x, 5)),
    ("fp12_e5m6", 226.5, lambda x: q_fp_trunc_rn(x, 4)),
    ("fp9_e4m4_g64", 174.6, lambda x: q_e4m4_sc(x)),
    ("i10_g32_k", 198.2, lambda x: q_int(x, 10, 32)),
    ("i11_g64_k", 212.3, lambda x: q_int(x, 11, 64)),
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
                    for l in range(18): m._win_s0_all[l].copy_(fn(m._win_s0_all[l]))
            else:
                logits = m.decode(cont[:, j - 1])
                if nm != "fp16" and j % 32 == 0:
                    for l in range(18): m._win_s0_all[l].copy_(fn(m._win_s0_all[l]))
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

Path("experiments/results/s0_fpn_probe.json").write_text(json.dumps(report, indent=2) + "\n")
