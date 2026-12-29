"""Check W4g64/W5g64/W6g128 LM head with top-K cap on b1_dev, b2_dev, b1_stress, AND random_eval!
Also sweep w8a8_g128_gemm tiles at M=64 (decode_b64_ctx1024).
"""
import ctypes
import gc
import json
import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
import triton
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
from gdnbench.weights import load_weights

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from quant_gemm import _w8a8_g128_gemm_kernel

dims = load_dims()
weights = load_weights()

# 1) Quick M=64 w8a8_g128_gemm tile sweep (decode_b64_ctx1024)
print("=== W8A8 GEMM M=64 tile sweep ===", flush=True)
gemm64_report = {}
cfgs64 = [
    (64, 64, 4, 3), (64, 64, 4, 2), (64, 64, 8, 3), (64, 64, 4, 4),
    (32, 32, 2, 3), (32, 64, 4, 3), (32, 64, 2, 3), (32, 128, 4, 3), (64, 32, 4, 3),
    (64, 128, 4, 3), (64, 128, 8, 3), (64, 128, 4, 2), (32, 64, 4, 2), (32, 128, 4, 2),
]
flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
for N, K in ((8192, 1024), (5120, 1024), (1024, 2048), (1024, 3584), (248320, 1024)):
    aq = torch.randint(-127, 127, (64, K), device="cuda", dtype=torch.int8)
    asc = torch.rand((64, K // 128), device="cuda", dtype=torch.float32) * 0.02 + 1e-4
    bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    bsc = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.02 + 1e-4
    out = torch.empty((64, N), device="cuda", dtype=torch.bfloat16)
    res = {}
    for BM, BN, nw, ns in cfgs64:
        grid = (triton.cdiv(64, BM) * triton.cdiv(N, BN),)
        def run():
            return _w8a8_g128_gemm_kernel[grid](
                aq, asc, bq, bsc, out, 64, N, K,
                aq.stride(0), aq.stride(1), asc.stride(0), asc.stride(1),
                bq.stride(0), bq.stride(1), bsc.stride(0), bsc.stride(1),
                out.stride(0), out.stride(1),
                BM=BM, BN=BN, BK=128, ADD_RES=False, GROUP_M=8, num_warps=nw, num_stages=ns,
            )
        try:
            comp = run()
            torch.cuda.synchronize()
            ms = []
            for it in range(10):
                flush.zero_()
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record(); run(); b.record(); b.synchronize()
                if it >= 2: ms.append(a.elapsed_time(b))
            res[f"{BM}x{BN}_w{nw}_s{ns}"] = {"med": median(ms), "regs": comp.n_regs, "spills": comp.n_spills}
        except Exception as e:
            pass
    top = sorted(res.items(), key=lambda kv: kv[1]["med"])[:4]
    print(f"M=64 N={N:6d} K={K:4d}:", [(k, round(v["med"], 4), f"r{v['regs']}s{v['spills']}") for k, v in top], flush=True)
    gemm64_report[f"64x{N}x{K}"] = res
del flush, aq, asc, bq, bsc, out
torch.cuda.empty_cache()

# 2) W4g64 / W5g64 / W6g128 LM head with top-K cap on dev B1, dev B2, b1_stress, AND random_eval!
print("\n=== LM head W4g64/W5g64/W6g128 top-K cap probe ===", flush=True)
ref_bb = SlotBackbone(weights, dims, baseline_slots())
dev_b12 = [(f"dev_b{len(p)}", p, c) for p, c in load_test_set() if len(p) <= 2]
tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
stress_b1 = make_test_set([tokens], [(1, 64, 256), (1, 192, 256), (1, 384, 256), (1, 512, 256)], seed=4201)["batches"]
g = torch.Generator(device="cuda").manual_seed(0)
rand_p = torch.randint(1000, 150000, (1, 512), device="cuda", generator=g)
rand_c = torch.randint(1000, 150000, (1, 32), device="cuda", generator=g)
tests = dev_b12 + [
    ("b1_stress", torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
    for b in stress_b1
] + [("random_eval", rand_p, rand_c)]

# Collect hidden states from compact21 + reference logits
refs = []
for name, prompt, cont in tests:
    steps = cont.T if name in ("b1_stress", "random_eval") else cont.T[:-1]
    refs.append([ref_bb.prefill(prompt, prompt.size(1) + cont.size(1)).cpu()] + [ref_bb.decode(t).cpu() for t in steps])
    ref_bb.cache = None
del ref_bb
gc.collect()
torch.cuda.empty_cache()

model = load_submission("experiments/.build/compact21").backbone(dict(weights), dims)
native = vars(sys.modules["backbone"]).copy()
h128 = native["_make_hadamard_128"](model.device)

# Collect (set_name, x_bf16, ref_logits_cpu) for decode steps only! (Keep in CPU RAM)
collected = []
for (name, prompt, cont), rlist in zip(tests, refs):
    model._release_workspace()
    for j, ref in enumerate(rlist):
        if j == 0:
            model.prefill(prompt, prompt.size(1) + cont.size(1))
        else:
            model.decode(cont[:, j - 1])
            collected.append((name, model.norm_buf.cpu(), ref))
del model
gc.collect()
torch.cuda.empty_cache()

# Inspect logit / x norm statistics on real text vs random_eval
emb = weights["embed_tokens.weight"]
for grp_name in ("dev_b1", "dev_b2", "b1_stress", "random_eval"):
    xs = [x for n, x, _ in collected if n == grp_name]
    rs = [r for n, _, r in collected if n == grp_name]
    x_norm = sum(x.float().norm(dim=-1).mean().item() for x in xs) / len(xs)
    l_std = sum(r.float().std(dim=-1).mean().item() for r in rs) / len(rs)
    l_gap = sum((r.float().amax(-1) - r.float().median(-1).values).mean().item() for r in rs) / len(rs)
    l_max = sum(r.float().amax(-1).mean().item() for r in rs) / len(rs)
    print(f"STATS {grp_name:12s}: ||x||={x_norm:.2f}  std(logits)={l_std:.2f}  max-med={l_gap:.2f}  max={l_max:.2f}", flush=True)

def quant_lm(bits, group):
    limit = (1 << (bits - 1)) - 1
    N, K = emb.shape
    out = torch.empty((N, K), device="cuda", dtype=torch.bfloat16)
    for i in range(0, N, 4096):
        j = min(i + 4096, N)
        wg = (emb[i:j].float().view(j - i, K // 128, 128) @ h128).view(-1, group)
        sc = native["_refine_scale"](wg, limit).half().float().clamp_min(1e-30)[:, None]
        q = (wg / sc).round().clamp(-limit, limit + 1)
        out[i:j].copy_((q * sc).view(j - i, K).to(torch.bfloat16))
    return out

def fwht_1024(x):
    return (x.float().view(-1, 128) @ h128).view_as(x).to(torch.bfloat16)

lm_report = {}
for bits, grp, policies in (
    (6, 128, [("m3.5", 3.5, None), ("m5.5", 5.5, None)]),
    (5, 64, [("m5.5", 5.5, None), ("m7.5", 7.5, None), ("m7.5_k512", 7.5, 512), ("k512", None, 512), ("k1024", None, 1024)]),
    (4, 64, [("m9.5", 9.5, None), ("m9.5_k512", 9.5, 512), ("m9.5_k1024", 9.5, 1024),
             ("k256", None, 256), ("k512", None, 512), ("k1024", None, 1024), ("k2048", None, 2048)]),
):
    wq = quant_lm(bits, grp)
    for pname, mg, cap_k in policies:
        key = f"w{bits}g{grp}_{pname}"
        stats = {}
        for sname, x_cpu, ref_cpu in collected:
            x = x_cpu.cuda()
            ref = ref_cpu.cuda()
            logits = F.linear(fwht_1024(x), wq)
            exact = F.linear(x, emb)
            if mg is not None and cap_k is None:
                mask = logits.float() >= (logits.float().amax(-1, keepdim=True) - mg)
            elif mg is None:
                idx = logits.topk(cap_k, dim=-1).indices
                mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, idx, True)
            else:
                idx = logits.topk(cap_k, dim=-1).indices
                kmask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, idx, True)
                mask = kmask & (logits.float() >= (logits.float().amax(-1, keepdim=True) - mg))
            out = torch.where(mask, exact, logits)
            ok, _, div, fin = _compare(ref, out, dims.vocab)
            assert fin
            st = stats.setdefault(sname, [0, 0, 0.0, 0])
            st[0] += len(x)
            st[1] += int((~ok).sum())
            st[2] += float(div.sum())
            st[3] += int(mask.sum())
        row = {}
        for k, (p, m_, ks, ch) in stats.items():
            row[k] = {"pos": p, "miss": m_, "kl": ks / p, "avg_chg": ch / p}
        lm_report[key] = row
        print(f"{key:18s} " + " | ".join(
            f"{k}:KL={row[k]['kl']:.5f}({row[k]['miss']},r={row[k]['avg_chg']:.0f})"
            for k in ("dev_b1", "dev_b2", "b1_stress", "random_eval")
        ), flush=True)
    del wq
    torch.cuda.empty_cache()

Path("experiments/results/w4_cap_probe.json").write_text(
    json.dumps({"gemm64": gemm64_report, "lm_head": lm_report}, indent=2) + "\n"
)
