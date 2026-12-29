"""Probe B1-only LM head W5g64/W4g64/W6g64 (with rerank25_fast) + QKVZ/QKV W6g64 + __ldcs bandwidth."""
import ctypes
import gc
import json
import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
from gdnbench.weights import load_weights

dims = load_dims()
weights = load_weights()
ref_bb = SlotBackbone(weights, dims, baseline_slots())
dev_b1 = [(p, c) for p, c in load_test_set() if len(p) == 1]
tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
stress_b1 = make_test_set([tokens], [(1, 64, 256), (1, 192, 256), (1, 384, 256), (1, 512, 256)], seed=4201)["batches"]
tests = [("dev", p, c) for p, c in dev_b1] + [
    ("b1_stress", torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
    for b in stress_b1
]
refs = []
for name, prompt, cont in tests:
    steps = cont.T if name == "b1_stress" else cont.T[:-1]
    refs.append(
        [ref_bb.prefill(prompt, prompt.size(1) + cont.size(1)).cpu()]
        + [ref_bb.decode(tok).cpu() for tok in steps]
    )
    ref_bb.cache = None
del ref_bb
gc.collect()
torch.cuda.empty_cache()

path = Path("experiments/.build/compact21")
model = load_submission(str(path)).backbone(dict(weights), dims)
native = vars(sys.modules["backbone"]).copy()
h128 = native["_make_hadamard_128"](model.device)
rerank_lib = load_cuda(["experiments/rerank25_fast.cu"], name="rerank_fast")
rerank_lib.rerank_fast_launch.restype = ctypes.c_int

# Build low-bit LM head reconstructions (exact integer-grid math matching packed W6/W5/W4)
def quant_lm(bits, group):
    limit = (1 << (bits - 1)) - 1
    emb = weights["embed_tokens.weight"]
    N, K = emb.shape
    out = torch.empty((N, K), device="cuda", dtype=torch.bfloat16)
    for i in range(0, N, 4096):
        j = min(i + 4096, N)
        wg = (emb[i:j].float().view(j - i, K // 128, 128) @ h128).view(-1, group)
        sc = native["_refine_scale"](wg, limit).half().float().clamp_min(1e-30)[:, None]
        q = (wg / sc).round().clamp(-limit, limit + 1)
        out[i:j].copy_((q * sc).view(j - i, K).to(torch.bfloat16))
    return out

# Check logical MB saved vs W6g128 (194.683 MB)
# W4g64: 248320*1024*(0.5 + 2/64) = 135.086 MB (save 59.6 MB)
# W5g64: 248320*1024*(0.625 + 2/64) = 166.840 MB (save 27.8 MB)
# W5g128: 248320*1024*(0.625 + 2/128) = 162.867 MB (save 31.8 MB)
# W6g64: 248320*1024*(0.75 + 2/64) = 198.656 MB (cost +4.0 MB)

p25 = json.loads(Path("experiments/results/prefill25_diag.json").read_text())
non_b1_rows = [r for r in p25["w8_margin_3.5"]["rows"] if r["set"] == "dev" and r["batch"] != 1]
op = sum(r["positions"] for r in non_b1_rows)
om = sum(r["misses"] for r in non_b1_rows)
ok_sum = sum(r["kl_sum"] for r in non_b1_rows)

report = {}
for bits, grp, margins in (
    (6, 128, (3.5, 5.5, 7.5)),
    (6, 64, (3.5, 5.5)),
    (5, 128, (3.5, 5.5, 7.5)),
    (5, 64, (5.5, 7.5)),
    (4, 64, (5.5, 7.5, 9.5, 12.0)),
):
    w_rot = quant_lm(bits, grp)
    for mg in margins:
        key = f"lm_w{bits}g{grp}_m{mg:g}"
        stats = {}
        changed_sum = 0
        steps_cnt = 0
        for (sname, prompt, cont), rlist in zip(tests, refs):
            for j, ref in enumerate(rlist):
                if j == 0:
                    logits = model.prefill(prompt, prompt.size(1) + cont.size(1))
                    # Recompute coarse logits with candidate LM head + exact rerank!
                    h_last = None
                else:
                    logits = model.decode(cont[:, j - 1])
                if sname == "b1_stress" and j == 0:
                    continue
                if j > 0:
                    x = model.norm_buf
                    native["_bk_lib"].fwht_1024_copy_launch(ptr(x), ptr(model.lm_x_rot), ctypes.c_int(1), stream())
                    logits_c = F.linear(model.lm_x_rot, w_rot)
                    before = logits_c.clone()
                    rerank_lib.rerank_fast_launch(
                        ptr(x), ptr(model.embed), ptr(model.lm_chunk_max), ptr(logits_c),
                        ctypes.c_int(1), ctypes.c_int(dims.vocab), ctypes.c_float(mg), stream(),
                    )
                    changed_sum += int((logits_c != before).sum())
                    steps_cnt += 1
                    logits = logits_c
                ok, _, div, fin = _compare(ref.cuda(), logits, dims.vocab)
                assert fin
                st = stats.setdefault(sname, [0, 0, 0.0])
                st[0] += len(prompt)
                st[1] += int((~ok).sum())
                st[2] += float(div.sum())
        dp, dm, dk = stats["dev"]
        sp, sm, sk = stats["b1_stress"]
        est_kl = (dk + ok_sum) / (dp + op)
        est_m = dm + om
        avg_chg = changed_sum / max(1, steps_cnt)
        report[key] = {
            "b1_dev": {"pos": dp, "miss": dm, "kl": dk / dp},
            "b1_stress": {"pos": sp, "miss": sm, "kl": sk / sp},
            "est_full_dev": {"pos": dp + op, "miss": est_m, "kl": est_kl},
            "avg_rerank_rows": avg_chg,
        }
        print(f"{key:18s} b1Dev={dk/dp:.6f}({dm})  b1Str={sk/sp:.6f}({sm:2d}/{sp})  "
              f"estAllDev={est_kl:.6f}({est_m})  avgChg={avg_chg:7.1f}", flush=True)
    del w_rot
    torch.cuda.empty_cache()

Path("experiments/results/b1_lm_w45.json").write_text(json.dumps(report, indent=2) + "\n")
