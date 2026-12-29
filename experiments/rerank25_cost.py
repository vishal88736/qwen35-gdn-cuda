"""Measure isolated and end-to-end decode cost of W6 (B1/B2) and W8 (B32/B64) LM rerank margins."""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
from gdnbench import load_dims, load_submission
from gdnbench.cuda import ptr, stream
from gdnbench.weights import load_weights

path = "experiments/.build/compact21"
m = load_submission(path).backbone(load_weights(), load_dims())
lib = sys.modules["backbone"]._bk_lib
d = m.dims
w8_gemm = sys.modules["quant_gemm"].w8a16_g128_gemm
w8a8_gemm = sys.modules["quant_gemm"].w8a8_g128_gemm

report = {"isolated": {}, "e2e_32step": {}}

def bench_rerank(B, T, use_w6, margins, is_1pass):
    g = torch.Generator(device="cuda").manual_seed(899 + B)
    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
    tok = torch.randint(1000, 150000, (B,), device="cuda", generator=g)
    m.prefill(prompt, T + 32)
    m.decode(tok)
    x = m.norm_buf.clone()
    logits_base = m.decode_logits_buf.clone()
    work = torch.empty_like(logits_base)
    tag = f"B{B}_{'w6' if use_w6 else 'w8'}"
    for mg in margins:
        key = f"{tag}_m{mg:g}"
        samples = []
        changed = 0
        overflow = 0
        for it in range(10):
            work.copy_(logits_base)
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            if is_1pass:
                err = lib.lm_rerank_bf16_1pass_launch(
                    ptr(x), ptr(m.embed), ptr(m.lm_chunk_max), ptr(m.lm_chunk_cnt),
                    ptr(m.lm_cands), ptr(work), ctypes.c_int(B), ctypes.c_int(d.vocab),
                    ctypes.c_float(mg), stream(),
                )
            else:
                err = lib.lm_rerank_bf16_launch(
                    ptr(x), ptr(m.embed), ptr(m.lm_chunk_max), ptr(work),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(mg), stream(),
                )
            assert err == 0
            b.record()
            b.synchronize()
            if it == 0:
                changed = int((work != logits_base).sum())
                if is_1pass:
                    overflow = int((m.lm_chunk_cnt < 0).sum())
            if it >= 2:
                samples.append(a.elapsed_time(b))
        report["isolated"][key] = {"ms": samples, "median": median(samples),
                                   "changed_logits": changed, "overflow_chunks": overflow}
        print(f"ISO {key:14s} med={median(samples):.4f} ms  changed={changed:6d}  overflow={overflow:4d}", flush=True)
    m._release_workspace()
    torch.cuda.empty_cache()

bench_rerank(1, 512, True, (3.5, 5.5, 6.5, 7.5), False)
bench_rerank(2, 512, True, (3.5, 5.5, 7.5), False)
bench_rerank(32, 256, False, (1.0, 2.0, 2.5, 3.5), True)
bench_rerank(64, 1024, False, (1.0, 2.0, 2.5, 3.5), True)

# Also run paired 32-step e2e timing for (3.5, 1.0) vs (5.5, 2.5) vs (7.5, 3.5)
src = Path(path, "backbone.py").read_text()
src = src[src.index("class Backbone:"):]
src = src.replace("lm_margin = 3.5", "lm_margin = self.w6_margin")
src = src.replace("lm_margin = 1.0", "lm_margin = self.w8_margin")
ns = vars(sys.modules["backbone"]).copy()
exec(src, ns)
m.__class__ = ns["Backbone"]

for B, T, pairs in (
    (1, 512, [(3.5, 1.0), (5.5, 2.5), (7.5, 3.5)]),
    (32, 256, [(3.5, 1.0), (5.5, 2.5), (7.5, 3.5)]),
    (64, 1024, [(3.5, 1.0), (5.5, 2.5), (7.5, 3.5)]),
):
    res = {f"{w6:g}_{w8:g}": [] for w6, w8 in pairs}
    for it in range(8):
        g = torch.Generator(device="cuda").manual_seed(900 + B + it)
        prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
        ids = torch.randint(1000, 150000, (32, B), device="cuda", generator=g).unbind()
        order = pairs if it % 2 else list(reversed(pairs))
        for w6, w8 in order:
            m._release_workspace()
            m.w6_margin = w6
            m.w8_margin = w8
            m.prefill(prompt, T + 32)
            m.decode(ids[0])
            m.decode(ids[1])
            m.prefill(prompt, T + 32)
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            a.record()
            for tok in ids:
                logits = m.decode(tok)
            b.record()
            b.synchronize()
            assert torch.isfinite(logits).all()
            if it >= 2:
                res[f"{w6:g}_{w8:g}"].append(a.elapsed_time(b))
    report["e2e_32step"][f"B{B}_T{T}"] = res
    print(f"E2E B{B}_T{T}", {k: round(median(v), 3) for k, v in res.items()}, flush=True)
    m._release_workspace()
    torch.cuda.empty_cache()

Path("experiments/results/rerank25_cost.json").write_text(json.dumps(report, indent=2) + "\n")
