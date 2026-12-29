"""Verify and benchmark rerank25_fast.cu vs original rerank kernels across B1, B2, B32 (W8 & W6), B64."""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
from experiments.head24_kernel import launch as w6_launch
from gdnbench import load_dims, load_submission
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.weights import load_weights

path = "experiments/.build/compact21"
m = load_submission(path).backbone(load_weights(), load_dims())
lib = sys.modules["backbone"]._bk_lib
fast_lib = load_cuda(["experiments/rerank25_fast.cu"], name="rerank_fast", extra_flags=("--ptxas-options=-v",))
fast_lib.rerank_fast_launch.restype = ctypes.c_int
d = m.dims
report = {"isolated": {}, "e2e_32step": {}}

def bench_case(B, T, use_w6, margins, orig_1pass):
    g = torch.Generator(device="cuda").manual_seed(899 + B)
    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
    tok = torch.randint(1000, 150000, (B,), device="cuda", generator=g)
    m.prefill(prompt, T + 32)
    m.decode(tok)
    x = m.norm_buf.clone()
    logits_base = torch.empty_like(m.decode_logits_buf)
    if use_w6:
        lib.fwht_1024_copy_launch(ptr(x), ptr(m.lm_x_rot), ctypes.c_int(B), stream())
        if B <= 2:
            lib.w6a16_g128_lm_gemv_launch(
                ptr(m.lm_x_rot), ptr(m.lm_w6_lo4), ptr(m.lm_w6_hi2), ptr(m.lm_w6_sc),
                ptr(logits_base), ctypes.c_int(B), ctypes.c_int(d.vocab), stream(),
            )
        else:
            w6_launch(m.lm_x_rot, m.lm_w6_lo4, m.lm_w6_hi2, m.lm_w6_sc, logits_base)
    else:
        logits_base.copy_(m.decode_logits_buf)
    w_orig = torch.empty_like(logits_base)
    w_fast = torch.empty_like(logits_base)
    # Use a small fresh check against exact BF16 dot for candidates >= global_max - margin
    exact = torch.nn.functional.linear(x, m.embed)
    tag = f"B{B}_{'w6' if use_w6 else 'w8'}"
    for mg in margins:
        key = f"{tag}_m{mg:g}"
        # Correctness check
        w_orig.copy_(logits_base)
        w_fast.copy_(logits_base)
        if orig_1pass:
            err = lib.lm_rerank_bf16_1pass_launch(
                ptr(x), ptr(m.embed), ptr(m.lm_chunk_max), ptr(m.lm_chunk_cnt),
                ptr(m.lm_cands), ptr(w_orig), ctypes.c_int(B), ctypes.c_int(d.vocab),
                ctypes.c_float(mg), stream(),
            )
        else:
            err = lib.lm_rerank_bf16_launch(
                ptr(x), ptr(m.embed), ptr(m.lm_chunk_max), ptr(w_orig),
                ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(mg), stream(),
            )
        assert err == 0
        err = fast_lib.rerank_fast_launch(
            ptr(x), ptr(m.embed), ptr(m.lm_chunk_max), ptr(w_fast),
            ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(mg), stream(),
        )
        assert err == 0
        # Verify exact match on every rescored entry (allow tiny BF16 reduction ULP)
        gmax = logits_base.float().amax(-1, keepdim=True)
        mask = logits_base.float() >= (gmax - mg)
        diff_orig = (w_fast[mask].float() - w_orig[mask].float()).abs().max().item() if mask.any() else 0.0
        diff_exact = (w_fast[mask].float() - exact[mask].float()).abs().max().item() if mask.any() else 0.0
        changed = int((w_fast != logits_base).sum())
        assert diff_orig <= 0.125, f"{key} mismatch vs orig: {diff_orig}"
        assert (w_fast.argmax(-1) == w_orig.argmax(-1)).all(), f"{key} argmax mismatch"

        s_orig, s_fast = [], []
        for it in range(10):
            for mode in (("orig", "fast") if it % 2 else ("fast", "orig")):
                buf = w_orig if mode == "orig" else w_fast
                buf.copy_(logits_base)
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                if mode == "orig":
                    if orig_1pass:
                        lib.lm_rerank_bf16_1pass_launch(
                            ptr(x), ptr(m.embed), ptr(m.lm_chunk_max), ptr(m.lm_chunk_cnt),
                            ptr(m.lm_cands), ptr(buf), ctypes.c_int(B), ctypes.c_int(d.vocab),
                            ctypes.c_float(mg), stream(),
                        )
                    else:
                        lib.lm_rerank_bf16_launch(
                            ptr(x), ptr(m.embed), ptr(m.lm_chunk_max), ptr(buf),
                            ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(mg), stream(),
                        )
                else:
                    fast_lib.rerank_fast_launch(
                        ptr(x), ptr(m.embed), ptr(m.lm_chunk_max), ptr(buf),
                        ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(mg), stream(),
                    )
                b.record()
                b.synchronize()
                if it >= 2:
                    (s_orig if mode == "orig" else s_fast).append(a.elapsed_time(b))
        report["isolated"][key] = {
            "orig_ms": s_orig, "fast_ms": s_fast,
            "orig_med": median(s_orig), "fast_med": median(s_fast),
            "changed": changed, "max_diff_orig": diff_orig, "max_diff_exact": diff_exact,
        }
        print(f"ISO {key:14s} orig={median(s_orig):.4f} ms  fast={median(s_fast):.4f} ms  "
              f"changed={changed:6d}  maxDiffOrig={diff_orig:.4f} maxDiffExact={diff_exact:.4f}", flush=True)
    del exact
    m._release_workspace()
    torch.cuda.empty_cache()

bench_case(1, 512, True, (3.5, 5.5, 6.5, 7.5), False)
bench_case(2, 512, True, (3.5, 5.5, 7.5), False)
bench_case(32, 256, False, (1.0, 2.0, 2.5, 3.5), True)
bench_case(32, 256, True, (3.5, 5.5, 6.0), True)
bench_case(64, 1024, False, (1.0, 2.0, 2.5, 3.5), True)

# Paired 32-step e2e timing with fast rerank kernel!
src = Path(path, "backbone.py").read_text()
src = src[src.index("class Backbone:"):]
src = src.replace("lm_margin = 3.5", "lm_margin = self.w6_margin")
src = src.replace("lm_margin = 1.0", "lm_margin = self.w8_margin")
pref, dec = src.split("    def _decode_step_body(", 1)
dec = dec.replace(
    """        if B >= 8:
            _check(
                _bk_lib.lm_rerank_bf16_1pass_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_chunk_cnt),
                    ptr(self.lm_cands), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_1pass_launch",
            )
        else:
            _check(
                _bk_lib.lm_rerank_bf16_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.decode_logits_buf),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_launch",
            )""",
    """        if self.use_fast_rerank:
            _check(
                self.fast_rerank.rerank_fast_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.decode_logits_buf),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "rerank_fast_launch",
            )
        elif B >= 8:
            _check(
                _bk_lib.lm_rerank_bf16_1pass_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_chunk_cnt),
                    ptr(self.lm_cands), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_1pass_launch",
            )
        else:
            _check(
                _bk_lib.lm_rerank_bf16_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.decode_logits_buf),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_launch",
            )""",
)
ns = vars(sys.modules["backbone"]).copy()
exec(pref + "    def _decode_step_body(" + dec, ns)
m.__class__ = ns["Backbone"]
m.fast_rerank = fast_lib

for B, T, configs in (
    (1, 512, [("orig_3.5_1", False, 3.5, 1.0), ("fast_3.5_1", True, 3.5, 1.0),
              ("fast_5.5_2.5", True, 5.5, 2.5), ("fast_7.5_3.5", True, 7.5, 3.5)]),
    (32, 256, [("orig_3.5_1", False, 3.5, 1.0), ("fast_3.5_1", True, 3.5, 1.0),
               ("fast_5.5_2.5", True, 5.5, 2.5), ("fast_7.5_3.5", True, 7.5, 3.5)]),
    (64, 1024, [("orig_3.5_1", False, 3.5, 1.0), ("fast_3.5_1", True, 3.5, 1.0),
                ("fast_5.5_2.5", True, 5.5, 2.5), ("fast_7.5_3.5", True, 7.5, 3.5)]),
):
    res = {k: [] for k, *_ in configs}
    for it in range(8):
        g = torch.Generator(device="cuda").manual_seed(950 + B + it)
        prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
        ids = torch.randint(1000, 150000, (32, B), device="cuda", generator=g).unbind()
        order = configs if it % 2 else list(reversed(configs))
        for k, fast, w6, w8 in order:
            m._release_workspace()
            m.use_fast_rerank = fast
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
                res[k].append(a.elapsed_time(b))
    report["e2e_32step"][f"B{B}_T{T}"] = res
    print(f"E2E B{B}_T{T}", {k: round(median(v), 3) for k, v in res.items()}, flush=True)
    m._release_workspace()
    torch.cuda.empty_cache()

Path("experiments/results/rerank25_fast.json").write_text(json.dumps(report, indent=2) + "\n")
