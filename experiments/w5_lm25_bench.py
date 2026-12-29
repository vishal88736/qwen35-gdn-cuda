"""Verify and benchmark packed W5g64 & W4g64 LM heads + histogram-capped exact BF16 reranker."""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
from gdnbench import load_dims, load_submission
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.e2e_bench import load_test_set
from gdnbench.weights import load_weights

dims = load_dims()
weights = load_weights()
model = load_submission("experiments/.build/compact21").backbone(dict(weights), dims)
native = vars(sys.modules["backbone"]).copy()
h128 = native["_make_hadamard_128"](model.device)

w5_lib = load_cuda(["experiments/w5_lm25.cu"], name="w5_lm25", extra_flags=("--ptxas-options=-v",), verbose=False)
w5_lib.w5g64_lm_gemv_launch.restype = ctypes.c_int
w5_lib.rerank_hist_cap_launch.restype = ctypes.c_int
w4_lib = load_cuda(["experiments/w4_lm25.cu"], name="w4_lm25")
w4_lib.w4g64_lm_gemv_launch.restype = ctypes.c_int
rr_lib = load_cuda(["experiments/rerank25_fast.cu"], name="rerank_fast")
rr_lib.rerank_fast_launch.restype = ctypes.c_int

emb = weights["embed_tokens.weight"]
def pack_w5g64(w):
    N, K = w.shape
    lo4 = torch.empty((N, K // 2), device="cuda", dtype=torch.uint8)
    hi1 = torch.empty((N, K // 8), device="cuda", dtype=torch.uint8)
    sc = torch.empty((N, K // 64), device="cuda", dtype=torch.float16)
    for i in range(0, N, 4096):
        j = min(i + 4096, N)
        wg = (w[i:j].float().view(j - i, K // 128, 128) @ h128).view(-1, 64)
        s_h = native["_refine_scale"](wg, 15).half()
        s_f = s_h.float().clamp_min(1e-30)[:, None]
        u = ((wg / s_f).round().clamp(-15.0, 16.0).to(torch.int16) + 15).view(j - i, K).to(torch.uint8)
        lo4[i:j] = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
        hb = (u >> 4) & 1
        hi_v = hb[:, 0::8]
        for bit in range(1, 8):
            hi_v = hi_v | (hb[:, bit::8] << bit)
        hi1[i:j] = hi_v
        sc[i:j] = s_h.view(j - i, K // 64)
    return lo4, hi1, sc

def pack_w4g64(w):
    N, K = w.shape
    q4 = torch.empty((N, K // 2), device="cuda", dtype=torch.uint8)
    sc = torch.empty((N, K // 64), device="cuda", dtype=torch.float16)
    for i in range(0, N, 4096):
        j = min(i + 4096, N)
        wg = (w[i:j].float().view(j - i, K // 128, 128) @ h128).view(-1, 64)
        s_h = native["_refine_scale"](wg, 7).half()
        s_f = s_h.float().clamp_min(1e-30)[:, None]
        u = ((wg / s_f).round().clamp(-7.0, 8.0).to(torch.int16) + 7).view(j - i, K).to(torch.uint8)
        q4[i:j] = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
        sc[i:j] = s_h.view(j - i, K // 64)
    return q4, sc

w5_lo, w5_hi, w5_sc = pack_w5g64(emb)
w4_q4, w4_sc = pack_w4g64(emb)
del weights
torch.cuda.empty_cache()

# Verify W5g64 kernel on 1024 rows
x = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16) * 0.3
xr = torch.empty_like(x)
native["_bk_lib"].fwht_1024_copy_launch(ptr(x), ptr(xr), 2, stream())
o_k = torch.empty(2, 1024, device="cuda", dtype=torch.bfloat16)
assert w5_lib.w5g64_lm_gemv_launch(ptr(xr), ptr(w5_lo), ptr(w5_hi), ptr(w5_sc), ptr(o_k), 2, 1024, stream()) == 0
u0 = torch.empty(1024, 1024, device="cuda", dtype=torch.uint8)
u0[:, 0::2] = w5_lo[:1024] & 0x0F
u0[:, 1::2] = w5_lo[:1024] >> 4
for bit in range(8):
    u0[:, bit::8] |= ((w5_hi[:1024] >> bit) & 1) << 4
dec = (u0.view(1024, 16, 64).float() - 15.0) * w5_sc[:1024].float()[:, :, None]
exp = xr.float() @ dec.view(1024, 1024).T
torch.testing.assert_close(o_k.float(), exp, rtol=0.008, atol=0.002)
print("W5g64 kernel verified!", flush=True)

# Timing on BOTH real text and random_eval!
hist = torch.zeros(2, 256, device="cuda", dtype=torch.int32)
g_cnt = torch.zeros(2, device="cuda", dtype=torch.int32)
out_v = torch.empty(1, dims.vocab, device="cuda", dtype=torch.bfloat16)
real_p, real_c = [(p, c) for p, c in load_test_set() if len(p) == 1 and p.size(1) == 512][0]
g = torch.Generator(device="cuda").manual_seed(0)
rand_p = torch.randint(1000, 150000, (1, 512), device="cuda", generator=g)
rand_c = torch.randint(1000, 150000, (1, 32), device="cuda", generator=g)

report = {}
for src_name, (prompt, cont) in (("real_text", (real_p, real_c)), ("random_eval", (rand_p, rand_c))):
    hiddens = []
    model._release_workspace()
    model.prefill(prompt, prompt.size(1) + cont.size(1))
    for j in range(32):
        model.decode(cont[:, j])
        hiddens.append(model.norm_buf.clone())
    res = {}
    for label, kind, mg, cap_k in (
        ("w6_m3.5_orig", "w6o", 3.5, 0),
        ("w5_m7.5_fast", "w5f", 7.5, 0),
        ("w5_m12_k512", "w5h", 12.0, 512),
        ("w5_m12_k1024", "w5h", 12.0, 1024),
        ("w4_m16_k1024", "w4h", 16.0, 1024),
        ("w4_m16_k2048", "w4h", 16.0, 2048),
    ):
        ms = []
        for it in range(10):
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            e0.record()
            for xh in hiddens:
                native["_bk_lib"].fwht_1024_copy_launch(ptr(xh), ptr(model.lm_x_rot), 1, stream())
                if kind == "w6o":
                    native["_bk_lib"].w6a16_g128_lm_gemv_launch(
                        ptr(model.lm_x_rot), ptr(model.lm_w6_lo4), ptr(model.lm_w6_hi2), ptr(model.lm_w6_sc),
                        ptr(out_v), 1, dims.vocab, stream())
                    native["_bk_lib"].lm_rerank_bf16_launch(
                        ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(out_v),
                        1, dims.vocab, ctypes.c_float(mg), stream())
                elif kind == "w5f":
                    w5_lib.w5g64_lm_gemv_launch(ptr(model.lm_x_rot), ptr(w5_lo), ptr(w5_hi), ptr(w5_sc), ptr(out_v), 1, dims.vocab, stream())
                    rr_lib.rerank_fast_launch(
                        ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(out_v),
                        1, dims.vocab, ctypes.c_float(mg), stream())
                elif kind == "w5h":
                    w5_lib.w5g64_lm_gemv_launch(ptr(model.lm_x_rot), ptr(w5_lo), ptr(w5_hi), ptr(w5_sc), ptr(out_v), 1, dims.vocab, stream())
                    w5_lib.rerank_hist_cap_launch(
                        ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(hist), ptr(g_cnt), ptr(out_v),
                        1, dims.vocab, ctypes.c_float(mg), cap_k, stream())
                elif kind == "w4h":
                    w4_lib.w4g64_lm_gemv_launch(ptr(model.lm_x_rot), ptr(w4_q4), ptr(w4_sc), ptr(out_v), 1, dims.vocab, stream())
                    w5_lib.rerank_hist_cap_launch(
                        ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(hist), ptr(g_cnt), ptr(out_v),
                        1, dims.vocab, ctypes.c_float(mg), cap_k, stream())
            e1.record()
            e1.synchronize()
            if it >= 2:
                ms.append(e0.elapsed_time(e1))
        chg = 0
        for xh in hiddens:
            native["_bk_lib"].fwht_1024_copy_launch(ptr(xh), ptr(model.lm_x_rot), 1, stream())
            if kind == "w6o":
                native["_bk_lib"].w6a16_g128_lm_gemv_launch(
                    ptr(model.lm_x_rot), ptr(model.lm_w6_lo4), ptr(model.lm_w6_hi2), ptr(model.lm_w6_sc),
                    ptr(out_v), 1, dims.vocab, stream())
                before = out_v.clone()
                native["_bk_lib"].lm_rerank_bf16_launch(ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(out_v), 1, dims.vocab, ctypes.c_float(mg), stream())
            elif kind in ("w5f", "w5h"):
                w5_lib.w5g64_lm_gemv_launch(ptr(model.lm_x_rot), ptr(w5_lo), ptr(w5_hi), ptr(w5_sc), ptr(out_v), 1, dims.vocab, stream())
                before = out_v.clone()
                if kind == "w5f":
                    rr_lib.rerank_fast_launch(ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(out_v), 1, dims.vocab, ctypes.c_float(mg), stream())
                else:
                    w5_lib.rerank_hist_cap_launch(ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(hist), ptr(g_cnt), ptr(out_v), 1, dims.vocab, ctypes.c_float(mg), cap_k, stream())
            else:
                w4_lib.w4g64_lm_gemv_launch(ptr(model.lm_x_rot), ptr(w4_q4), ptr(w4_sc), ptr(out_v), 1, dims.vocab, stream())
                before = out_v.clone()
                w5_lib.rerank_hist_cap_launch(ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(hist), ptr(g_cnt), ptr(out_v), 1, dims.vocab, ctypes.c_float(mg), cap_k, stream())
            chg += int((out_v != before).sum())
        res[label] = {"ms32": ms, "med32": median(ms), "avg_chg": chg / 32.0}
        print(f"HEAD32 {src_name:11s} {label:14s}: {median(ms):6.3f} ms ({median(ms)/32:.4f}/step) avgChg={chg/32:7.1f}", flush=True)
    report[src_name] = res

Path("experiments/results/w5_lm25.json").write_text(json.dumps(report, indent=2) + "\n")
