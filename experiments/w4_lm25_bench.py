"""Benchmark packed W4g64 LM head + rerank25_fast on BOTH real dev text AND uniform random prompts!"""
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
w4_lib = load_cuda(["experiments/w4_lm25.cu"], name="w4_lm25", extra_flags=("--ptxas-options=-v",), verbose=False)
w4_lib.w4g64_lm_gemv_launch.restype = ctypes.c_int
rr_lib = load_cuda(["experiments/rerank25_fast.cu"], name="rerank_fast")
rr_lib.rerank_fast_launch.restype = ctypes.c_int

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

lm_q4, lm_s4 = pack_w4g64(weights["embed_tokens.weight"])
del weights
torch.cuda.empty_cache()

# Correctness check on 1024 rows against reconstructed dot product
x = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16) * 0.3
xr = torch.empty_like(x)
native["_bk_lib"].fwht_1024_copy_launch(ptr(x), ptr(xr), 2, stream())
o_k = torch.empty(2, 1024, device="cuda", dtype=torch.bfloat16)
assert w4_lib.w4g64_lm_gemv_launch(ptr(xr), ptr(lm_q4), ptr(lm_s4), ptr(o_k), 2, 1024, stream()) == 0
u0 = torch.empty(1024, 1024, device="cuda", dtype=torch.uint8)
u0[:, 0::2] = lm_q4[:1024] & 0x0F
u0[:, 1::2] = lm_q4[:1024] >> 4
dec = (u0.view(1024, 16, 64).float() - 7.0) * lm_s4[:1024].float()[:, :, None]
exp = xr.float() @ dec.view(1024, 1024).T
torch.testing.assert_close(o_k.float(), exp, rtol=0.008, atol=0.002)
print("W4g64 kernel verified!", flush=True)

# Isolated LM head timing (W6 orig vs W4g64 + __ldcs)
out_v = torch.empty(1, dims.vocab, device="cuda", dtype=torch.bfloat16)
flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
t_w6, t_w4 = [], []
for it in range(14):
    for mode in (("w6", "w4") if it % 2 else ("w4", "w6")):
        flush.zero_()
        e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        e0.record()
        if mode == "w6":
            native["_bk_lib"].w6a16_g128_lm_gemv_launch(
                ptr(xr), ptr(model.lm_w6_lo4), ptr(model.lm_w6_hi2), ptr(model.lm_w6_sc),
                ptr(out_v), 1, dims.vocab, stream())
        else:
            w4_lib.w4g64_lm_gemv_launch(ptr(xr), ptr(lm_q4), ptr(lm_s4), ptr(out_v), 1, dims.vocab, stream())
        e1.record()
        e1.synchronize()
        if it >= 4:
            (t_w6 if mode == "w6" else t_w4).append(e0.elapsed_time(e1))
w4_bytes = dims.vocab * (512 + 32) + 2048 + dims.vocab * 2
print(f"ISO B1 LM head: W6_orig={median(t_w6):.4f} ms  W4g64_ldcs={median(t_w4):.4f} ms "
      f"({(w4_bytes/1e9)/(median(t_w4)/1e3):.1f} GB/s, saving {median(t_w6)-median(t_w4):.4f} ms/step!)", flush=True)

# Measure total (FWHT + LM head + rerank) on BOTH real text (dev B1) AND random prompts (evaluate.py B1)!
report = {"iso_w6_ms": t_w6, "iso_w4_ms": t_w4, "end_to_end_head": {}}
# Collect 32 hidden states from real dev text B1 ctx512 AND random B1 ctx512
real_prompts = [(p, c) for p, c in load_test_set() if len(p) == 1 and p.size(1) == 512]
g = torch.Generator(device="cuda").manual_seed(0)
rand_p = torch.randint(1000, 150000, (1, 512), device="cuda", generator=g)
rand_c = torch.randint(1000, 150000, (1, 32), device="cuda", generator=g)

for src_name, (prompt, cont) in (("real_text", real_prompts[0]), ("random_eval", (rand_p, rand_c))):
    hiddens = []
    model._release_workspace()
    model.prefill(prompt, prompt.size(1) + cont.size(1))
    for j in range(32):
        model.decode(cont[:, j])
        hiddens.append(model.norm_buf.clone())
    results = {}
    for label, is_w4, mg in (
        ("w6_m3.5_orig", False, 3.5), ("w6_m3.5_fast", False, 3.5), ("w6_m5.5_fast", False, 5.5),
        ("w4_m8.0_fast", True, 8.0), ("w4_m9.5_fast", True, 9.5),
        ("w4_m10.5_fast", True, 10.5), ("w4_m12.0_fast", True, 12.0),
    ):
        ms = []
        tot_chg = 0
        for it in range(8):
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            e0.record()
            for xh in hiddens:
                native["_bk_lib"].fwht_1024_copy_launch(ptr(xh), ptr(model.lm_x_rot), 1, stream())
                if is_w4:
                    w4_lib.w4g64_lm_gemv_launch(ptr(model.lm_x_rot), ptr(lm_q4), ptr(lm_s4), ptr(out_v), 1, dims.vocab, stream())
                else:
                    native["_bk_lib"].w6a16_g128_lm_gemv_launch(
                        ptr(model.lm_x_rot), ptr(model.lm_w6_lo4), ptr(model.lm_w6_hi2), ptr(model.lm_w6_sc),
                        ptr(out_v), 1, dims.vocab, stream())
                if "orig" in label:
                    native["_bk_lib"].lm_rerank_bf16_launch(
                        ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(out_v),
                        1, dims.vocab, ctypes.c_float(mg), stream())
                else:
                    rr_lib.rerank_fast_launch(
                        ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(out_v),
                        1, dims.vocab, ctypes.c_float(mg), stream())
            e1.record()
            e1.synchronize()
            if it >= 2:
                ms.append(e0.elapsed_time(e1))
        # Count avg reranked logits once
        chg = 0
        for xh in hiddens:
            native["_bk_lib"].fwht_1024_copy_launch(ptr(xh), ptr(model.lm_x_rot), 1, stream())
            if is_w4:
                w4_lib.w4g64_lm_gemv_launch(ptr(model.lm_x_rot), ptr(lm_q4), ptr(lm_s4), ptr(out_v), 1, dims.vocab, stream())
            else:
                native["_bk_lib"].w6a16_g128_lm_gemv_launch(
                    ptr(model.lm_x_rot), ptr(model.lm_w6_lo4), ptr(model.lm_w6_hi2), ptr(model.lm_w6_sc),
                    ptr(out_v), 1, dims.vocab, stream())
            before = out_v.clone()
            rr_lib.rerank_fast_launch(
                ptr(xh), ptr(model.embed), ptr(model.lm_chunk_max), ptr(out_v),
                1, dims.vocab, ctypes.c_float(mg), stream())
            chg += int((out_v != before).sum())
        results[label] = {"ms32": ms, "med32": median(ms), "avg_chg": chg / 32.0}
        print(f"HEAD32 {src_name:11s} {label:14s}: {median(ms):6.3f} ms ({median(ms)/32:.4f}/step) avgChg={chg/32:7.1f}", flush=True)
    report["end_to_end_head"][src_name] = results

Path("experiments/results/w4_lm25.json").write_text(json.dumps(report, indent=2) + "\n")
