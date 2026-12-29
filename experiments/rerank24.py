"""Time BF16 rescoring separately from the B32 head on the same model activation."""
from pathlib import Path
from statistics import median
import json
import sys
import ctypes

import torch
from experiments.head24_kernel import launch
from gdnbench import load_dims, load_submission
from gdnbench.cuda import ptr, stream
from gdnbench.weights import load_weights

path = "experiments/.build/compact21"
m = load_submission(path).backbone(load_weights(),load_dims())
lib = sys.modules["backbone"]._bk_lib
d = m.dims
g = torch.Generator(device="cuda").manual_seed(899)
prompt = torch.randint(1000,150000,(32,256),device="cuda",generator=g)
token = torch.randint(1000,150000,(32,),device="cuda",generator=g)

m.prefill(prompt,288)
m.decode(token)
x = m.norm_buf
w8 = torch.empty_like(m.decode_logits_buf)
w6 = torch.empty_like(w8)
w8_replay = sys.modules["quant_gemm"].w8a16_g128_gemm
w8_replay(x,m.lm_q,m.lm_sc,w8)
lib.fwht_1024_copy_launch(ptr(x),ptr(m.lm_x_rot),ctypes.c_int(32),stream())
launch(m.lm_x_rot,m.lm_w6_lo4,m.lm_w6_hi2,m.lm_w6_sc,w6)
work = torch.empty_like(w8)
policies = {"w8-1": (w8,1.), **{f"w6-{v:g}": (w6,v) for v in (1.,3.5,5.5,6.,7.5)}}
results = {name: {"ms":[]} for name in policies}
for i in range(10):
    for name,(logits,margin) in list(policies.items())[::(1 if i%2 else -1)]:
        work.copy_(logits)
        a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        err = lib.lm_rerank_bf16_1pass_launch(
            ptr(x),ptr(m.embed),ptr(m.lm_chunk_max),ptr(m.lm_chunk_cnt),ptr(m.lm_cands),ptr(work),
            ctypes.c_int(32),ctypes.c_int(d.vocab),ctypes.c_float(margin),stream(),
        )
        assert err == 0
        b.record()
        b.synchronize()
        if i >= 2:
            results[name]["ms"].append(a.elapsed_time(b))
        if i == 0:
            results[name]["changed_logits"] = int((work!=logits).sum())
            results[name]["overflowing_chunks"] = int((m.lm_chunk_cnt<0).sum())
for name,r in results.items():
    print(name,median(r["ms"]),r["changed_logits"],r["overflowing_chunks"])
Path("experiments/results/rerank24.json").write_text(json.dumps(results,indent=2)+"\n")
