"""Diagnose why Stage 29 MMA flush increased fp12 s32 KL (0.001552->0.001593) and fp10 810 misses (42->49)."""
import ctypes
import gc
import json
import sys
from pathlib import Path

import torch
from gdnbench import load_dims, load_submission
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.e2e_bench import make_test_set
from gdnbench.weights import load_weights

# 1) Compare scalar vs MMA flush directly on realistic/extreme inputs and real win_k/u/g from s32_810!
sc_lib = load_cuda(["experiments/s0_fp10_win32.cu"], name="diag_sc_sf")
mm_lib = load_cuda(["experiments/s0_fp10_mma_flush.cu"], name="diag_mm_sf")
for lb in (sc_lib, mm_lib):
    for fn in ("pack_s0_fp12_launch", "gdn_win32_flush_all18_fp12_launch"):
        getattr(lb, fn).restype = ctypes.c_int

dims = load_dims()
weights = load_weights()
tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
bc = make_test_set([tokens], [(32, 256, 96)], seed=810)["batches"][0]
prompt = torch.tensor(bc["prompt"], device="cuda")
cont = torch.tensor(bc["continuation"], device="cuda")

# Run stage28_w4_dn_fp12 up to step 31 (right before flush!) and snapshot buffers
prev = set(sys.modules)
m28 = load_submission("experiments/.build/stage28_w4_dn_fp12").backbone(dict(weights), dims)
m28.prefill(prompt, 256 + 96)
for j in range(31):
    m28.decode(cont[:, j])
# Now win_pos == 30 -> next decode fills 31 and flushes; wait let's check win_pos!
print("Before step 31: win_pos =", int(m28.win_pos[0].item()), flush=True)
hi_sc = m28._s0_hi_all.clone(); lo_sc = m28._s0_lo_all.clone(); eb_sc = m28._s0_eb_all.clone()
wk = m28._win_k_all.clone(); wu = m28._win_u_all.clone(); wg = m28._win_g_all.clone()
print("wk min/max:", float(wk.abs().min()), float(wk.abs().max()), "wu min/max:", float(wu.abs().min()), float(wu.abs().max()), flush=True)
# Force step 32 to populate slot 31? Wait: let's inspect on decode(31) by hooking or just copying win_pos=31 manually on a copy
# Even better: run decode(31) with win_pos=31 snapshot using a modified test where we decode step 31 using mega?
# Actually just compare scalar vs MMA flush with win_pos=31 on the real data right after step 30 (using random valid slot 31 copy or hook)
m28._win_k_all[:, :, :, 31] = m28._win_k_all[:, :, :, 30]
m28._win_u_all[:, :, :, 31] = m28._win_u_all[:, :, :, 30]
m28._win_g_all[:, :, :, 31] = m28._win_g_all[:, :, :, 30] - 0.5
wk = m28._win_k_all.clone(); wu = m28._win_u_all.clone(); wg = m28._win_g_all.clone()
wp = torch.tensor([31], device="cuda", dtype=torch.int32)
hi_mm, lo_mm, eb_mm = hi_sc.clone(), lo_sc.clone(), eb_sc.clone()
B, n_gdn = 32, len(m28._gdn_layer_ids)
# Compute g_last - wg range
gl = wg[..., 31:32]
dec = torch.exp(gl - wg)
print("dec min/max/p10/p50:", float(dec.min()), float(dec.max()), float(dec.quantile(0.1)), float(dec.median()), flush=True)
dec_e = dec.unsqueeze(-1)
print("wk*dec abs >0 & <6.1e-5 (FP16 subnorm) frac:", float(((wk.float()*dec_e).abs() > 0).float().mul(((wk.float()*dec_e).abs() < 6.1e-5).float()).mean()), flush=True)
print("wk*dec abs < 6e-8 (FP16 zero) frac:", float(((wk.float()*dec_e).abs() < 6e-8).float().mean()), flush=True)

sc_lib.gdn_win32_flush_all18_fp12_launch(ptr(hi_sc), ptr(lo_sc), ptr(eb_sc), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream())
mm_lib.gdn_win32_flush_all18_fp12_launch(ptr(hi_mm), ptr(lo_mm), ptr(eb_mm), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream())
torch.cuda.synchronize()

def unpack_fp12_cpu(hi, lo):
    hc, lc = hi.cpu(), lo.cpu()
    l_even = (lc.to(torch.int16) & 0x0F)
    l_odd = ((lc.to(torch.int16) >> 4) & 0x0F)
    lv = torch.stack([l_even, l_odd], dim=-1).flatten(-2)
    return ((hc.to(torch.int16) << 8) | (lv << 4)).view(torch.float16).float()

# Wait: hi stores (c >> 4) so bit 11..4 of c are in hi; c << 4 puts bit 11..4 in bits 15..8!
hi0_c, lo0_c = m28._s0_hi_all.cpu(), m28._s0_lo_all.cpu()
m28._release_workspace()
del m28, weights
gc.collect()
torch.cuda.empty_cache()

s_sc = unpack_fp12_cpu(hi_sc, lo_sc)
s_mm = unpack_fp12_cpu(hi_mm, lo_mm)
diff = (s_mm - s_sc).abs()
print("REAL fp12 scalar vs MMA flush: rel_l2 =", float(diff.norm() / s_sc.norm()), "max_abs =", float(diff.max()), "frac_diff =", float((diff > 0).float().mean()), flush=True)
# Check against FP32 exact reference!
s0 = unpack_fp12_cpu(hi0_c, lo0_c)
delta_ref = torch.einsum("lbhwi,lbhwj->lbhij", wk.float() * dec.unsqueeze(-1), wu.float()).cpu()
s_ref = s0 * torch.exp(gl.unsqueeze(-1)).cpu() + delta_ref
print("REAL fp12 scalar vs FP32 ref:  rel_l2 =", float((s_sc - s_ref).norm() / s_ref.norm()), "max_abs =", float((s_sc - s_ref).abs().max()), flush=True)
print("REAL fp12 MMA    vs FP32 ref:  rel_l2 =", float((s_mm - s_ref).norm() / s_ref.norm()), "max_abs =", float((s_mm - s_ref).abs().max()), flush=True)
print("Max |s_ref|:", float(s_ref.abs().max()), "Max |s_mm - s_ref| locus:", torch.argmax((s_mm - s_sc).abs()).item(), flush=True)
idx = torch.unravel_index(torch.argmax(diff), diff.shape)
print("Worst diff at", [int(x) for x in idx], "s_ref:", float(s_ref[idx]), "s_sc:", float(s_sc[idx]), "s_mm:", float(s_mm[idx]), flush=True)
print("layer0 bh0 dec:", dec[0, 0, 0].tolist()[:8], flush=True)
print("s_ref[0,0,0] max:", float(s_ref[0,0,0].abs().max()), "diff[0,0,0] max:", float(diff[0,0,0].max()), flush=True)
# Check if per-head error concentrates in low-dec heads or large-wu heads
print("diff > 0.01 count:", int((diff > 0.01).sum()), "diff > 0.1 count:", int((diff > 0.1).sum()), flush=True)
head_err = diff.flatten(-2).norm(dim=-1) / s_sc.flatten(-2).norm(dim=-1).clamp_min(1e-8)
print("per-head rel_l2 p50/p95/max:", float(head_err.median()), float(head_err.quantile(0.95)), float(head_err.max()), flush=True)
