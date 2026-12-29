"""Sweep selective B1-only packed W6 (g128 and g64) on MLP down/up/gate and GDN/Attn out/o projections.

Also builds an independent B1 long-context stress test (1,024 decode positions across 4 sequences)
so B1 compression is NOT evaluated only on the 152 dev B=1 positions!
"""
import ctypes
import gc
import json
import sys
from pathlib import Path
from statistics import median

import torch
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
from gdnbench.weights import load_weights

dims = load_dims()
weights = load_weights()
ref_bb = SlotBackbone(weights, dims, baseline_slots())

# Dev B=1 subset (152 positions) + independent B=1 stress test (4 x 256 = 1024 decode positions)
dev_b1 = [(p, c) for p, c in load_test_set() if len(p) == 1]
tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
# Split eval_tokens with different seeds/offsets for B1 stress (contexts 64, 192, 384, 512)
stress_b1_case = make_test_set([tokens], [(1, 64, 256), (1, 192, 256), (1, 384, 256), (1, 512, 256)], seed=4201)["batches"]
tests = [("dev", p, c) for p, c in dev_b1] + [
    ("b1_stress", torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
    for b in stress_b1_case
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
print("B1 dev + b1_stress BF16 references ready", flush=True)

path = Path("experiments/.build/compact21")
sub = load_submission(str(path))
native = vars(sys.modules["backbone"]).copy()
model = sub.backbone(dict(weights), dims)
h128 = native["_make_hadamard_128"](model.device)
w6_lib = load_cuda(["experiments/w6_b1_lib.cu"], name="w6_b1_lib", extra_flags=("--ptxas-options=-v",))
rerank_lib = load_cuda(["experiments/rerank25_fast.cu"], name="rerank_fast")
for fn in (
    "w6_down_g128_launch", "w6_down_g64_launch",
    "w6_up_g128_launch", "w6_up_g64_launch",
    "w6_out_g128_launch", "w6_out_g64_launch",
    "w6_gu_g128_launch",
    "fused_gu_swiglu_h128_b1_w8_launch",
    "fused_gu_swiglu_h128_b1_w6u_g128_launch",
    "fused_gu_swiglu_h128_b1_w6both_g128_launch",
):
    getattr(w6_lib, fn).restype = ctypes.c_int
rerank_lib.rerank_fast_launch.restype = ctypes.c_int

def pack_w6(w, group):
    N, K = w.shape
    wg = (w.float().view(-1, 128) @ h128).view(-1, group)
    sc = native["_refine_scale"](wg, 31).half()
    sf = sc.float().clamp_min(1e-30)[:, None]
    u = ((wg / sf).round().clamp(-31.0, 32.0).to(torch.int16) + 31).view(N, K).to(torch.uint8)
    lo = ((u[:, ::2] & 15) | ((u[:, 1::2] & 15) << 4)).contiguous()
    qh = (u >> 4).view(N, -1, 4)
    hi = (qh[..., 0] | (qh[..., 1] << 2) | (qh[..., 2] << 4) | (qh[..., 3] << 6)).contiguous()
    return lo, hi, sc.contiguous().view(N, K // group), u

# Pre-pack g128 and g64 for all 24 layers (down, gate, up, out/o) on CPU-staged tensors? Only ~180 MB on GPU.
packed_g128 = {"down": {}, "gate": {}, "up": {}, "out": {}}
packed_g64 = {"down": {}, "gate": {}, "up": {}, "out": {}}
for i in range(24):
    p = f"layers.{i}."
    for grp, store in ((128, packed_g128), (64, packed_g64)):
        lo, hi, sc, u = pack_w6(weights[p + "mlp.down_proj.weight"], grp)
        store["down"][i] = (lo, hi, sc)
        lo, hi, sc, _ = pack_w6(weights[p + "mlp.gate_proj.weight"], grp)
        store["gate"][i] = (lo, hi, sc)
        lo, hi, sc, _ = pack_w6(weights[p + "mlp.up_proj.weight"], grp)
        store["up"][i] = (lo, hi, sc)
        ok = p + ("linear_attn.out_proj.weight" if dims.layer_types[i] == "linear_attention" else "self_attn.o_proj.weight")
        lo, hi, sc, _ = pack_w6(weights[ok], grp)
        store["out"][i] = (lo, hi, sc)
    if i == 0:
        # Sanity check packed kernels against reconstructed weight dot product!
        for kname, shape, fn128, fn64 in (
            ("down", (1, 3584), w6_lib.w6_down_g128_launch, w6_lib.w6_down_g64_launch),
            ("up", (1, 1024), w6_lib.w6_up_g128_launch, w6_lib.w6_up_g64_launch),
            ("out", (1, 2048), w6_lib.w6_out_g128_launch, w6_lib.w6_out_g64_launch),
        ):
            wk = {
                "down": "layers.0.mlp.down_proj.weight",
                "up": "layers.0.mlp.up_proj.weight",
                "out": "layers.0.linear_attn.out_proj.weight",
            }[kname]
            rw = weights[wk]
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            out_k = x.new_empty(1, rw.shape[0])
            for grp, fn, st in ((128, fn128, packed_g128), (64, fn64, packed_g64)):
                lo, hi, sc = st[kname][0]
                assert fn(ptr(x), ptr(lo), ptr(hi), ptr(sc), ptr(out_k), stream()) == 0
                _, _, _, u_chk = pack_w6(rw, grp)
                dec = (u_chk.view(rw.shape[0], rw.shape[1] // grp, grp).float() - 31) * sc.float()[:, :, None]
                exp = x.float() @ dec.view(rw.shape[0], -1).T
                assert torch.allclose(out_k.float(), exp, rtol=0.006, atol=0.0005), f"{kname} g{grp} mismatch"
        # Check fused SwiGLU H128 W8 kernel vs existing w8g128_gemm_a16 + swiglu_packed!
        L0 = model.layers[0]
        xg = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
        gu_ref = torch.empty(1, 7168, device="cuda", dtype=torch.bfloat16)
        y_ref = torch.empty(1, 3584, device="cuda", dtype=torch.bfloat16)
        y_fus = torch.empty(1, 3584, device="cuda", dtype=torch.bfloat16)
        native["_bk_lib"].w8g128_gemm_a16_launch(ptr(xg), ptr(L0["w_gu_q"]), ptr(L0["w_gu_sc"]), ptr(gu_ref), 1, 7168, 1024, stream())
        native["_bk_lib"].swiglu_packed_launch(ptr(gu_ref), ptr(y_ref), ctypes.c_int64(1), stream())
        assert w6_lib.fused_gu_swiglu_h128_b1_w8_launch(
            ptr(xg), ptr(L0["wg_q"]), ptr(L0["wg_sc"]), ptr(L0["wu_q"]), ptr(L0["wu_sc"]), ptr(y_fus), stream()
        ) == 0
        torch.testing.assert_close(y_fus, y_ref, rtol=0.008, atol=0.005)
        print("All w6_b1_lib kernels + fused SwiGLU verified!", flush=True)

del weights
gc.collect()
torch.cuda.empty_cache()

# Patch Backbone for B=1 packed W6 dispatch + fast reranker
src = (path / "backbone.py").read_text()
src = src[src.index("class Backbone:"):]
src = src.replace("lm_margin = 3.5", "lm_margin = self.w6_margin")
pref, dec = src.split("    def _decode_step_body(", 1)
# Intercept out_proj / o_proj
dec = dec.replace(
    'self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)',
    'self._b1_out_proj(i, self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)',
)
dec = dec.replace(
    'self._decode_lin(self.attn_out, L["w_o_q"], L["w_o_sc"], res_buf, B, H, d.n_heads * d.head_dim, s)',
    'self._b1_out_proj(i, self.attn_out, L["w_o_q"], L["w_o_sc"], res_buf, B, H, d.n_heads * d.head_dim, s)',
)
# Intercept MLP gate/up/swiglu + down
old_mlp_dec = """                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)
                _check(
                    _bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s),
                    "swiglu_packed_launch",
                )
                self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)"""
new_mlp_dec = """                if B == 1:
                    self._b1_mlp(i, norm_buf, L, res_buf, s)
                else:
                    self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)
                    _check(
                        _bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s),
                        "swiglu_packed_launch",
                    )
                    self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)"""
assert old_mlp_dec in dec
dec = dec.replace(old_mlp_dec, new_mlp_dec, 1)
# Use fast rerank for B=1
dec = dec.replace(
    """            _check(
                _bk_lib.lm_rerank_bf16_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.decode_logits_buf),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_launch",
            )""",
    """            _check(
                self.rerank_lib.rerank_fast_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.decode_logits_buf),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "rerank_fast_launch",
            )""",
)
exec(pref + "    def _decode_step_body(" + dec, native)
model.__class__ = native["Backbone"]
model.w6_lib = w6_lib
model.rerank_lib = rerank_lib

def _b1_out_proj(self, i, x, w_q, w_sc, out, B, N, K, s):
    if B == 1 and i in self.w6_out_layers:
        lo, hi, sc = self.w6_store["out"][i]
        fn = self.w6_lib.w6_out_g64_launch if self.w6_group == 64 else self.w6_lib.w6_out_g128_launch
        native["_check"](fn(ptr(x), ptr(lo), ptr(hi), ptr(sc), ptr(out), s), "w6_out")
    else:
        self._decode_lin(x, w_q, w_sc, out, B, N, K, s)

def _b1_mlp(self, i, x, L, out, s):
    has_g = i in self.w6_gate_layers
    has_u = i in self.w6_up_layers
    has_d = i in self.w6_down_layers
    g64 = (self.w6_group == 64)
    if self.fuse_swiglu and not g64 and not (has_g and not has_u):
        if has_g and has_u:
            gl, gh, gs = self.w6_store["gate"][i]
            ul, uh, us = self.w6_store["up"][i]
            native["_check"](self.w6_lib.fused_gu_swiglu_h128_b1_w6both_g128_launch(
                ptr(x), ptr(gl), ptr(gh), ptr(gs), ptr(ul), ptr(uh), ptr(us), ptr(self.mlp_act), s), "fus_gu_w6both")
        elif has_u:
            ul, uh, us = self.w6_store["up"][i]
            native["_check"](self.w6_lib.fused_gu_swiglu_h128_b1_w6u_g128_launch(
                ptr(x), ptr(L["wg_q"]), ptr(L["wg_sc"]), ptr(ul), ptr(uh), ptr(us), ptr(self.mlp_act), s), "fus_gu_w6u")
        else:
            native["_check"](self.w6_lib.fused_gu_swiglu_h128_b1_w8_launch(
                ptr(x), ptr(L["wg_q"]), ptr(L["wg_sc"]), ptr(L["wu_q"]), ptr(L["wu_sc"]), ptr(self.mlp_act), s), "fus_gu_w8")
    else:
        fn_up = self.w6_lib.w6_up_g64_launch if g64 else self.w6_lib.w6_up_g128_launch
        if has_g and has_u:
            gl, gh, gs = self.w6_store["gate"][i]
            ul, uh, us = self.w6_store["up"][i]
            native["_check"](fn_up(ptr(x), ptr(gl), ptr(gh), ptr(gs), ptr(self.mlp_gu), s), "w6_gate")
            native["_check"](fn_up(ptr(x), ptr(ul), ptr(uh), ptr(us), ctypes.c_void_p(self.mlp_gu.data_ptr() + 3584 * 2), s), "w6_up")
        elif has_u:
            native["_bk_lib"].w8g128_gemm_a16_launch(ptr(x), ptr(L["wg_q"]), ptr(L["wg_sc"]), ptr(self.mlp_gu), 1, 3584, 1024, s)
            ul, uh, us = self.w6_store["up"][i]
            native["_check"](fn_up(ptr(x), ptr(ul), ptr(uh), ptr(us), ctypes.c_void_p(self.mlp_gu.data_ptr() + 3584 * 2), s), "w6_up")
        elif has_g:
            gl, gh, gs = self.w6_store["gate"][i]
            native["_check"](fn_up(ptr(x), ptr(gl), ptr(gh), ptr(gs), ptr(self.mlp_gu), s), "w6_gate")
            native["_bk_lib"].w8g128_gemm_a16_launch(
                ptr(x), ptr(L["wu_q"]), ptr(L["wu_sc"]), ctypes.c_void_p(self.mlp_gu.data_ptr() + 3584 * 2), 1, 3584, 1024, s)
        else:
            self._decode_lin(x, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, 1, 7168, 1024, s)
        native["_check"](native["_bk_lib"].swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(1), s), "swiglu")
    if has_d:
        dl, dh, ds = self.w6_store["down"][i]
        fn_dn = self.w6_lib.w6_down_g64_launch if g64 else self.w6_lib.w6_down_g128_launch
        native["_check"](fn_dn(ptr(self.mlp_act), ptr(dl), ptr(dh), ptr(ds), ptr(out), s), "w6_down")
    else:
        self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], out, 1, 1024, 3584, s)

model.__class__._b1_out_proj = _b1_out_proj
model.__class__._b1_mlp = _b1_mlp

ALL = set(range(24))
MID = set(range(8, 16))
EARLY = set(range(0, 8))
LATE = set(range(16, 24))
EMPTY = set()

# Full dev baseline KL sum for non-B1 positions (1560 positions) from kl23.json
orig_dev_rows = [r for r in json.loads(Path("experiments/results/kl23.json").read_text())["original"]["rows"] if r["set"] == "dev" and r["batch"] != 1]
other_pos = sum(r["positions"] for r in orig_dev_rows)
other_miss = sum(r["misses"] for r in orig_dev_rows)
other_kl_sum = sum(r["kl_sum"] for r in orig_dev_rows)
# Also compute adjusted non-B1 KL sum under w8_margin=2.5 / 3.5 from prefill25_diag.json!
p25 = json.loads(Path("experiments/results/prefill25_diag.json").read_text())
def non_b1_base(w8_m):
    key = "compact" if w8_m == 1.0 else f"w8_margin_{w8_m}"
    rows = [r for r in p25[key]["rows"] if r["set"] == "dev" and r["batch"] != 1]
    return sum(r["positions"] for r in rows), sum(r["misses"] for r in rows), sum(r["kl_sum"] for r in rows)

variants = [
    # Baselines
    ("base_m3.5", 3.5, 1.0, 128, EMPTY, EMPTY, EMPTY, EMPTY, False),
    ("base_m5.5", 5.5, 2.5, 128, EMPTY, EMPTY, EMPTY, EMPTY, False),
    ("base_m5.5_w8_3.5", 5.5, 3.5, 128, EMPTY, EMPTY, EMPTY, EMPTY, False),
    ("base_m5.5_fus_sw", 5.5, 3.5, 128, EMPTY, EMPTY, EMPTY, EMPTY, True),
    # Down-only W6g128
    ("dn_mid_g128", 5.5, 3.5, 128, EMPTY, EMPTY, MID, EMPTY, False),
    ("dn_early_g128", 5.5, 3.5, 128, EMPTY, EMPTY, EARLY, EMPTY, False),
    ("dn_late_g128", 5.5, 3.5, 128, EMPTY, EMPTY, LATE, EMPTY, False),
    ("dn_all_g128", 5.5, 3.5, 128, EMPTY, EMPTY, ALL, EMPTY, False),
    # Up-only and Gate-only W6g128
    ("up_mid_g128", 5.5, 3.5, 128, EMPTY, MID, EMPTY, EMPTY, False),
    ("up_all_g128", 5.5, 3.5, 128, EMPTY, ALL, EMPTY, EMPTY, False),
    ("gt_all_g128", 5.5, 3.5, 128, ALL, EMPTY, EMPTY, EMPTY, False),
    # Out/O only W6g128
    ("out_all_g128", 5.5, 3.5, 128, EMPTY, EMPTY, EMPTY, ALL, False),
    # Combinations (W6g128)
    ("dn_up_all_g128", 5.5, 3.5, 128, EMPTY, ALL, ALL, EMPTY, False),
    ("mlp_all_g128", 5.5, 3.5, 128, ALL, ALL, ALL, EMPTY, False),
    ("mlp_all_fus_g128", 5.5, 3.5, 128, ALL, ALL, ALL, EMPTY, True),
    ("body_all_g128", 5.5, 3.5, 128, ALL, ALL, ALL, ALL, False),
    # Same combos with W6g64 (tiny +4 MB, much cleaner precision!)
    ("dn_all_g64", 5.5, 3.5, 64, EMPTY, EMPTY, ALL, EMPTY, False),
    ("up_all_g64", 5.5, 3.5, 64, EMPTY, ALL, EMPTY, EMPTY, False),
    ("dn_up_all_g64", 5.5, 3.5, 64, EMPTY, ALL, ALL, EMPTY, False),
    ("mlp_all_g64", 5.5, 3.5, 64, ALL, ALL, ALL, EMPTY, False),
    ("body_all_g64", 5.5, 3.5, 64, ALL, ALL, ALL, ALL, False),
    # Also test body_all_g64 with m3.5 (zero rerank cost!)
    ("body_all_g64_m3.5", 3.5, 3.5, 64, ALL, ALL, ALL, ALL, False),
    ("body_all_g128_m3.5", 3.5, 3.5, 128, ALL, ALL, ALL, ALL, False),
]

report = {}
for name, w6_m, w8_m, grp, gl, ul, dl, ol, fus in variants:
    model._release_workspace()
    model.w6_margin = w6_m
    model.w8_margin = w8_m
    model.w6_group = grp
    model.w6_store = packed_g64 if grp == 64 else packed_g128
    model.w6_gate_layers = gl
    model.w6_up_layers = ul
    model.w6_down_layers = dl
    model.w6_out_layers = ol
    model.fuse_swiglu = fus
    stats = {}
    for (sname, prompt, cont), rlist in zip(tests, refs):
        for j, ref in enumerate(rlist):
            logits = model.decode(cont[:, j - 1]) if j else model.prefill(prompt, prompt.size(1) + cont.size(1))
            if sname == "b1_stress" and j == 0:
                continue
            ok, _, div, fin = _compare(ref.cuda(), logits, dims.vocab)
            assert fin
            st = stats.setdefault(sname, [0, 0, 0.0])
            st[0] += len(prompt)
            st[1] += int((~ok).sum())
            st[2] += float(div.sum())
    dp, dm, dk = stats["dev"]
    sp, sm, sk = stats["b1_stress"]
    op, om, ok_sum = non_b1_base(w8_m)
    est_dev_kl = (dk + ok_sum) / (dp + op)
    est_dev_miss = dm + om
    # Logical B1 weight bytes saved (MB)
    def saved_mb(n_mat, n_param_m, k_dim):
        # W8 + fp32/128 vs W6 + fp16/grp
        return n_mat * n_param_m * (1.0 + 4.0 / 128.0 - 0.75 - 2.0 / grp)
    mb_saved = (
        saved_mb(len(dl), 1024 * 3584 / 1e6, 3584)
        + saved_mb(len(ul), 3584 * 1024 / 1e6, 1024)
        + saved_mb(len(gl), 3584 * 1024 / 1e6, 1024)
        + saved_mb(len(ol), 1024 * 2048 / 1e6, 2048)
    )
    report[name] = {
        "b1_dev": {"pos": dp, "miss": dm, "kl": dk / dp},
        "b1_stress": {"pos": sp, "miss": sm, "kl": sk / sp},
        "est_full_dev": {"pos": dp + op, "miss": est_dev_miss, "kl": est_dev_kl},
        "logical_mb_saved": mb_saved,
    }
    print(f"{name:20s} save={mb_saved:5.1f}MB  b1Dev={dk/dp:.6f}({dm})  "
          f"b1Str={sk/sp:.6f}({sm:2d}/{sp})  estAllDev={est_dev_kl:.6f}({est_dev_miss})", flush=True)

# Paired timing at B1 ctx512 and ctx4096 for top speed configs vs base_m3.5
time_cfgs = [
    ("base_m3.5", 3.5, 128, EMPTY, EMPTY, EMPTY, EMPTY, False),
    ("base_m3.5_fus_sw", 3.5, 128, EMPTY, EMPTY, EMPTY, EMPTY, True),
    ("dn_all_g128", 5.5, 128, EMPTY, EMPTY, ALL, EMPTY, False),
    ("dn_up_all_g128", 5.5, 128, EMPTY, ALL, ALL, EMPTY, False),
    ("mlp_all_g128", 5.5, 128, ALL, ALL, ALL, EMPTY, False),
    ("mlp_all_fus_g128", 5.5, 128, ALL, ALL, ALL, EMPTY, True),
    ("body_all_g128", 5.5, 128, ALL, ALL, ALL, ALL, False),
    ("body_all_g128_m3.5", 3.5, 128, ALL, ALL, ALL, ALL, False),
    ("body_all_g64", 5.5, 64, ALL, ALL, ALL, ALL, False),
    ("body_all_g64_m3.5", 3.5, 64, ALL, ALL, ALL, ALL, False),
]
for ctx in (512, 4096):
    timings = {c[0]: [] for c in time_cfgs}
    for it in range(8):
        g = torch.Generator(device="cuda").manual_seed(777 + ctx + it)
        prompt = torch.randint(1, 150000, (1, ctx), device="cuda", generator=g)
        ids = torch.randint(1, 150000, (32, 1), device="cuda", generator=g).unbind()
        order = time_cfgs if it % 2 else list(reversed(time_cfgs))
        for name, w6_m, grp, gl, ul, dl, ol, fus in order:
            model._release_workspace()
            model.w6_margin = w6_m
            model.w6_group = grp
            model.w6_store = packed_g64 if grp == 64 else packed_g128
            model.w6_gate_layers = gl
            model.w6_up_layers = ul
            model.w6_down_layers = dl
            model.w6_out_layers = ol
            model.fuse_swiglu = fus
            model.prefill(prompt, ctx + 32)
            model.decode(ids[0])
            model.decode(ids[1])
            model.prefill(prompt, ctx + 32)
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            a.record()
            for tok in ids:
                logits = model.decode(tok)
            b.record()
            b.synchronize()
            assert torch.isfinite(logits).all()
            if it >= 2:
                timings[name].append(a.elapsed_time(b))
    print(f"TIMING B1 ctx={ctx}:", {k: round(median(v), 3) for k, v in timings.items()}, flush=True)
    for k, v in timings.items():
        report.setdefault(k, {})[f"ctx{ctx}_ms"] = v
        report[k][f"ctx{ctx}_med"] = median(v)

Path("experiments/results/b1_w6_sweep.json").write_text(json.dumps(report, indent=2) + "\n")
