"""Diagnose prefill KL contributors (A8 vs W8, GDN math sub-parts, layers) and LM-head rerank margins."""
import ctypes
import json
import sys
import textwrap
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from gdnbench import reference as ops
from gdnbench.model import Cache, rmsnorm_zc

helpers = Path("experiments/kl22.py").read_text()
exec(helpers[: helpers.index("report = {}")])

path = BUILDS["compact21"]
sub = load_submission(str(path))
native = vars(sys.modules["backbone"]).copy()
model = sub.backbone(dict(weights), dims)
reference_model = SlotBackbone(weights, dims, baseline_slots()).model

# Instrument compact21 backbone with fine-grained prefill + rerank toggles.
source = (path / "backbone.py").read_text()
source = source[source.index("class Backbone:") :]

# 1) Rerank margin overrides (separate for W6 small-batch B<=2 and W8 B>=3)
source = source.replace("lm_margin = 3.5", "lm_margin = self.w6_margin")
source = source.replace("lm_margin = 1.0", "lm_margin = self.w8_margin")

# 2) GDN QKVZ+BA in prefill: support A16 (W8 weights, BF16 act), BF16 weights, or compact
old_qkvz = '                w8a8_g128_gemm(norm_q, norm_sc, L["w_qkvz_q"], L["w_qkvz_sc"], gdn_packed)\n                torch.mm(norm_bf, L["w_ba_t"], out=ba_buf)'
new_qkvz = '''                if self.prefill_a16_gdn_qkvz and i in self.prefill_layers:
                    w8a16_g128_gemm(norm_bf, L["w_qkvz_q"], L["w_qkvz_sc"], gdn_packed)
                    torch.mm(norm_bf, L["w_ba_t"], out=ba_buf)
                elif self.prefill_bf16_gdn_qkvz and i in self.prefill_layers:
                    raw = self.reference_model.layers[i]
                    xr = rmsnorm_zc(h, raw["in_norm"], eps)
                    gdn_packed[:, :C].copy_(F.linear(xr, self.raw_qkv[slot]))
                    gdn_packed[:, C:C+2048].copy_(F.linear(xr, self.raw_z[slot]))
                    ba_buf.copy_(F.linear(xr, self.raw_ba[slot]))
                else:
                    w8a8_g128_gemm(norm_q, norm_sc, L["w_qkvz_q"], L["w_qkvz_sc"], gdn_packed)
                    torch.mm(norm_bf, L["w_ba_t"], out=ba_buf)'''
assert old_qkvz in source
source = source.replace(old_qkvz, new_qkvz, 1)

# 3) GDN conv + scan + gate split in prefill
conv_start = source.index("                _check(\n                    _bk_lib.conv1d_prefill_strided_launch(")
gate_start = source.index("                    _check(\n                        _bk_lib.gated_rmsnorm_strided_q8_g128_launch(", conv_start)
after_gdn = source.index("                w8a8_g128_gemm(y_gdn_q", gate_start)
orig_conv_scan = source[conv_start:after_gdn]
orig_gate = source[gate_start:after_gdn]

new_conv_scan = '''                if self.prefill_gdn_mode != "compact" and i in self.prefill_layers:
                    o_gdn = self._diag_gdn_prefill(gdn_packed, ba_buf, L, cs_sub,
                                                   self.ssm_states[slot][b0:b1], B, T)
                    if self.prefill_a16_gdn_out:
                        gdn_y_bf = torch.empty((N, d.lin_heads * d.lin_dv), device=dev, dtype=dt)
                        _check(
                            _bk_lib.gated_rmsnorm_strided_launch(
                                ptr(o_gdn), ptr(gdn_packed), ptr(L["norm_w"]), ptr(gdn_y_bf),
                                ctypes.c_int64(N * d.lin_heads), ctypes.c_int(_GDN_QKVZ_STRIDE),
                                ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                            ),
                            "gated_rmsnorm_strided_launch",
                        )
                        gdn_out_tmp = torch.empty_like(h)
                        w8a16_g128_gemm(gdn_y_bf, L["w_out_q"], L["w_out_sc"], gdn_out_tmp)
                        h.add_(gdn_out_tmp)
                        continue_out = True
                    else:
                        continue_out = False
''' + orig_gate + '''                else:
                    o_gdn = None
                    continue_out = False
''' + textwrap.indent(orig_conv_scan, "    ")
assert "                w8a8_g128_gemm(y_gdn_q, y_gdn_sc, L[\"w_out_q\"], L[\"w_out_sc_prefill\"], h, add_res=True)" in source
source = source[:conv_start] + new_conv_scan + source[after_gdn:]

old_gdn_out = '                w8a8_g128_gemm(y_gdn_q, y_gdn_sc, L["w_out_q"], L["w_out_sc_prefill"], h, add_res=True)'
new_gdn_out = '''                if continue_out:
                    pass
                elif self.prefill_a16_gdn_out and i in self.prefill_layers:
                    gdn_out_tmp = torch.empty_like(h)
                    gdn_y_bf = torch.empty((N, d.lin_heads * d.lin_dv), device=dev, dtype=dt)
                    if o_gdn is None:
                        _check(_bk_lib.conv1d_prefill_strided_launch(
                            ptr(gdn_packed), ptr(L["conv_w"]), ptr(qkv_c), ptr(cs_sub),
                            ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(C), ctypes.c_int(_GDN_QKVZ_STRIDE), s), "conv")
                        _check(_bk_lib.extract_ba_prefill_launch(
                            ptr(ba_buf), ptr(b_buf), ptr(a_buf),
                            ctypes.c_int64(N), ctypes.c_int(32), ctypes.c_int(0), ctypes.c_int(16), s), "ba")
                        o_gdn, _ = gdn_prefill_fast(qkv_c, a_buf, b_buf, L["A_log"], L["dt_bias"], S_out=self.ssm_states[slot][b0:b1])
                    _check(_bk_lib.gated_rmsnorm_strided_launch(
                        ptr(o_gdn), ptr(gdn_packed), ptr(L["norm_w"]), ptr(gdn_y_bf),
                        ctypes.c_int64(N * d.lin_heads), ctypes.c_int(_GDN_QKVZ_STRIDE),
                        ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s), "gnorm")
                    w8a16_g128_gemm(gdn_y_bf, L["w_out_q"], L["w_out_sc"], gdn_out_tmp)
                    h.add_(gdn_out_tmp)
                elif self.prefill_bf16_gdn_out and i in self.prefill_layers:
                    gdn_y_bf = torch.empty((N, d.lin_heads * d.lin_dv), device=dev, dtype=dt)
                    o_gdn = self._diag_gdn_prefill(gdn_packed, ba_buf, L, cs_sub,
                                                   self.ssm_states[slot][b0:b1], B, T) if self.prefill_gdn_mode != "compact" else None
                    if o_gdn is None:
                        o_gdn, _ = gdn_prefill_fast(qkv_c, a_buf, b_buf, L["A_log"], L["dt_bias"], S_out=self.ssm_states[slot][b0:b1])
                    raw = self.reference_model.layers[i]
                    o_f = o_gdn.view(N, d.lin_heads, d.lin_dv).float()
                    inv = torch.rsqrt(o_f.pow(2).mean(-1, keepdim=True) + eps)
                    z_f = gdn_packed[:, _GDN_Z_OFF:_GDN_Z_OFF + d.lin_heads * d.lin_dv].view(N, d.lin_heads, d.lin_dv).float()
                    y_unrot = (o_f * inv * L["norm_w"][None, None, :] * F.silu(z_f)).to(dt).view(N, -1)
                    h.add_(F.linear(y_unrot, self.raw_gdn_out[slot]))
                else:
                    w8a8_g128_gemm(y_gdn_q, y_gdn_sc, L["w_out_q"], L["w_out_sc_prefill"], h, add_res=True)'''
# Simpler: handle continue_out cleanly by skipping gated_rmsnorm_q8 if already done
source = source.replace(old_gdn_out, new_gdn_out, 1)

# 4) Attention QKV / O A16 or BF16 in prefill
old_attn_qkv = '                w8a8_g128_gemm(norm_q, norm_sc, L["w_qkv_q"], L["w_qkv_sc"], attn_packed)'
new_attn_qkv = '''                if self.prefill_a16_attn and i in self.prefill_layers:
                    # Need rotated BF16 input for attention layers (not always written when prev is attn).
                    _check(_bk_lib.rmsnorm_1024_launch(
                        ptr(h), ptr(L["in_norm_p1"]), ptr(norm_bf),
                        ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s), "rmsnorm_bf")
                    w8a16_g128_gemm(norm_bf, L["w_qkv_q"], L["w_qkv_sc"], attn_packed)
                elif self.prefill_bf16_attn_qkv and i in self.prefill_layers:
                    raw = self.reference_model.layers[i]
                    xr = rmsnorm_zc(h, raw["in_norm"], eps)
                    attn_packed.copy_(F.linear(xr, self.raw_attn_qkv[slot]))
                else:
                    w8a8_g128_gemm(norm_q, norm_sc, L["w_qkv_q"], L["w_qkv_sc"], attn_packed)'''
assert old_attn_qkv in source
source = source.replace(old_attn_qkv, new_attn_qkv, 1)

old_attn_out = '''                _check(
                    _bk_lib.attn_gate_epilogue_q8_g128_launch(
                        ptr(sdpa_out), ptr(attn_packed), ptr(out_attn_q), ptr(out_attn_sc),
                        ctypes.c_int(B), ctypes.c_int(T), s,
                    ),
                    "attn_gate_epilogue_q8_g128_launch",
                )
                w8a8_g128_gemm(out_attn_q, out_attn_sc, L["w_o_q"], L["w_o_sc_prefill"], h, add_res=True)'''
new_attn_out = '''                if self.prefill_bf16_attn_o and i in self.prefill_layers:
                    raw = self.reference_model.layers[i]
                    ag = attn_packed[:, :d.n_heads * 2 * d.head_dim].view(B, T, d.n_heads, 2, d.head_dim)[:, :, :, 1, :]
                    y_a = (sdpa_out.transpose(1, 2).contiguous() * torch.sigmoid(ag)).view(N, -1)
                    h.add_(F.linear(y_a, self.raw_attn_o[slot]))
                elif self.prefill_a16_attn and i in self.prefill_layers:
                    ag = attn_packed[:, :d.n_heads * 2 * d.head_dim].view(B, T, d.n_heads, 2, d.head_dim)[:, :, :, 1, :]
                    y_a = (sdpa_out.transpose(1, 2).contiguous() * torch.sigmoid(ag)).view(-1, 128)
                    y_rot = (y_a.float() @ self.h128_fp32).to(dt).view(N, -1)
                    tmp_o = torch.empty_like(h)
                    w8a16_g128_gemm(y_rot, L["w_o_q"], L["w_o_sc"], tmp_o)
                    h.add_(tmp_o)
                else:
                    _check(
                        _bk_lib.attn_gate_epilogue_q8_g128_launch(
                            ptr(sdpa_out), ptr(attn_packed), ptr(out_attn_q), ptr(out_attn_sc),
                            ctypes.c_int(B), ctypes.c_int(T), s,
                        ),
                        "attn_gate_epilogue_q8_g128_launch",
                    )
                    w8a8_g128_gemm(out_attn_q, out_attn_sc, L["w_o_q"], L["w_o_sc_prefill"], h, add_res=True)'''
assert old_attn_out in source
source = source.replace(old_attn_out, new_attn_out, 1)

# 5) MLP split: A16 (W8 weights, BF16 act), BF16 gate+up only, BF16 down only, or BF16 both
old_mlp = source[source.index("            # post_attention_layernorm") : source.index("            # Next layer input_layernorm")]
new_mlp = '''            if self.prefill_mlp_mode != "compact" and i in self.prefill_layers:
                raw = self.reference_model.layers[i]
                xm = rmsnorm_zc(h, raw["post_norm"], eps)
                if self.prefill_mlp_mode == "bf16_all":
                    ym = F.silu(F.linear(xm, raw["gate"])) * F.linear(xm, raw["up"])
                    h.add_(F.linear(ym, raw["down"]))
                elif self.prefill_mlp_mode == "a16_all":
                    xr = (xm.float().view(-1, 128) @ self.h128_fp32).to(dt).view(N, d.hidden)
                    gu_t = torch.empty((N, 2 * d.intermediate), device=dev, dtype=dt)
                    w8a16_g128_gemm(xr, L["w_gu_q"], L["w_gu_sc"], gu_t)
                    act_t = torch.empty((N, d.intermediate), device=dev, dtype=dt)
                    _check(_bk_lib.swiglu_packed_launch(ptr(gu_t), ptr(act_t), ctypes.c_int64(N), s), "swiglu")
                    dn_t = torch.empty_like(h)
                    w8a16_g128_gemm(act_t, L["w_dn_q"], L["w_dn_sc"], dn_t)
                    h.add_(dn_t)
                elif self.prefill_mlp_mode == "a16_down_only":
                    _check(
                        _bk_lib.rmsnorm_1024_q8_g128_launch(
                            ptr(h), ptr(L["post_norm_p1"]), ptr(norm_q), ptr(norm_sc), _NULL,
                            ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,
                        ),
                        "rmsnorm_post_q8",
                    )
                    w8a8_g128_mlp_swiglu_h128_q8(
                        norm_q, norm_sc, L["wg_q"], L["wg_sc_prefill"], L["wu_q"], L["wu_sc_prefill"],
                        self.h128_sign_bf, mlp_act_q, mlp_act_sc,
                    )
                    act_bf = (mlp_act_q.float().view(N, -1, 128) * mlp_act_sc[:, :, None]).view(N, d.intermediate).to(dt)
                    dn_t = torch.empty_like(h)
                    w8a16_g128_gemm(act_bf, L["w_dn_q"], L["w_dn_sc"], dn_t)
                    h.add_(dn_t)
                elif self.prefill_mlp_mode == "a16_gu_only":
                    xr = (xm.float().view(-1, 128) @ self.h128_fp32).to(dt).view(N, d.hidden)
                    gu_t = torch.empty((N, 2 * d.intermediate), device=dev, dtype=dt)
                    w8a16_g128_gemm(xr, L["w_gu_q"], L["w_gu_sc"], gu_t)
                    act_t = torch.empty((N, d.intermediate), device=dev, dtype=dt)
                    _check(_bk_lib.swiglu_packed_launch(ptr(gu_t), ptr(act_t), ctypes.c_int64(N), s), "swiglu")
                    # Quantize act_t back to Q8 g128
                    ag = act_t.float().view(N, -1, 128)
                    asc = ag.abs().amax(-1).clamp_min(1e-12) / 127.0
                    aq = (ag / asc[..., None]).round().clamp(-127, 127).to(torch.int8).view(N, d.intermediate)
                    w8a8_g128_gemm(aq, asc, L["w_dn_q"], L["w_dn_sc_prefill"], h, add_res=True)
                elif self.prefill_mlp_mode == "bf16_gu_only":
                    ym = (F.silu(F.linear(xm, raw["gate"])) * F.linear(xm, raw["up"]))
                    yr = (ym.float().view(-1, 128) @ self.h128_fp32).view(N, -1, 128)
                    asc = yr.abs().amax(-1).clamp_min(1e-12) / 127.0
                    aq = (yr / asc[..., None]).round().clamp(-127, 127).to(torch.int8).view(N, d.intermediate)
                    w8a8_g128_gemm(aq, asc, L["w_dn_q"], L["w_dn_sc_prefill"], h, add_res=True)
                elif self.prefill_mlp_mode == "bf16_down_only":
                    _check(
                        _bk_lib.rmsnorm_1024_q8_g128_launch(
                            ptr(h), ptr(L["post_norm_p1"]), ptr(norm_q), ptr(norm_sc), _NULL,
                            ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,
                        ),
                        "rmsnorm_post_q8",
                    )
                    w8a8_g128_mlp_swiglu_h128_q8(
                        norm_q, norm_sc, L["wg_q"], L["wg_sc_prefill"], L["wu_q"], L["wu_sc_prefill"],
                        self.h128_sign_bf, mlp_act_q, mlp_act_sc,
                    )
                    act_f = (mlp_act_q.float().view(N, -1, 128) * mlp_act_sc[:, :, None])
                    act_unrot = (act_f @ self.h128_fp32).view(N, d.intermediate).to(dt)
                    h.add_(F.linear(act_unrot, raw["down"]))
                elif self.prefill_mlp_mode == "bf16_gu_and_a16_down":
                    ym = (F.silu(F.linear(xm, raw["gate"])) * F.linear(xm, raw["up"]))
                    yr = (ym.float().view(-1, 128) @ self.h128_fp32).to(dt).view(N, d.intermediate)
                    dn_t = torch.empty_like(h)
                    w8a16_g128_gemm(yr, L["w_dn_q"], L["w_dn_sc"], dn_t)
                    h.add_(dn_t)
            else:
''' + textwrap.indent(old_mlp, "    ")
source = source.replace(old_mlp, new_mlp, 1)

# 6) Check unscaled BF16 activation roundtrip (W8A8 -> g64 / g32)
native["rmsnorm_zc"] = rmsnorm_zc
exec(source, native)
model.__class__ = native["Backbone"]
model.reference_model = reference_model
model.h128_fp32 = native["_make_hadamard_128"](model.device)
model.raw_qkv = [l["qkv"] for l in reference_model.layers if l["type"] == "linear_attention"]
model.raw_z = [weights[f"layers.{i}.linear_attn.in_proj_z.weight"] for i in model._gdn_layer_ids]
model.raw_ba = [torch.cat((l["b"], l["a"])) for l in reference_model.layers if l["type"] == "linear_attention"]
model.raw_gdn_out = [weights[f"layers.{i}.linear_attn.out_proj.weight"] for i in model._gdn_layer_ids]
model.raw_attn_o = [weights[f"layers.{i}.self_attn.o_proj.weight"] for i in model._attn_layer_ids]
model.raw_attn_qkv = [
    torch.cat([weights[f"layers.{i}.self_attn.q_proj.weight"],
               weights[f"layers.{i}.self_attn.k_proj.weight"],
               weights[f"layers.{i}.self_attn.v_proj.weight"]], dim=0)
    for i in model._attn_layer_ids
]

def diag_gdn_prefill(self, packed, ba, layer, conv, state, b, t):
    mode = self.prefill_gdn_mode
    raw = packed[:, :self.dims.conv_dim].view(b, t, -1)
    a = ba[:, 16:].view(b, t, 16)
    beta = ba[:, :16].view(b, t, 16)
    if mode == "ref_conv_only":
        values = torch.empty_like(raw)
        for st in range(0, b, 4):
            rs = slice(st, st + 4)
            v_c, cs = ops.conv1d_prefill(raw[rs], layer["conv_w"])
            values[rs].copy_(v_c)
            conv[rs].copy_(cs)
        out, _ = native["gdn_prefill_fast"](values, a, beta, layer["A_log"], layer["dt_bias"], S_out=state)
        return out
    elif mode == "ref_scan_only":
        values = torch.empty_like(raw)
        s = native["stream"]()
        native["_check"](native["_bk_lib"].conv1d_prefill_strided_launch(
            native["ptr"](packed), native["ptr"](layer["conv_w"]), native["ptr"](values), native["ptr"](conv),
            ctypes.c_int(b), ctypes.c_int(t), ctypes.c_int(self.dims.conv_dim), ctypes.c_int(8192), s), "conv")
        out = raw.new_empty(b, t, 16, 128)
        for st in range(0, b, 4):
            rs = slice(st, st + 4)
            o_c, ss = ops.gdn_prefill(values[rs], a[rs], beta[rs], layer["A_log"], layer["dt_bias"])
            out[rs].copy_(o_c)
            state[rs].copy_(ss)
        return out
    elif mode == "fast_unfused_bt32":
        values = torch.empty_like(raw)
        s = native["stream"]()
        native["_check"](native["_bk_lib"].conv1d_prefill_strided_launch(
            native["ptr"](packed), native["ptr"](layer["conv_w"]), native["ptr"](values), native["ptr"](conv),
            ctypes.c_int(b), ctypes.c_int(t), ctypes.c_int(self.dims.conv_dim), ctypes.c_int(8192), s), "conv")
        out, _ = native["gdn_prefill_fast"](values, a, beta, layer["A_log"], layer["dt_bias"], bt=32, bv=64, ns3=2, S_out=state)
        return out
    elif mode == "fast_unfused_bt64":
        values = torch.empty_like(raw)
        s = native["stream"]()
        native["_check"](native["_bk_lib"].conv1d_prefill_strided_launch(
            native["ptr"](packed), native["ptr"](layer["conv_w"]), native["ptr"](values), native["ptr"](conv),
            ctypes.c_int(b), ctypes.c_int(t), ctypes.c_int(self.dims.conv_dim), ctypes.c_int(8192), s), "conv")
        out, _ = native["gdn_prefill_fast"](values, a, beta, layer["A_log"], layer["dt_bias"], bt=64, bv=64, ns3=1, S_out=state)
        return out
    raise ValueError(mode)

model.__class__._diag_gdn_prefill = diag_gdn_prefill

ALL = set(range(24))
configs = {
    # Baseline check
    "compact": {},
    # Rerank margin sweeps (ZERO prefill cost, tiny decode cost!)
    "w8_margin_2.0": {"w8_margin": 2.0},
    "w8_margin_2.5": {"w8_margin": 2.5},
    "w8_margin_3.5": {"w8_margin": 3.5},
    "w6_margin_5.5": {"w6_margin": 5.5},
    "w6_margin_5.5_w8_2.5": {"w6_margin": 5.5, "w8_margin": 2.5},
    "w6_margin_7.5_w8_3.5": {"w6_margin": 7.5, "w8_margin": 3.5},
    # A8 vs W8 in prefill
    "prefill_a16_mlp": {"prefill_mlp_mode": "a16_all"},
    "prefill_a16_mlp_gu": {"prefill_mlp_mode": "a16_gu_only"},
    "prefill_a16_mlp_down": {"prefill_mlp_mode": "a16_down_only"},
    "prefill_a16_gdn_qkvz": {"prefill_a16_gdn_qkvz": True},
    "prefill_a16_gdn_out": {"prefill_a16_gdn_out": True},
    "prefill_a16_attn": {"prefill_a16_attn": True},
    "prefill_a16_all": {"prefill_mlp_mode": "a16_all", "prefill_a16_gdn_qkvz": True,
                        "prefill_a16_gdn_out": True, "prefill_a16_attn": True},
    # MLP BF16 split
    "prefill_bf16_mlp_gu": {"prefill_mlp_mode": "bf16_gu_only"},
    "prefill_bf16_mlp_down": {"prefill_mlp_mode": "bf16_down_only"},
    # Attention BF16 split
    "prefill_bf16_attn_qkv": {"prefill_bf16_attn_qkv": True},
    "prefill_bf16_attn_o": {"prefill_bf16_attn_o": True},
    # GDN math split
    "prefill_gdn_ref_conv": {"prefill_gdn_mode": "ref_conv_only"},
    "prefill_gdn_ref_scan": {"prefill_gdn_mode": "ref_scan_only"},
    "prefill_gdn_unfused_bt32": {"prefill_gdn_mode": "fast_unfused_bt32"},
    "prefill_gdn_unfused_bt64": {"prefill_gdn_mode": "fast_unfused_bt64"},
    # Layer ranges for BF16 MLP
    "prefill_bf16_mlp_0_3": {"prefill_mlp_mode": "bf16_all", "prefill_layers": set(range(0, 4))},
    "prefill_bf16_mlp_0_7": {"prefill_mlp_mode": "bf16_all", "prefill_layers": set(range(0, 8))},
    "prefill_bf16_mlp_8_15": {"prefill_mlp_mode": "bf16_all", "prefill_layers": set(range(8, 16))},
    "prefill_bf16_mlp_16_23": {"prefill_mlp_mode": "bf16_all", "prefill_layers": set(range(16, 24))},
    "prefill_bf16_mlp_20_23": {"prefill_mlp_mode": "bf16_all", "prefill_layers": set(range(20, 24))},
    "prefill_bf16_mlp_0_1_22_23": {"prefill_mlp_mode": "bf16_all", "prefill_layers": {0, 1, 22, 23}},
    "prefill_bf16_mlp_0_only": {"prefill_mlp_mode": "bf16_all", "prefill_layers": {0}},
    "prefill_bf16_mlp_23_only": {"prefill_mlp_mode": "bf16_all", "prefill_layers": {23}},
    # Also test attention layers / subset
    "prefill_bf16_attn_0_1": {"prefill_bf16_attn_qkv": True, "prefill_bf16_attn_o": True, "prefill_layers": {3, 7}},
    "prefill_bf16_attn_4_5": {"prefill_bf16_attn_qkv": True, "prefill_bf16_attn_o": True, "prefill_layers": {19, 23}},
    "prefill_bf16_gdn_out": {"prefill_bf16_gdn_out": True},
    "prefill_bf16_gdn_qkvz": {"prefill_bf16_gdn_qkvz": True},
}

result_path = Path("experiments/results/prefill25_diag.json")
report = json.loads(result_path.read_text()) if ("--resume" in sys.argv and result_path.exists()) else {}
only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None

for label, cfg in configs.items():
    if only is not None and label not in only:
        continue
    if label in report:
        continue
    model._release_workspace()
    model.w6_margin = cfg.get("w6_margin", 3.5)
    model.w8_margin = cfg.get("w8_margin", 1.0)
    model.prefill_layers = cfg.get("prefill_layers", ALL)
    model.prefill_mlp_mode = cfg.get("prefill_mlp_mode", "compact")
    model.prefill_gdn_mode = cfg.get("prefill_gdn_mode", "compact")
    for fl in ("prefill_a16_gdn_qkvz", "prefill_a16_gdn_out", "prefill_bf16_gdn_qkvz",
               "prefill_bf16_gdn_out", "prefill_a16_attn", "prefill_bf16_attn_qkv", "prefill_bf16_attn_o"):
        setattr(model, fl, cfg.get(fl, False))
    res = evaluate(model)
    res["dev_decode"] = to_metrics([r for r in res["rows"] if r["set"] == "dev" and r["phase"] == "decode"])
    res["dev_prefill"] = to_metrics([r for r in res["rows"] if r["set"] == "dev" and r["phase"] == "prefill"])
    report[label] = res
    d, st = res["dev"], res["stress"]
    print(f"{label:28s} devKL={d['kl']:.6f} dMiss={d['misses']:2d} stKL={st['kl']:.6f} sMiss={st['misses']:2d}", flush=True)
    result_path.write_text(json.dumps(report, indent=2) + "\n")
    model._release_workspace()
    torch.cuda.empty_cache()
