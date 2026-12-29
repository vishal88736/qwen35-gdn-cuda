"""Isolated compact-backbone precision and compression probes."""
from pathlib import Path
import json
import sys
import textwrap
import torch
import torch.nn.functional as F
from gdnbench.reference import prepare

# Collect the same reference logits and use the same two evaluation sets.
helpers = Path("experiments/kl22.py").read_text()
exec(helpers[:helpers.index("report = {}")])
path = BUILDS["compact21"]
sub = load_submission(str(path))
native = vars(sys.modules["backbone"]).copy()
model = sub.backbone(dict(weights), dims)
h128 = native["_make_hadamard_128"](model.device)
source = (path / "backbone.py").read_text()
source = source[source.index("class Backbone:"):]
source = source.replace(
    '        self.pos_buf = torch.empty((1,), device=dev, dtype=torch.int32)',
    '''        if self.keep_fp32:
            self.ssm_states = [torch.empty_like(state, dtype=torch.float32) for state in self.ssm_states]
        self.pos_buf = torch.empty((1,), device=dev, dtype=torch.int32)''',
)
prefill, decode = source.split("    def _decode_step_body(", 1)
prefill = prefill.replace(
    "        if B <= 4:\n            _check(\n                _bk_lib.w8g128_gemm_a16_launch(",
    '''        if self.in_decode and w_q.data_ptr() in self.alt_weights:
            weight, undo_rotation = self.alt_weights[w_q.data_ptr()]
            if undo_rotation:
                x = self._undo_rotation(x)
            torch.mm(x, weight.T, out=out)
            return
        if B <= 4:
            _check(
                _bk_lib.w8g128_gemm_a16_launch(''',
)
decode = decode.replace(
    '''                if use_w8a8:
                    w8a8_g128_gemm(nq, nsc, L["w_qkvz_q"], L["w_qkvz_sc"], self.gdn_packed)''',
    '''                if L["w_qkvz_q"].data_ptr() in self.alt_weights:
                    self._decode_lin(norm_buf, L["w_qkvz_q"], L["w_qkvz_sc"], self.gdn_packed, B, _GDN_QKVZ_STRIDE, H, s)
                    ba = self.raw_ba[slot] if self.unrotated else L["w_ba"]
                    torch.mm(norm_buf, ba.T, out=self.ba_buf)
                elif use_w8a8:
                    w8a8_g128_gemm(nq, nsc, L["w_qkvz_q"], L["w_qkvz_sc"], self.gdn_packed)''',
)
decode = decode.replace(
    '                elif B == 1:\n                    lo, hi, sc = L["proj6"]\n'
    '                    _check(\n                        _bk_lib.w6a16_g128_lm_gemv_launch(',
    '                elif B == 1 and L["w_qkv_q"].data_ptr() not in self.alt_weights:\n'
    '                    lo, hi, sc = L["proj6"]\n'
    '                    _check(\n                        _bk_lib.w6a16_g128_lm_gemv_launch(',
)
decode = decode.replace(
    '                if self.win_k is not None:\n',
    '''                if self.reference_gdn:
                    self._reference_gdn_step(L, B, s)
                    self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)
                elif self.win_k is not None:
''', 1,
)
decode = decode.replace(
    "ptr(norm_buf),\n                    ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(1), s,",
    "ptr(norm_buf),\n                    ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(not self.unrotated), s,",
)
decode = decode.replace(
    "ptr(L[\"post_norm_p1\"]), ptr(norm_buf),\n                        ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(1), s,",
    "ptr(L[\"post_norm_p1\"]), ptr(norm_buf),\n                        ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(not self.unrotated), s,",
)
decode = decode.replace("rot_next = 1 if (i + 1 < n_layers) else 0",
                        "rot_next = int(i + 1 < n_layers and not self.unrotated)")
i = decode.index("                _check(\n                    _bk_lib.swiglu_packed_launch")
j = decode.index("                self._decode_lin(self.mlp_act", i)
decode = decode[:i] + '''                if self.unrotated:
                    gate, up = self.mlp_gu.chunk(2, dim=-1)
                    self.mlp_act.copy_(F.silu(gate) * up)
                else:
'''+ textwrap.indent(decode[i:j], "    ") + decode[j:]
decode = decode.replace("        if self.win_pos is not None:\n",
                        "        if self.win_pos is not None and not self.reference_gdn:\n")
decode = decode.replace(
    "        self.decode_ids_buf.copy_(input_ids)\n",
    "        self.in_decode = True\n        self.decode_ids_buf.copy_(input_ids)\n"
    "        if self.reference_gdn:\n            self._decode_step_body()\n            return self.decode_logits_buf\n",
)
assert "if self.reference_gdn:" in decode and decode.count("not self.unrotated") == 3
exec(prefill + "    def _decode_step_body(" + decode, native)
model.__class__ = native["Backbone"]
compiled_prefill = model.__class__.prefill

def reference_seed(self, ids, max_len, fields, cache):
    """Translate a reference prefill cache into the compact decoder's own cache formats."""
    self._ensure_workspace(ids.shape[0], max_len)
    T = ids.shape[1]
    assert cache.length == T
    for slot, layer in enumerate(self._gdn_layer_ids):
        if "ssm" in fields:
            self.ssm_states[slot].copy_(cache.ssm[layer])
        if "conv" in fields:
            self.conv_states[slot].copy_(cache.conv[layer])
    def pack(src, dst, scales):
        groups = src[:, :, :T].to(dst.device).unflatten(-1, (4, 64)).float()
        scale = (groups.abs().amax(-1).clamp_min(1e-12) / 127.).to(torch.bfloat16)
        q = (groups / scale.float().clamp_min(1e-30)[..., None]).round().clamp(-127, 127)
        dst[:, :, :T].copy_(q.flatten(-2))
        scales[:, :, :T].copy_(scale)
    if "kv" in fields:
        for slot, layer in enumerate(self._attn_layer_ids):
            pack(cache.k[layer], self.cache_k[slot], self.cache_k_sc[slot])
            pack(cache.v[layer], self.cache_v[slot], self.cache_v_sc[slot])
    self.pos_buf.fill_(T)
    if self.win_pos is not None:
        self.win_pos.zero_()

def prefill(self, ids, max_len):
    self.in_decode = False
    if self.seed_bf16:
        fields = ("ssm", "conv", "kv") if self.seed_bf16 is True else self.seed_bf16
        self._release_workspace()
        reference_logits = self.ref_backbone.prefill(ids, max_len)
        cache = self.ref_backbone.cache
        if self.seed_bf16 is True:
            logits = reference_logits
        else:
            for name in ("ssm", "conv", "k", "v"):
                values = getattr(cache, name)
                for layer, data in values.items():
                    values[layer] = data.cpu()
            del data
            torch.cuda.empty_cache()
            logits = compiled_prefill(self, ids, max_len)
        reference_seed(self, ids, max_len, fields, cache)
        self.ref_backbone.cache = None
    else:
        logits = compiled_prefill(self, ids, max_len)
        if self.reference_gdn and not self.keep_fp32:
            self.ssm_states = [state.float() for state in self.ssm_states]
    return logits

def reference_gdn_step(self, layer, batch, stream_handle):
    ptr, ctypes = native["ptr"], native["ctypes"]
    lib = native["_bk_lib"]
    check = native["_check"]
    slot = layer["slot"]
    check(lib.conv1d_decode_strided_launch(
        ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(layer["conv_w"]), ptr(self.q1_buf),
        ctypes.c_int(batch), ctypes.c_int(self.dims.conv_dim), ctypes.c_int(8192), stream_handle,
    ), "diagnostic causal convolution")
    a, b = self.ba_buf[:, 16:], self.ba_buf[:, :16]
    q, k, v, g, beta = prepare(self.q1_buf, a, b, layer["A_log"], layer["dt_bias"])
    state = self.ssm_states[slot]
    assert state.dtype == torch.float32
    # Same FP32 recurrence as gdnbench.reference.gdn_decode. Explicit reductions avoid changing TF32 flags.
    state.mul_(g.exp()[..., None, None])
    prediction = (state * k[..., None]).sum(-2)
    delta = (v - prediction) * beta[..., None]
    state.add_(k[..., None] * delta[..., None, :])
    self.gdn_o.copy_((state * q[..., None]).sum(-2).view_as(self.gdn_o))
    check(lib.gated_rmsnorm_strided_launch(
        ptr(self.gdn_o), ptr(self.gdn_packed), ptr(layer["norm_w"]), ptr(self.gdn_y),
        ctypes.c_int64(batch * 16), ctypes.c_int(8192), ctypes.c_int(6144),
        ctypes.c_float(self.eps), stream_handle,
    ), "diagnostic gated RMSNorm")

model.__class__.prefill = prefill
model.__class__._reference_gdn_step = reference_gdn_step
model.__class__._undo_rotation = lambda self, x: ((x.float().view(-1,128) @ h128).view_as(x)).to(x.dtype)
model.ref_backbone = SlotBackbone(weights, dims, baseline_slots())
model.raw_ba = []
report = {}
output_path = Path("experiments/results/kl23.json")

def run(name, *, seed=False, recurrence=False, keep_fp32=False, unrotated=False, alternatives=None):
    model._release_workspace()
    model.seed_bf16 = seed
    model.reference_gdn = recurrence
    model.keep_fp32 = keep_fp32
    model.unrotated = unrotated
    model.alt_weights = alternatives or {}
    result = evaluate(model)
    result["dev_decode"] = to_metrics([row for row in result["rows"] if row["set"] == "dev" and row["phase"] == "decode"])
    result["dev_prefill"] = to_metrics([row for row in result["rows"] if row["set"] == "dev" and row["phase"] == "prefill"])
    report[name] = result
    print(name, {key: value for key, value in result.items() if key != "rows"})
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    model._release_workspace()
    model.alt_weights = {}

def body_weights(i, layer):
    prefix = f"layers.{i}."
    def get(*names):
        values = [weights[prefix + name] for name in names]
        return values[0] if len(values) == 1 else torch.cat(values)
    yield "w_gu_q", get("mlp.gate_proj.weight", "mlp.up_proj.weight"), False
    yield "w_dn_q", get("mlp.down_proj.weight"), False
    if layer["type"] == "linear_attention":
        yield "w_qkvz_q", get("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"), False
        yield "w_out_q", get("linear_attn.out_proj.weight"), True
    else:
        yield "w_qkv_q", get("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"), False
        yield "w_o_q", get("self_attn.o_proj.weight"), True

if "--seed-components" in sys.argv:
    output_path = Path("experiments/results/kl23_seed.json")
    for fields in (("ssm",), ("conv",), ("kv",), ("ssm","conv")):
        run("reference_seed_" + "_".join(fields), seed=fields)
    sys.exit(0)

run("original")
run("reference_prefill_seed", seed=True)
run("fp32_recurrence_from_fp16_seed", recurrence=True)
run("fp32_recurrence_from_fp32_seed", recurrence=True, keep_fp32=True)
unrotated = {}
for i, layer in enumerate(model.layers):
    for key, weight, undo in body_weights(i, layer):
        unrotated[layer[key].data_ptr()] = (weight, undo)
    if layer["type"] == "linear_attention":
        p = f"layers.{i}.linear_attn.in_proj_"
        model.raw_ba.append(torch.cat([weights[p + "b.weight"], weights[p + "a.weight"]]))
run("bf16_decode_unrotated_weights_and_activations", unrotated=True, alternatives=unrotated)
del unrotated
model.raw_ba.clear()
torch.cuda.empty_cache()

def lowbit_weight(weight, bits):
    # Store integer codes for each group during the fit. Reconstruct once to BF16 for the numerical probe.
    # W6 uses the existing H128 split grid. W4 uses H128 with two scales per rotated block.
    group, limit = {6: (128, 31), 4: (64, 7)}[bits]
    result = torch.empty_like(weight)
    for start in range(0, len(weight), 1024):
        w = weight[start:start+1024].float().view(-1,128) @ h128
        w = w.view(-1, group)
        scale = native["_refine_scale"](w, limit).half().float().clamp_min(1e-30)[:, None]
        codes = (w / scale).round().clamp(-limit, limit+1).to(torch.int8)
        result[start:start+1024].copy_((codes.float()*scale).view(-1, weight.shape[1]))
    return result

for bits in (6, 4):
    for family in ("gate_up", "down", "both"):
        alternatives = {}
        for i in range(8,16):
            layer = model.layers[i]
            root = f"layers.{i}.mlp."
            if family in ("gate_up", "both"):
                weight = torch.cat([weights[root + "gate_proj.weight"], weights[root + "up_proj.weight"]])
                alternatives[layer["w_gu_q"].data_ptr()] = (lowbit_weight(weight, bits), False)
            if family in ("down", "both"):
                alternatives[layer["w_dn_q"].data_ptr()] = (lowbit_weight(weights[root + "down_proj.weight"], bits), False)
        run(f"w{bits}_middle_{family}", alternatives=alternatives)
        del alternatives
        torch.cuda.empty_cache()
