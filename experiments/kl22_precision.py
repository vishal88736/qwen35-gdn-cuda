"""Restore BF16 attention or selected decode weights with the compact backbone held fixed."""
from pathlib import Path
import textwrap
import sys

# Share reference collection and the identical KL reduction with the first diagnostic.
original = Path("experiments/kl22.py").read_text()
exec(original[:original.index("report = {}")])
path = BUILDS["compact21"]
sub = load_submission(str(path))
namespace = vars(sys.modules["backbone"]).copy()
model = sub.backbone(dict(weights), dims)
instrument(path, model, namespace)

source = (path / "backbone.py").read_text()
source = source[source.index("class Backbone:"):]
source = source.replace("use_sage = T >= 128", "use_sage = T >= 128 and not self.bf16_attention")
source = source.replace(
    "                _check(\n                    _bk_lib.attn_gate_epilogue_q8_g128_launch(",
    "                if self.bf16_attention:\n"
    "                    self.bf_k[slot][b0:b1, :, :T].copy_(k_tmp)\n"
    "                    self.bf_v[slot][b0:b1, :, :T].copy_(v_tmp)\n"
    "                _check(\n                    _bk_lib.attn_gate_epilogue_q8_g128_launch(",
)
source = source.replace(
    "        norm_last = torch.empty((B, d.hidden), device=dev, dtype=dt)",
    "        if self.bf16_attention:\n"
    "            self.bf_k = [torch.empty_like(k, dtype=dt) for k in self.cache_k]\n"
    "            self.bf_v = [torch.empty_like(v, dtype=dt) for v in self.cache_v]\n"
    "            self.host_pos = T\n"
    "        norm_last = torch.empty((B, d.hidden), device=dev, dtype=dt)",
)
i = source.index("                _check(\n                    _bk_lib.attn_prep_decode_q8_launch(")
j = source.index("                self._decode_lin(self.attn_out", i)
source = (source[:i] + "                if self.bf16_attention:\n"
          "                    self._bf16_attention_step(L, B, s)\n"
          "                else:\n" + textwrap.indent(source[i:j], "    ") + source[j:])
source = source.replace(
    "        self.decode_ids_buf.copy_(input_ids)\n",
    "        self.decode_ids_buf.copy_(input_ids)\n"
    "        if self.bf16_attention:\n"
    "            self._decode_step_body()\n"
    "            self.host_pos += 1\n"
    "            return self.decode_logits_buf\n",
)
i = source.index("    def _decode_lin(")
j = source.index("        if B <= 4:", i)
source = source[:j] + (
    "        exact = self.exact_weights.get(w_q.data_ptr())\n"
    "        if exact is not None:\n"
    "            torch.mm(x, exact.T, out=out)\n"
    "            return\n"
) + source[j:]
source = source.replace(
    '                elif B == 1:\n                    lo, hi, sc = L["proj6"]',
    '                elif L["w_qkvz_q"].data_ptr() in self.exact_weights:\n'
    '                    self._decode_lin(norm_buf, L["w_qkvz_q"], L["w_qkvz_sc"], self.gdn_packed, B, _GDN_QKVZ_STRIDE, H, s)\n'
    '                    torch.mm(norm_buf, L["w_ba_t"], out=self.ba_buf)\n'
    '                elif B == 1:\n                    lo, hi, sc = L["proj6"]', 1)
i = source.index('                elif B == 1:\n                    lo, hi, sc = L["proj6"]',
                 source.index('                slot = L["slot"]\n                if use_w8a8:\n                    w8a8_g128_gemm(nq, nsc, L["w_qkv_q"]'))
source = source[:i] + source[i:].replace(
    '                elif B == 1:', '                elif B == 1 and L["w_qkv_q"].data_ptr() not in self.exact_weights:', 1)
exec(source, namespace)
model.__class__ = namespace["Backbone"]

def bf16_attention_step(self, layer, batch, cuda_stream):
    slot = layer["slot"]
    pos = self.host_pos
    query = self.attn_q.view(batch, 8, 1, 256)
    # The existing causal prefill preparation also handles a single position.
    key = torch.empty((batch, 2, 1, 256), dtype=self.dtype, device=self.device)
    value = torch.empty_like(key)
    q_scratch = torch.empty_like(key, dtype=torch.int8)
    k_scale = torch.empty((batch, 2, 1, 4), dtype=self.dtype, device=self.device)
    v_scratch = torch.empty_like(q_scratch)
    v_scale = torch.empty_like(k_scale)
    ptr, ctypes = namespace["ptr"], namespace["ctypes"]
    launch = namespace["_bk_lib"].attn_prep_prefill_q8_launch
    namespace["_check"](launch(
        ptr(self.attn_packed), ptr(layer["q_norm_p1"]), ptr(layer["k_norm_p1"]),
        ptr(self.cos_cache[pos:pos+1]), ptr(self.sin_cache[pos:pos+1]),
        ptr(query), ptr(key), ptr(value), ptr(q_scratch), ptr(k_scale), ptr(v_scratch), ptr(v_scale),
        ctypes.c_int(batch), ctypes.c_int(1), ctypes.c_int(1), ctypes.c_float(self.eps), cuda_stream,
    ), "BF16 diagnostic attention preparation")
    self.bf_k[slot][:, :, pos:pos+1].copy_(key)
    self.bf_v[slot][:, :, pos:pos+1].copy_(value)
    output = torch.nn.functional.scaled_dot_product_attention(
        query, self.bf_k[slot][:, :, :pos+1], self.bf_v[slot][:, :, :pos+1],
        enable_gqa=True, scale=0.0625,
    )
    gate = self.attn_packed[:, :4096].reshape(batch, 8, 512)[..., 256:]
    gated = (output.squeeze(2).float() * gate.float().sigmoid()).view(batch, 16, 128)
    self.attn_out.copy_((gated @ self.diagnostic_hadamard).reshape(batch, 2048))

model.__class__._bf16_attention_step = bf16_attention_step
model.diagnostic_hadamard = namespace["_make_hadamard_128"](model.device)
model.bf16_attention = True
model.exact_weights = {}
by_layer_group = "--layer-groups" in sys.argv
result_path = Path("experiments/results/kl22_groups.json" if by_layer_group
                   else "experiments/results/kl22_precision.json")
report = {}

def run(label):
    model._release_workspace()
    data = evaluate(model)
    report[label] = data
    print(label, {key: value for key, value in data.items() if key != "rows"})
    result_path.write_text(json.dumps(report, indent=2) + "\n")

if not by_layer_group:
    run("bf16_attention")
model.bf16_attention = False
model.bf_k = model.bf_v = None
rot = namespace["_rotate_bf16"]
configs = [(family, 0, 24) for family in ("mlp", "gdn_projection", "attention_projection", "all_decode_weights")]
if by_layer_group:
    configs = [(family, start, start+8) for family in ("mlp", "gdn_projection") for start in (0, 8, 16)]
for family, first, end in configs:
    exact = {}
    for i, layer in enumerate(model.layers):
        if not first <= i < end:
            continue
        prefix = f"layers.{i}."
        def add(key, names):
            raw = weights[prefix + names[0]] if len(names) == 1 else torch.cat([weights[prefix + name] for name in names])
            exact[layer[key].data_ptr()] = rot(raw, model.diagnostic_hadamard)
        if family in ("mlp", "all_decode_weights"):
            add("w_gu_q", ["mlp.gate_proj.weight", "mlp.up_proj.weight"])
            add("w_dn_q", ["mlp.down_proj.weight"])
        if family in ("gdn_projection", "all_decode_weights") and layer["type"] == "linear_attention":
            add("w_qkvz_q", ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"])
            add("w_out_q", ["linear_attn.out_proj.weight"])
        if family in ("attention_projection", "all_decode_weights") and layer["type"] == "full_attention":
            add("w_qkv_q", ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"])
            add("w_o_q", ["self_attn.o_proj.weight"])
    model.exact_weights = exact
    run(f"bf16_decode_{family}" + (f"_{first}-{end-1}" if by_layer_group else ""))
    model.exact_weights = {}
    del exact
    torch.cuda.empty_cache()
