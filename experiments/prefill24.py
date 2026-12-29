"""Replace one prefill component at a time in the isolated compact backbone."""
from pathlib import Path
import json
import sys
import textwrap
import torch
import torch.nn.functional as F
from gdnbench import reference as ops
from gdnbench.model import Cache, rmsnorm_zc

helpers = Path("experiments/kl22.py").read_text()
exec(helpers[:helpers.index("report = {}")])

path = BUILDS["compact21"]
sub = load_submission(str(path))
native = vars(sys.modules["backbone"]).copy()
model = sub.backbone(dict(weights), dims)
reference_model = SlotBackbone(weights, dims, baseline_slots()).model

source = (path / "backbone.py").read_text()
source = source[source.index("class Backbone:"):]
i = source.index("                _check(\n                    _bk_lib.conv1d_prefill_strided_launch(")
j = source.index("                w8a8_g128_gemm(y_gdn_q", i)
compact = source[i:j]
gate_start = compact.index("                    _check(\n                        _bk_lib.gated_rmsnorm_strided_q8_g128_launch(")
gate = compact[gate_start:]
source = source[:i] + '''                if self.reference_math:
                    o_gdn = self._reference_gdn_prefill(gdn_packed, ba_buf, L, cs_sub,
                                                        self.ssm_states[slot][b0:b1], B, T)
'''+ gate + '''                else:
'''+ textwrap.indent(compact, "    ") + source[j:]
i = source.index('                w8a8_g128_gemm(norm_q, norm_sc, L["w_qkvz_q"]')
j = source.index("                if self.reference_math:", i)
source = source[:i] + '''                if self.reference_input:
                    raw = self.reference_model.layers[i]
                    x = rmsnorm_zc(h, raw["in_norm"], eps)
                    F.linear(x, self.raw_qkv[slot]).reshape(B, T, C)
                    gdn_packed[:, :C].copy_(F.linear(x, self.raw_qkv[slot]))
                    ba_buf.copy_(F.linear(x, self.raw_ba[slot]))
                    # Preserve the original W8A8 Z gate used after recurrence.
                    n_z = gdn_packed.shape[1] - C
                    w8a8_g128_gemm(norm_q, norm_sc, L["w_qkvz_q"][C:], L["w_qkvz_sc"][C:],
                                   gdn_packed[:, C:C+n_z])
                else:
'''+ textwrap.indent(source[i:j], "    ") + source[j:]
source = source.replace('                    F.linear(x, self.raw_qkv[slot]).reshape(B, T, C)\n','')
i = source.index("                ck_sub =")
j = source.index("            # post_attention_layernorm", i)
source = source[:i] + '''                if self.reference_attention:
                    h.add_(self._reference_attention_prefill(i, h, b0, T))
                else:
'''+ textwrap.indent(source[i:j], "    ") + source[j:]
i = source.index("            # post_attention_layernorm")
j = source.index("            # Next layer input_layernorm", i)
source = source[:i] + '''            if self.reference_mlp:
                raw = self.reference_model.layers[i]
                x = rmsnorm_zc(h, raw["post_norm"], eps)
                y = F.silu(F.linear(x, raw["gate"])) * F.linear(x, raw["up"])
                h.add_(F.linear(y, raw["down"]))
            else:
'''+ textwrap.indent(source[i:j], "    ") + source[j:]
native["rmsnorm_zc"] = rmsnorm_zc
exec(source, native)
model.__class__ = native["Backbone"]
model.reference_model = reference_model

def reference_gdn_prefill(self, packed, ba, layer, conv, state, b, t):
    # Reference workspaces are per independent sequence. Keep peak VRAM bounded.
    raw = packed[:, :self.dims.conv_dim].view(b,t,-1)
    output = raw.new_empty(b,t,self.dims.lin_heads,self.dims.lin_dv)
    a = ba[:,16:].view(b,t,16)
    beta = ba[:,:16].view(b,t,16)
    for start in range(0,b,4):
        rows = slice(start,start+4)
        values, conv_state = ops.conv1d_prefill(raw[rows], layer["conv_w"])
        out, ssm = ops.gdn_prefill(values, a[rows], beta[rows], layer["A_log"], layer["dt_bias"])
        conv[rows].copy_(conv_state)
        state[rows].copy_(ssm)
        output[rows].copy_(out)
    return output

def reference_attention_prefill(self, i, stream, b0, t):
    m = self.reference_model
    layer = m.layers[i]
    slot = self.layers[i]["slot"]
    d = self.dims
    b = len(stream)//t
    shape = (b, d.n_kv_heads, t, d.head_dim)
    cache = Cache(b,t,k={i:stream.new_empty(shape)},v={i:stream.new_empty(shape)})
    x = rmsnorm_zc(stream, layer["in_norm"], self.eps).view(b,t,d.hidden)
    y = m._attn(i, layer, x, cache, self.cos_cache[:t], self.sin_cache[:t], 0, False)
    for value, dest, scales in ((cache.k[i],self.cache_k[slot],self.cache_k_sc[slot]),
                                (cache.v[i],self.cache_v[slot],self.cache_v_sc[slot])):
        grouped = value.unflatten(-1,(4,64)).float()
        sc = (grouped.abs().amax(-1).clamp_min(1e-12) / 127.).to(torch.bfloat16)
        q = (grouped / sc.float().clamp_min(1e-30)[...,None]).round().clamp(-127,127)
        dest[b0:b0+b,:,:t].copy_(q.flatten(-2))
        scales[b0:b0+b,:,:t].copy_(sc)
    return y.view(-1,d.hidden)

model.__class__._reference_gdn_prefill = reference_gdn_prefill
model.__class__._reference_attention_prefill = reference_attention_prefill
model.raw_qkv = [layer["qkv"] for layer in reference_model.layers if layer["type"]=="linear_attention"]
model.raw_ba = [torch.cat((layer["b"],layer["a"])) for layer in reference_model.layers if layer["type"]=="linear_attention"]

result_path = Path("experiments/results/prefill24.json")
report = json.loads(result_path.read_text()) if "--resume" in sys.argv else {}
for label, flags in {
    "compact": (),
    "reference_conv_and_scan": ("math",),
    "bf16_gdn_qkv_ba": ("input",),
    "bf16_mlp": ("mlp",),
    "bf16_attention": ("attention",),
    "bf16_mlp_and_attention": ("mlp","attention"),
}.items():
    if label in report:
        continue
    model._release_workspace()
    for flag in ("math","input","mlp","attention"):
        setattr(model, f"reference_{flag}", flag in flags)
    result = evaluate(model)
    result["dev_decode"] = to_metrics([row for row in result["rows"] if row["set"]=="dev" and row["phase"]=="decode"])
    result["dev_prefill"] = to_metrics([row for row in result["rows"] if row["set"]=="dev" and row["phase"]=="prefill"])
    report[label] = result
    print(label, {key: value for key,value in result.items() if key!="rows"})
    result_path.write_text(json.dumps(report,indent=2)+"\n")
    model._release_workspace()
    torch.cuda.empty_cache()
