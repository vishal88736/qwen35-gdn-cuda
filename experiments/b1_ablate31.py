"""B1 sensitivity audit, from ada-lab, no changes to submission or evaluator."""
import json, sys, textwrap
from pathlib import Path
import torch
from gdnbench import load_dims, load_submission, baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import _compare, make_test_set
from gdnbench.reference import prepare

path = Path(sys.argv[1])  # unpack the submission from d57d80d
weights, dims = load_weights(), load_dims()
model = load_submission(str(path)).backbone(dict(weights), dims)
native = namespace = vars(sys.modules["backbone"]).copy()
source = (path/"backbone.py").read_text()
source = source[source.index("class Backbone:"):]
source = source.replace("use_sage = T >= 128", "use_sage = T >= 128 and not self.bf16_attention")
source = source.replace('                _check(\n                    _bk_lib.attn_gate_epilogue_q8_g128_launch(','''                if self.bf16_attention:
                    self.bf_k[slot][b0:b1, :, :T].copy_(k_tmp)
                    self.bf_v[slot][b0:b1, :, :T].copy_(v_tmp)
                _check(
                    _bk_lib.attn_gate_epilogue_q8_g128_launch(''')
source = source.replace("        norm_last = torch.empty",'''        if self.bf16_attention:
            self.bf_k = [torch.empty_like(k, dtype=dt) for k in self.cache_k]
            self.bf_v = [torch.empty_like(v, dtype=dt) for v in self.cache_v]
            self.host_pos = T
        norm_last = torch.empty''')
i = source.index("                _check(\n                    _bk_lib.attn_prep_decode_q8_launch(")
j = source.index("                self._decode_lin(self.attn_out", i)
source = source[:i] + "                if self.bf16_attention:\n                    self._bf16_attention_step(L,B,s)\n                else:\n" + textwrap.indent(source[i:j],"    ") + source[j:]
source = source.replace("        if self._graph is not None:\n            self._graph.replay()",'''        if self.bf16_attention:
            self._decode_step_body()
            self.host_pos += 1
            return self.decode_logits_buf
        if self._graph is not None:
            self._graph.replay()''')
i=source.index("                elif B <= 4:\n                    _check(\n                        _bk_lib.gdn_mega_fp16_b1_launch")
source=source[:i]+'''                elif self.fp32:
                    self._reference_gdn_step(L,B,s)
                    self._decode_lin(self.gdn_y,L["w_out_q"],L["w_out_sc"],res_buf,B,H,d.lin_heads*d.lin_dv,s)
'''+source[i:]
source=source.replace("                elif B == 1:", "                elif B == 1 and i not in self.restore_q:")
source=source.replace('                if B == 1:\n                    dl, dh, ds', '''                if self.down:
                    g,u=self.mlp_gu.chunk(2,dim=-1)
                    act=(F.silu(g.float())*u.float()).to(g.dtype)
                    torch.mm(act,self.down[i].t(),out=res_buf)
                elif B == 1 and i not in self.restore_dn:
                    dl, dh, ds''')
exec(source,native)
model.__class__=native["Backbone"]
model.diagnostic_hadamard=native["_make_hadamard_128"](model.device)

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

model.__class__._bf16_attention_step=bf16_attention_step
model.__class__._reference_gdn_step=reference_gdn_step
ref=SlotBackbone(weights,dims,baseline_slots())
tokens=json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
cases=[]
for bc in make_test_set([tokens],[(1,t,256) for t in (64,192,384,512)],seed=4201)["batches"]:
    p,c=[torch.tensor(bc[k],device='cuda') for k in ('prompt','continuation')]
    ref.prefill(p,p.size(1)+256)
    cases.append((p,c,[ref.decode(t).cpu() for t in c.T]))
del ref
report={}
@torch.no_grad()
def run(label,dn=(),q=()):
    model.bf16_attention=label=="bf16_attn"
    model.fp32=label=="fp32_gdn"
    model.down=[weights[f"layers.{i}.mlp.down_proj.weight"] for i in range(24)] if label=="bf16_down" else []
    model.restore_q,model.restore_dn=q,dn
    missed,kl=0,0.
    for p,c,refs in cases:
        model._release_workspace()
        model.prefill(p,p.size(1)+256)
        if model.fp32:
            model.ssm_states=[x.float() for x in model.ssm_states]
        for t,a in zip(c.T,refs):
            b=model.decode(t)
            ok,_,div,finite=_compare(a.cuda(),b,dims.vocab)
            assert finite
            missed+=int((~ok).sum())
            kl+=float(div.sum())
    report[label]=dict(misses=missed,top1=1-missed/1024,kl=kl/1024)
    print(label,report[label],flush=True)
    Path("experiments/results/p0/ablation.json").write_text(json.dumps(report,indent=2))
for label in ("current","bf16_down","bf16_attn","fp32_gdn"):
    run(label)
all_layers=range(24)
run("w8_down",all_layers)
run("w8_q",(),all_layers)
run("w8_both",all_layers,all_layers)
for n in (1,2,4,8):
    ends=list(range(n))+list(range(24-n,24))
    run(f"w8_down_ends{n}",ends)
    run(f"w8_q_ends{n}",(),ends)
    run(f"w8_both_ends{n}",ends,ends)

