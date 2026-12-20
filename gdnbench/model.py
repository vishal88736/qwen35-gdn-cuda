"""The organizers' Qwen3.5-0.8B text model (inference only), with five pluggable kernel slots.

It reproduces transformers' Qwen3.5 text model (checked to 4e-5 in fp32). With the reference kernels in the slots
it is the BASE MODEL that submissions are compared against, and the baseline backbone they are timed against.
The parts outside the slots are plain PyTorch: projections, MLPs, full-attention layers (SDPA), norms, RoPE, LM head.

Gated DeltaNet layer (one of 18):
    qkv = in_proj_qkv(x); z = in_proj_z(x); b = in_proj_b(x); a = in_proj_a(x)
    prefill: qkv, conv_state = conv1d_prefill(qkv, conv_w);  o, ssm_state = gdn_prefill(qkv, a, b, A_log, dt_bias)
    decode:  qkv = conv1d_decode(qkv, conv_state, conv_w);   o = gdn_decode(qkv, a, b, A_log, dt_bias, ssm_state)
    y = gated_rmsnorm(o, z, norm_w, eps);  out = out_proj(y)
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .config import Dims, load_dims, model_path
from .weights import load_weights


def rmsnorm_zc(x, w, eps):
    """Qwen3.5 zero-centred RMSNorm: x / rms(x) * (1 + w), computed in fp32."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + w.float())).type_as(x)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


@dataclass
class Cache:
    batch: int
    max_len: int
    length: int = 0
    conv: dict = field(default_factory=dict)    # layer -> [B, C, K]      (input dtype)
    ssm: dict = field(default_factory=dict)     # layer -> [B, H, Dk, Dv] fp32
    k: dict = field(default_factory=dict)       # layer -> [B, kvH, max_len, head_dim]
    v: dict = field(default_factory=dict)


class Qwen35:
    def __init__(self, weights: dict, dims: Dims):
        """weights: {name: tensor} as returned by gdnbench.weights.load_weights (the tensors are used, not copied)."""
        W, d = weights, dims
        self.dims = dims
        self.device, self.dtype = W["embed_tokens.weight"].device, W["embed_tokens.weight"].dtype
        self.embed = W["embed_tokens.weight"]
        self.final_norm = W["norm.weight"]
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = {"type": t, "in_norm": W[p + "input_layernorm.weight"], "post_norm": W[p + "post_attention_layernorm.weight"],
                 "gate": W[p + "mlp.gate_proj.weight"], "up": W[p + "mlp.up_proj.weight"], "down": W[p + "mlp.down_proj.weight"]}
            if t == "linear_attention":
                q = p + "linear_attn."
                L.update(qkv=W[q + "in_proj_qkv.weight"], z=W[q + "in_proj_z.weight"], b=W[q + "in_proj_b.weight"],
                         a=W[q + "in_proj_a.weight"], out=W[q + "out_proj.weight"],
                         conv_w=W[q + "conv1d.weight"].squeeze(1).contiguous(),          # [C, K]
                         A_log=W[q + "A_log"].float().contiguous(),                      # values as rounded to `dtype`
                         dt_bias=W[q + "dt_bias"].float().contiguous(),
                         norm_w=W[q + "norm.weight"].float().contiguous())
            else:
                q = p + "self_attn."
                L.update(q=W[q + "q_proj.weight"], k=W[q + "k_proj.weight"], v=W[q + "v_proj.weight"],
                         o=W[q + "o_proj.weight"], q_norm=W[q + "q_norm.weight"], k_norm=W[q + "k_norm.weight"])
            self.layers.append(L)
        self.inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.device) / d.rotary_dim))

    @classmethod
    def from_pretrained(cls, path: str | None = None, device="cuda", dtype=torch.bfloat16):
        path = path or model_path()
        return cls(load_weights(path, device, dtype), load_dims(path))

    # ------------------------------------------------------------------ cache
    def new_cache(self, batch: int, max_len: int) -> Cache:
        d = self.dims
        c = Cache(batch=batch, max_len=max_len)
        for i in d.attn_layers:
            c.k[i] = torch.zeros(batch, d.n_kv_heads, max_len, d.head_dim, device=self.device, dtype=self.dtype)
            c.v[i] = torch.zeros_like(c.k[i])
        return c

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, ids: torch.Tensor, cache: Cache, slots, all_logits: bool = False) -> torch.Tensor:
        """ids [B, T]. First call on a cache = prefill (any T); later calls = decode (T must be 1).
        Returns logits [B, T, vocab] if all_logits else [B, 1, vocab] (last position)."""
        d = self.dims
        B, T = ids.shape
        pos0 = cache.length
        decode = pos0 > 0
        assert not decode or T == 1, "decode steps take exactly one token per sequence"
        assert pos0 + T <= cache.max_len
        h = F.embedding(ids, self.embed)
        pos = torch.arange(pos0, pos0 + T, device=self.device, dtype=torch.float)
        freqs = pos[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)
        for i, L in enumerate(self.layers):
            r = h
            x = rmsnorm_zc(h, L["in_norm"], d.eps)
            x = self._gdn(i, L, x, cache, slots, decode) if L["type"] == "linear_attention" else \
                self._attn(i, L, x, cache, cos, sin, pos0, decode)
            h = r + x
            r = h
            x = rmsnorm_zc(h, L["post_norm"], d.eps)
            x = F.linear(F.silu(F.linear(x, L["gate"])) * F.linear(x, L["up"]), L["down"])
            h = r + x
        h = rmsnorm_zc(h, self.final_norm, d.eps)
        if not all_logits:
            h = h[:, -1:]
        cache.length += T
        return F.linear(h, self.embed)

    def _gdn(self, i, L, x, cache, slots, decode):
        d = self.dims
        B, T, _ = x.shape
        qkv = F.linear(x, L["qkv"])                          # [B, T, C]
        z = F.linear(x, L["z"])                              # [B, T, H*Dv]
        b = F.linear(x, L["b"])                              # [B, T, H]
        a = F.linear(x, L["a"])
        # every tensor handed to a slot is contiguous (no-op copies when it already is)
        if not decode:
            qkv, cache.conv[i] = slots.conv1d_prefill(qkv, L["conv_w"])
            o, cache.ssm[i] = slots.gdn_prefill(qkv.contiguous(), a, b, L["A_log"], L["dt_bias"])
        else:
            q1 = slots.conv1d_decode(qkv[:, 0].contiguous(), cache.conv[i], L["conv_w"])
            o = slots.gdn_decode(q1.contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous(), L["A_log"], L["dt_bias"],
                                 cache.ssm[i])
        y = slots.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv), L["norm_w"], d.eps)
        return F.linear(y.reshape(B, T, -1), L["out"])

    def _attn(self, i, L, x, cache, cos, sin, pos0, decode):
        d = self.dims
        B, T, _ = x.shape
        qg = F.linear(x, L["q"]).view(B, T, d.n_heads, 2 * d.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1, 2)
        k = rmsnorm_zc(F.linear(x, L["k"]).view(B, T, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
        v = F.linear(x, L["v"]).view(B, T, d.n_kv_heads, d.head_dim).transpose(1, 2)
        rd = d.rotary_dim
        c, s = cos[None, None], sin[None, None]
        q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        cache.k[i][:, :, pos0:pos0 + T] = k
        cache.v[i][:, :, pos0:pos0 + T] = v
        K, V = cache.k[i][:, :, :pos0 + T], cache.v[i][:, :, :pos0 + T]
        out = F.scaled_dot_product_attention(q, K, V, is_causal=not decode, enable_gqa=True, scale=d.head_dim ** -0.5)
        out = out.transpose(1, 2).reshape(B, T, -1)
        out = out * torch.sigmoid(gate)
        return F.linear(out, L["o"])

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def generate(self, ids: torch.Tensor, n_new: int, slots, max_len: int | None = None):
        """Greedy decoding. Returns (tokens [B, n_new], per-step logits list)."""
        B, T = ids.shape
        cache = self.new_cache(B, max_len or T + n_new)
        logits = self.forward(ids, cache, slots)
        out, all_logits = [], [logits[:, -1].float()]
        for _ in range(n_new):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            out.append(nxt)
            if len(out) == n_new:
                break
            logits = self.forward(nxt, cache, slots)
            all_logits.append(logits[:, -1].float())
        return torch.cat(out, dim=1), all_logits
