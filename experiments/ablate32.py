"""Stage 32 general precision ablation on dev, b1_stress, and b1_stress_2.

Uses precomputed local BF16 reference caches (experiments/.build/s32/ref*.pt)
only for diagnostic comparison. Does not modify my_submission/ or base/.
"""
import gc
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from gdnbench import load_dims, load_submission
from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
from gdnbench.reference import prepare
from gdnbench.weights import load_weights

ROOT = Path("experiments/.build/s32")
OUT = Path("experiments/results/stage32/ablation32.json")


def iter_cases(groups=("dev", "b1_stress", "b1_stress_2")):
    tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    idx = 0
    for p, c in load_test_set():
        if "dev" in groups:
            yield idx, "dev", p, c[:, :-1], True
        idx += 1

    def emit(name, batches):
        nonlocal idx
        for bc in batches:
            if name in groups:
                yield idx, name, torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False
            idx += 1

    yield from emit("b1_stress", make_test_set([tokens], [(1, t, 256) for t in (64, 192, 384, 512)], seed=4201)["batches"])
    yield from emit("b1_stress_2", json.loads(Path("experiments/heldout32.json").read_text())["batches"])
    for seed in (810, 1234, 2025, 31415):
        yield from emit(f"s32_{seed}", make_test_set([tokens], [(32, 256, 96)], seed=seed)["batches"])


def build_instrumented_model(base_path: Path, weights: dict, dims):
    model = load_submission(str(base_path)).backbone(dict(weights), dims)
    ns = vars(sys.modules["backbone"]).copy()
    src = (base_path / "backbone.py").read_text()
    src = src[src.index("class Backbone:"):]

    # Toggle: disable SageAttention2 prefill (use BF16 SDPA)
    src = src.replace(
        "use_sage = T >= 128",
        "use_sage = T >= 128 and (not self.no_sage) and (not self.bf16_attn)",
    )
    # Capture BF16 KV during prefill if bf16_attn
    src = src.replace(
        "                _check(\n                    _bk_lib.attn_gate_epilogue_q8_g128_launch(",
        "                if self.bf16_attn:\n"
        "                    self.bf_k[slot][b0:b1, :, :T].copy_(k_tmp)\n"
        "                    self.bf_v[slot][b0:b1, :, :T].copy_(v_tmp)\n"
        "                _check(\n                    _bk_lib.attn_gate_epilogue_q8_g128_launch(",
    )
    src = src.replace(
        "        norm_last = torch.empty",
        "        if self.bf16_attn:\n"
        "            self.bf_k = [torch.empty_like(k, dtype=dt) for k in self.cache_k]\n"
        "            self.bf_v = [torch.empty_like(v, dtype=dt) for v in self.cache_v]\n"
        "            self.host_pos = T\n"
        "        norm_last = torch.empty",
    )
    # Toggle: BF16 attention during decode
    i = src.index("                _check(\n                    _bk_lib.attn_prep_decode_q8_launch(")
    j = src.index("                self._decode_lin(self.attn_out", i)
    src = (
        src[:i]
        + "                if self.bf16_attn:\n"
        + "                    self._bf16_attn_step(L, B, s)\n"
        + "                else:\n"
        + "\n".join("    " + ln for ln in src[i:j].splitlines())
        + "\n"
        + src[j:]
    )
    # Toggle: disable CUDA graph when Python toggles active
    src = src.replace(
        "        if self._graph is not None:\n            self._graph.replay()",
        "        if self.bf16_attn or (self.fp32_gdn and self.ssm_states is not None) or self.bf16_proj or self.lm_mode != 'w5':\n"
        "            self._decode_step_body()\n"
        "            if self.bf16_attn: self.host_pos += 1\n"
        "            return self.decode_logits_buf\n"
        "        if self._graph is not None:\n            self._graph.replay()",
    )
    # Toggle: FP32 GDN decode recurrence
    i = src.index("                elif B <= 4:\n                    _check(\n                        _bk_lib.gdn_mega_fp16_b1_launch")
    src = (
        src[:i]
        + "                elif self.fp32_gdn and self.ssm_states is not None:\n"
        + "                    self._fp32_gdn_step(L, B, s)\n"
        + '                    if self.bf16_proj:\n'
        + '                        torch.mm(self.gdn_y, self.bf_out[i].t(), out=res_buf)\n'
        + "                    else:\n"
        + '                        self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)\n'
        + src[i:]
    )
    # Toggle: skip W6 proj6 on specified layers
    src = src.replace(
        "                elif B == 1:\n                    lo, hi, sc = L[\"proj6\"]",
        "                elif B == 1 and (not self.bf16_proj) and (i not in self.restore_q):\n                    lo, hi, sc = L[\"proj6\"]",
    )
    # Toggle: bf16_proj for GDN QKVZ+ba, GDN out, attn QKV, attn O, MLP gate+up, MLP down
    src = src.replace(
        "                elif B <= 4:\n                    _check(\n                        _bk_lib.w8g128_qkvz_ba_a16_launch(",
        "                elif self.bf16_proj:\n"
        "                    torch.mm(norm_buf, self.bf_qkvz[i].t(), out=self.gdn_packed)\n"
        "                    torch.mm(norm_buf, L['w_ba_t'], out=self.ba_buf)\n"
        "                elif B <= 4:\n                    _check(\n                        _bk_lib.w8g128_qkvz_ba_a16_launch(",
    )
    src = src.replace(
        '                    self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)\n                else:\n                    _check(\n                        _bk_lib.conv1d_decode_strided_launch(',
        '                    if self.bf16_proj:\n'
        '                        torch.mm(self.gdn_y, self.bf_out[i].t(), out=res_buf)\n'
        '                    else:\n'
        '                        self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)\n'
        '                else:\n                    _check(\n                        _bk_lib.conv1d_decode_strided_launch(',
    )
    src = src.replace(
        "                else:\n                    self._decode_lin(norm_buf, L[\"w_qkv_q\"], L[\"w_qkv_sc\"], self.attn_packed, B, _ATTN_QKV_STRIDE, H, s)",
        "                elif self.bf16_proj:\n"
        "                    torch.mm(norm_buf, self.bf_aqkv[i].t(), out=self.attn_packed)\n"
        "                else:\n                    self._decode_lin(norm_buf, L[\"w_qkv_q\"], L[\"w_qkv_sc\"], self.attn_packed, B, _ATTN_QKV_STRIDE, H, s)",
    )
    src = src.replace(
        '                self._decode_lin(self.attn_out, L["w_o_q"], L["w_o_sc"], res_buf, B, H, d.n_heads * d.head_dim, s)',
        '                if self.bf16_proj:\n'
        '                    torch.mm(self.attn_out, self.bf_ao[i].t(), out=res_buf)\n'
        '                else:\n'
        '                    self._decode_lin(self.attn_out, L["w_o_q"], L["w_o_sc"], res_buf, B, H, d.n_heads * d.head_dim, s)',
    )
    src = src.replace(
        '                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)',
        '                if self.bf16_proj:\n'
        '                    torch.mm(norm_buf, self.bf_gu[i].t(), out=self.mlp_gu)\n'
        '                else:\n'
        '                    self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)',
    )
    src = src.replace(
        '                if B == 1 and "dn6" in L:\n                    dl, dh, ds = L["dn6"]',
        '                if self.bf16_proj:\n'
        '                    torch.mm(self.mlp_act, self.bf_dn[i].t(), out=res_buf)\n'
        '                elif B == 1 and "dn6" in L and (i not in self.restore_dn):\n                    dl, dh, ds = L["dn6"]',
    )
    # Toggle: LM head mode in decode ('w5', 'w8', 'bf16', 'w5_nocap', 'w8_norr', 'w4')
    old_lm_block = (
        "        elif B <= 2:\n"
        "            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
        "            _check(\n"
        "                _w5_lib.w5g64_lm_gemv_launch(\n"
        "                    ptr(self.lm_x_rot), ptr(self.lm_w5_lo4), ptr(self.lm_w5_hi1), ptr(self.lm_w5_sc),\n"
        "                    ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab), s,\n"
        "                ),\n"
        "                \"w5g64_lm_gemv_launch\",\n"
        "            )\n"
        "            lm_margin = 12.0\n"
        "        else:\n"
        "            self._decode_lin(norm_buf, self.lm_q, self.lm_sc, self.decode_logits_buf, B, d.vocab, H, s)\n"
        "            lm_margin = 3.5\n"
        "        if B <= 2 and (d.vocab & 7) == 0:\n"
        "            _check(\n"
        "                _w5_lib.rerank_hist_cap_launch(\n"
        "                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
        "                    ptr(self.lm_gcnt), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
        "                    ctypes.c_float(lm_margin), ctypes.c_int(512), s,\n"
        "                ),\n"
        "                \"rerank_hist_cap_launch\",\n"
        "            )\n"
    )
    new_lm_block = (
        "        elif B <= 2 and self.lm_mode == 'bf16':\n"
        "            torch.mm(norm_buf, self.embed.t(), out=self.decode_logits_buf)\n"
        "            lm_margin = 0.0\n"
        "        elif B <= 2 and self.lm_mode == 'w8':\n"
        "            self._decode_lin(norm_buf, self.lm_q, self.lm_sc, self.decode_logits_buf, B, d.vocab, H, s)\n"
        "            lm_margin = 3.5\n"
        "        elif B <= 2:\n"
        "            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
        "            _check(\n"
        "                _w5_lib.w5g64_lm_gemv_launch(\n"
        "                    ptr(self.lm_x_rot), ptr(self.lm_w5_lo4), ptr(self.lm_w5_hi1), ptr(self.lm_w5_sc),\n"
        "                    ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab), s,\n"
        "                ),\n"
        "                \"w5g64_lm_gemv_launch\",\n"
        "            )\n"
        "            lm_margin = 12.0\n"
        "        else:\n"
        "            self._decode_lin(norm_buf, self.lm_q, self.lm_sc, self.decode_logits_buf, B, d.vocab, H, s)\n"
        "            lm_margin = 3.5\n"
        "        if B <= 2 and self.lm_mode == 'bf16':\n"
        "            pass\n"
        "        elif B <= 2 and (d.vocab & 7) == 0:\n"
        "            _check(\n"
        "                _w5_lib.rerank_hist_cap_launch(\n"
        "                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
        "                    ptr(self.lm_gcnt), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
        "                    ctypes.c_float(lm_margin), ctypes.c_int(512), s,\n"
        "                ),\n"
        "                \"rerank_hist_cap_launch\",\n"
        "            )\n"
    )
    assert src.count(old_lm_block) == 1
    src = src.replace(old_lm_block, new_lm_block)

    exec(src, ns)
    model.__class__ = ns["Backbone"]
    h128 = ns["_make_hadamard_128"](model.device)
    model._diag_h128 = h128

    def rot_bf16(w):
        return ns["_rotate_bf16"](w, h128)

    # Precompute rotated BF16 weights on CPU to stay inside 6 GB VRAM.
    # Actually we only move them to GPU if bf16_proj is enabled, or on demand.
    model._raw_weights = weights
    model._rot_bf16 = rot_bf16
    model._ns = ns

    def bf16_attn_step(self, layer, batch, cuda_stream):
        slot = layer["slot"]
        pos = self.host_pos
        query = self.attn_q.view(batch, 8, 1, 256)
        key = torch.empty((batch, 2, 1, 256), dtype=self.dtype, device=self.device)
        value = torch.empty_like(key)
        q_scratch = torch.empty_like(key, dtype=torch.int8)
        k_scale = torch.empty((batch, 2, 1, 4), dtype=self.dtype, device=self.device)
        v_scratch = torch.empty_like(q_scratch)
        v_scale = torch.empty_like(k_scale)
        pfn, ct = self._ns["ptr"], self._ns["ctypes"]
        self._ns["_check"](self._ns["_bk_lib"].attn_prep_prefill_q8_launch(
            pfn(self.attn_packed), pfn(layer["q_norm_p1"]), pfn(layer["k_norm_p1"]),
            pfn(self.cos_cache[pos:pos + 1]), pfn(self.sin_cache[pos:pos + 1]),
            pfn(query), pfn(key), pfn(value), pfn(q_scratch), pfn(k_scale), pfn(v_scratch), pfn(v_scale),
            ct.c_int(batch), ct.c_int(1), ct.c_int(1), ct.c_float(self.eps), cuda_stream,
        ), "bf16_attn_prep")
        self.bf_k[slot][:, :, pos:pos + 1].copy_(key)
        self.bf_v[slot][:, :, pos:pos + 1].copy_(value)
        output = F.scaled_dot_product_attention(
            query, self.bf_k[slot][:, :, :pos + 1], self.bf_v[slot][:, :, :pos + 1],
            enable_gqa=True, scale=0.0625,
        )
        gate = self.attn_packed[:, :4096].reshape(batch, 8, 512)[..., 256:]
        gated = (output.squeeze(2).float() * gate.float().sigmoid()).view(batch, 16, 128)
        self.attn_out.copy_((gated @ self._diag_h128).reshape(batch, 2048))

    def fp32_gdn_step(self, layer, batch, cuda_stream):
        pfn, ct = self._ns["ptr"], self._ns["ctypes"]
        lib = self._ns["_bk_lib"]
        check = self._ns["_check"]
        slot = layer["slot"]
        check(lib.conv1d_decode_strided_launch(
            pfn(self.gdn_packed), pfn(self.conv_states[slot]), pfn(layer["conv_w"]), pfn(self.q1_buf),
            ct.c_int(batch), ct.c_int(self.dims.conv_dim), ct.c_int(8192), cuda_stream,
        ), "diag_conv1d")
        a, b = self.ba_buf[:, 16:], self.ba_buf[:, :16]
        q, k, v, g, beta = prepare(self.q1_buf, a, b, layer["A_log"], layer["dt_bias"])
        state = self.ssm_states[slot]
        state.mul_(g.exp()[..., None, None])
        pred = (state * k[..., None]).sum(-2)
        delta = (v - pred) * beta[..., None]
        state.add_(k[..., None] * delta[..., None, :])
        self.gdn_o.copy_((state * q[..., None]).sum(-2).view_as(self.gdn_o))
        check(lib.gated_rmsnorm_strided_launch(
            pfn(self.gdn_o), pfn(self.gdn_packed), pfn(layer["norm_w"]), pfn(self.gdn_y),
            ct.c_int64(batch * 16), ct.c_int(8192), ct.c_int(6144), ct.c_float(self.eps), cuda_stream,
        ), "diag_gnorm")

    model.__class__._bf16_attn_step = bf16_attn_step
    model.__class__._fp32_gdn_step = fp32_gdn_step
    return model


def attach_bf16_proj(model):
    if hasattr(model, "bf_qkvz"):
        return
    w = model._raw_weights
    rot = model._rot_bf16
    model.bf_qkvz, model.bf_out, model.bf_aqkv, model.bf_ao, model.bf_gu, model.bf_dn = {}, {}, {}, {}, {}, {}
    for i, t in enumerate(model.dims.layer_types):
        p = f"layers.{i}."
        model.bf_gu[i] = rot(torch.cat([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]], dim=0))
        model.bf_dn[i] = rot(w[p + "mlp.down_proj.weight"])
        if t == "linear_attention":
            q = p + "linear_attn."
            model.bf_qkvz[i] = rot(torch.cat([w[q + "in_proj_qkv.weight"], w[q + "in_proj_z.weight"]], dim=0))
            model.bf_out[i] = rot(w[q + "out_proj.weight"])
        else:
            q = p + "self_attn."
            model.bf_aqkv[i] = rot(torch.cat([w[q + "q_proj.weight"], w[q + "k_proj.weight"], w[q + "v_proj.weight"]], dim=0))
            model.bf_ao[i] = rot(w[q + "o_proj.weight"])


@torch.no_grad()
def main():
    dims = load_dims()
    weights = load_weights()
    model = build_instrumented_model(ROOT / "base", weights, dims)
    cases = list(iter_cases(("dev", "b1_stress", "b1_stress_2")))
    all_layers = set(range(24))
    ends4 = set(range(4)) | set(range(20, 24))
    ends8 = set(range(8)) | set(range(16, 24))
    mid16 = set(range(4, 20))
    configs = [
        ("base", dict(rq=set(), rd=set(), lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_qkv", dict(rq=all_layers, rd=set(), lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_dn", dict(rq=set(), rd=all_layers, lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_qkv_dn", dict(rq=all_layers, rd=all_layers, lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_qkv_ends4", dict(rq=ends4, rd=set(), lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_qkv_ends8", dict(rq=ends8, rd=ends8, lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_lm", dict(rq=set(), rd=set(), lm="w8", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("bf16_lm", dict(rq=set(), rd=set(), lm="bf16", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_qkv_dn_lm", dict(rq=all_layers, rd=all_layers, lm="w8", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_qkv_dn_bf16lm", dict(rq=all_layers, rd=all_layers, lm="bf16", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("no_sage", dict(rq=set(), rd=set(), lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=True, bf16_proj=False)),
        ("bf16_attn", dict(rq=set(), rd=set(), lm="w5", bf16_attn=True, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("fp32_gdn", dict(rq=set(), rd=set(), lm="w5", bf16_attn=False, fp32_gdn=True, no_sage=False, bf16_proj=False)),
        ("w8_qkv_dn_nosage", dict(rq=all_layers, rd=all_layers, lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=True, bf16_proj=False)),
        ("w8_qkv_dn_bf16attn", dict(rq=all_layers, rd=all_layers, lm="w5", bf16_attn=True, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("w8_qkv_dn_fp32gdn", dict(rq=all_layers, rd=all_layers, lm="w5", bf16_attn=False, fp32_gdn=True, no_sage=False, bf16_proj=False)),
        ("w8_qkv_mid16", dict(rq=mid16, rd=set(), lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=False)),
        ("bf16_proj_w5lm", dict(rq=all_layers, rd=all_layers, lm="w5", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=True)),
        ("bf16_proj_bf16lm", dict(rq=all_layers, rd=all_layers, lm="bf16", bf16_attn=False, fp32_gdn=False, no_sage=False, bf16_proj=True)),
    ]
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    report = json.loads(OUT.read_text()) if OUT.exists() and only else {}
    for label, cfg in configs:
        if only and label not in only:
            continue
        if cfg["bf16_proj"]:
            attach_bf16_proj(model)
        model.restore_q = cfg["rq"]
        model.restore_dn = cfg["rd"]
        model.lm_mode = cfg["lm"]
        model.bf16_attn = cfg["bf16_attn"]
        model.fp32_gdn = cfg["fp32_gdn"]
        model.no_sage = cfg["no_sage"]
        model.bf16_proj = cfg["bf16_proj"]
        stats = {}
        buckets = {}
        for idx, name, p, c, pre in cases:
            fp = ROOT / f"ref{idx}.pt"
            model._release_workspace()
            y = model.prefill(p, p.shape[1] + c.shape[1] + int(pre))
            if model.fp32_gdn and model.ssm_states is not None:
                model.ssm_states = [x.float() for x in model.ssm_states]
            data = torch.load(fp, map_location="cpu", weights_only=True, mmap=True)
            for j in range(len(data)):
                if j >= int(pre):
                    y = model.decode(c[:, j - int(pre)])
                ok, _, kl, fin = _compare(data[j].cuda(), y, dims.vocab)
                assert fin, f"non-finite on {label} {name} idx={idx} j={j}"
                r = stats.setdefault(name, [0, 0, 0.0])
                e = int((~ok).sum())
                r[0] += len(ok)
                r[1] += e
                r[2] += float(kl.sum())
                if name == "b1_stress_2":
                    bkey = f"q{j // 64}"
                    bk = buckets.setdefault(bkey, [0, 0])
                    bk[0] += len(ok)
                    bk[1] += e
            del data, y
        row = {k: dict(n=n, misses=e, top1=round(1 - e / n, 6), kl=round(kl / n, 6)) for k, (n, e, kl) in stats.items()}
        row["b1_stress_2_q"] = {k: f"{e}/{n}" for k, (n, e) in sorted(buckets.items())}
        report[label] = row
        OUT.write_text(json.dumps(report, indent=2))
        print(
            f"{label:20s}  dev={row['dev']['misses']:2d}({row['dev']['kl']:.5f})  "
            f"s1={row['b1_stress']['misses']:2d}({row['b1_stress']['kl']:.5f})  "
            f"s2={row['b1_stress_2']['misses']:2d}({row['b1_stress_2']['kl']:.5f})  {row['b1_stress_2_q']}",
            flush=True,
        )
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
