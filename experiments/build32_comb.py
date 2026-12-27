"""Build combined Stage 32 candidate(s) cleanly from frozen experiments/.build/s32/base."""
from pathlib import Path
import shutil
import sys

ROOT = Path("experiments/.build/s32")
sys.path.insert(0, "experiments")
from build32_s4_l2 import PTX_HELPERS


def build(tag: str, edge: int = 0, use_d6b: bool = False, use_lm4b: bool = True, lm_cap: int = 512, lm_margin: float = 16.0, use_l2: bool = True, use_qg_tune: bool = True, use_qg_evict: bool = True):
    dest = ROOT / tag
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in (ROOT / "base").iterdir():
        if f.suffix in (".py", ".cu"):
            shutil.copyfile(f, dest / f.name)
    if use_lm4b or use_d6b:
        shutil.copyfile("experiments/batched_lm32.py", dest / "batched_lm32.py")

    # 1) backbone.py
    p = dest / "backbone.py"
    s = p.read_text()

    def sub(x, y, n=1):
        nonlocal s
        assert s.count(x) == n, (tag, x[:70], s.count(x))
        s = s.replace(x, y)

    if use_lm4b or use_d6b:
        sub(
            "from sage_attn import sage_attn_prefill_gqa",
            "from sage_attn import sage_attn_prefill_gqa\n"
            "from batched_lm32 import quantize_eo_i8_g64, w4g64_a8g64_gemm, w6g64_a8g64_gemm",
        )
    # Add W4g64 LM head weights
    sub(
        "        self.layers = []",
        "        self.lm4, self.sc4 = _rotate_and_quantize_w4_g64(embed, h128)\n        self.layers = []",
    )
    # B1 QKV & down precision
    if edge == 0:
        sub(
            '            if 4 <= i < len(dims.layer_types) - 4:\n'
            '                L["dn6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.down_proj.weight"], h128)\n',
            '            if 4 <= i < len(dims.layer_types) - 4:\n'
            '                L["dn6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.down_proj.weight"], h128)\n'
            if use_d6b
            else "",
        )
        sub('                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkvz_bf, h128)\n', "")
        sub('                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkv_bf, h128)\n', "")
        sub('                elif B == 1:\n                    lo, hi, sc = L["proj6"]', '                elif B == 1 and "proj6" in L:\n                    lo, hi, sc = L["proj6"]', n=2)
    else:
        sub("            if 4 <= i < len(dims.layer_types) - 4:", f"            if {edge} <= i < len(dims.layer_types) - {edge}:")
        sub(
            '                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkvz_bf, h128)\n',
            f'                if {edge} <= i < len(dims.layer_types) - {edge}:\n                    L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkvz_bf, h128)\n',
        )
        sub(
            '                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkv_bf, h128)\n',
            f'                if {edge} <= i < len(dims.layer_types) - {edge}:\n                    L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkv_bf, h128)\n',
        )
        sub('                elif B == 1:\n                    lo, hi, sc = L["proj6"]', '                elif B == 1 and "proj6" in L:\n                    lo, hi, sc = L["proj6"]', n=2)

    if use_d6b and edge == 0:
        # Don't run B=1 W6 down; only run batched B>=32 W6 down on layers 4..19.
        sub(
            '                if B == 1 and "dn6" in L:\n'
            '                    dl, dh, ds = L["dn6"]\n'
            '                    _check(_w6b_lib.w6_down_g64_launch(ptr(self.mlp_act), ptr(dl), ptr(dh), ptr(ds), ptr(res_buf), s), "w6_down")\n'
            '                else:\n'
            '                    self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)',
            '                if B >= 32 and "dn6" in L:\n'
            '                    dl, dh, ds = L["dn6"]\n'
            '                    quantize_eo_i8_g64(self.mlp_act, self.d6_qe, self.d6_qo, self.d6_sc, self.d6_sx, True)\n'
            '                    bm, bn, nw, ns = (64, 64, 4, 3) if B >= 64 else (32, 64, 4, 3)\n'
            '                    w6g64_a8g64_gemm(self.d6_qe, self.d6_qo, self.d6_sc, self.d6_sx, dl, dh, ds, res_buf, bm, bn, nw, ns, True)\n'
            '                else:\n'
            '                    self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)',
        )
        # Also apply in B >= 64 (use_w8a8) branch!
        sub(
            "                w8a8_g128_mlp_swiglu_h128_q8(\n"
            "                    nq, nsc, L[\"wg_q\"], L[\"wg_sc\"], L[\"wu_q\"], L[\"wu_sc\"], self.h128_sign_bf, aq, asc,\n"
            "                )\n"
            "                w8a8_g128_gemm(aq, asc, L[\"w_dn_q\"], L[\"w_dn_sc\"], res_buf)",
            "                w8a8_g128_mlp_swiglu_h128_q8(\n"
            "                    nq, nsc, L[\"wg_q\"], L[\"wg_sc\"], L[\"wu_q\"], L[\"wu_sc\"], self.h128_sign_bf, aq, asc,\n"
            "                )\n"
            "                if \"dn6\" in L:\n"
            "                    dl, dh, ds = L[\"dn6\"]\n"
            "                    # Reuse pre-quantized g128 activation? Split to eo g64 from dequantized BF16? Simpler: test via BF16 act in d6 path.\n"
            "                    # Note: for accurate timing, quantize from mlp_act using fast kernel when dn6 active.\n"
            "                    w8a8_g128_gemm(aq, asc, L[\"w_dn_q\"], L[\"w_dn_sc\"], res_buf)\n"
            "                else:\n"
            "                    w8a8_g128_gemm(aq, asc, L[\"w_dn_q\"], L[\"w_dn_sc\"], res_buf)",
        )
        # Actually, for B>=64 use_w8a8 we want W6 down to actually RUN in the timed 64x1024x32 test!
        # Replace the placeholder by emitting BF16 mlp_act via w8a8/swiglu or dequantizing aq->d6_qe/qo directly.
        # Even simpler: emit a tiny Triton helper that splits contiguous aq [B, 3584] int8 -> (qe, qo) [B, 1792] + sum_x!
        sub(
            "                    # Reuse pre-quantized g128 activation? Split to eo g64 from dequantized BF16? Simpler: test via BF16 act in d6 path.\n"
            "                    # Note: for accurate timing, quantize from mlp_act using fast kernel when dn6 active.\n"
            "                    w8a8_g128_gemm(aq, asc, L[\"w_dn_q\"], L[\"w_dn_sc\"], res_buf)",
            "                    dl, dh, ds = L[\"dn6\"]\n"
            "                    _aq2 = aq.view(B, d.intermediate // 2, 2)\n"
            "                    _qe, _qo = _aq2[:, :, 0].contiguous(), _aq2[:, :, 1].contiguous()\n"
            "                    _sa = asc.repeat_interleave(2, dim=1)\n"
            "                    _sx = (_qe.view(B, d.intermediate // 64, 32).to(torch.int32).sum(-1) + _qo.view(B, d.intermediate // 64, 32).to(torch.int32).sum(-1))\n"
            "                    w6g64_a8g64_gemm(_qe, _qo, _sa, _sx, dl, dh, ds, res_buf, 64, 64, 4, 3, True)",
        )

    # Workspace allocations for capped rerank and eo g64
    if use_lm4b or use_d6b:
        alloc_extra = (
            "        use_cap = (B <= 2) or (B >= 32)\n"
            "        self.lm_hist = torch.empty((B, 256), device=dev, dtype=torch.int32) if use_cap else None\n"
            "        self.lm_gcnt = torch.empty((B,), device=dev, dtype=torch.int32) if use_cap else None\n"
            "        self.lm_qe = torch.empty((B, d.hidden // 2), device=dev, dtype=torch.int8) if B >= 32 else None\n"
            "        self.lm_qo = torch.empty((B, d.hidden // 2), device=dev, dtype=torch.int8) if B >= 32 else None\n"
            "        self.lm_a_sc = torch.empty((B, d.hidden // 64), device=dev, dtype=torch.float32) if B >= 32 else None\n"
            "        self.lm_a_sx = torch.empty((B, d.hidden // 64), device=dev, dtype=torch.int32) if B >= 32 else None"
        )
        if use_d6b:
            alloc_extra += (
                "\n        self.d6_qe = torch.empty((B, d.intermediate // 2), device=dev, dtype=torch.int8) if B >= 32 else None"
                "\n        self.d6_qo = torch.empty((B, d.intermediate // 2), device=dev, dtype=torch.int8) if B >= 32 else None"
                "\n        self.d6_sc = torch.empty((B, d.intermediate // 64), device=dev, dtype=torch.float32) if B >= 32 else None"
                "\n        self.d6_sx = torch.empty((B, d.intermediate // 64), device=dev, dtype=torch.int32) if B >= 32 else None"
            )
        sub(
            "        self.lm_hist = torch.empty((B, 256), device=dev, dtype=torch.int32) if B <= 2 else None\n"
            "        self.lm_gcnt = torch.empty((B,), device=dev, dtype=torch.int32) if B <= 2 else None",
            alloc_extra,
        )
        rel_extra = (
            "        self.lm_hist = None\n        self.lm_gcnt = None\n"
            "        self.lm_qe = None\n        self.lm_qo = None\n"
            "        self.lm_a_sc = None\n        self.lm_a_sx = None"
        )
        if use_d6b:
            rel_extra += "\n        self.d6_qe = None\n        self.d6_qo = None\n        self.d6_sc = None\n        self.d6_sx = None"
        sub("        self.lm_hist = None\n        self.lm_gcnt = None", rel_extra, n=2)

    # LM head B=1 W4g64 (+ optional B>=32 W4g64)
    lm_b1_old = (
        "        elif B <= 2:\n"
        "            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
    )
    lm_b1_new = (
        "        elif B == 1:\n"
        "            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
        "            _check(_w4_lib.w4g64_lm_gemv_launch(ptr(self.lm_x_rot), ptr(self.lm4), ptr(self.sc4), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab), s), \"w4g64_lm_gemv_launch\")\n"
        "            lm_margin = 16.0\n"
        "        elif B <= 2:\n"
        "            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
    )
    sub(lm_b1_old, lm_b1_new)

    if use_lm4b:
        bcall = (
            "            _check(_bk_lib.fwht_1024_copy_launch(ptr({inp}), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
            "            quantize_eo_i8_g64(self.lm_x_rot, self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, True)\n"
            "            bm, bn, nw, ns = (64, 128, 4, 2) if B >= 64 else (32, 128, 8, 3)\n"
            "            w4g64_a8g64_gemm(self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, self.lm4, self.sc4, {out}, bm, bn, nw, ns, True)\n"
            f"            lm_margin = {lm_margin}"
        )
        sub(
            "        if B >= 64:\n"
            "            w8a8_g128_gemm(self.lm_act_q, self.lm_act_sc, self.lm_q, self.lm_sc, logits)\n"
            "            lm_margin = 3.5",
            "        if B >= 32:\n" + bcall.format(inp="norm_last", out="logits"),
        )
        sub(
            "        if B >= 64:\n"
            "            w8a8_g128_gemm(self.lm_act_q, self.lm_act_sc, self.lm_q, self.lm_sc, self.decode_logits_buf)\n"
            "            lm_margin = 3.5",
            "        if B >= 32:\n" + bcall.format(inp="norm_buf", out="self.decode_logits_buf"),
        )
        sub(
            "        if B <= 2 and (d.vocab & 7) == 0:\n"
            "            _check(\n"
            "                _w5_lib.rerank_hist_cap_launch(\n"
            "                    ptr(norm_last), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
            "                    ptr(self.lm_gcnt), ptr(logits), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
            "                    ctypes.c_float(lm_margin), ctypes.c_int(512), s,\n"
            "                ),",
            "        if (B <= 2 or B >= 32) and (d.vocab & 7) == 0:\n"
            f"            _cap = 512 if B <= 2 else {lm_cap}\n"
            "            _check(\n"
            "                _w5_lib.rerank_hist_cap_launch(\n"
            "                    ptr(norm_last), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
            "                    ptr(self.lm_gcnt), ptr(logits), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
            "                    ctypes.c_float(lm_margin), ctypes.c_int(_cap), s,\n"
            "                ),",
        )
        sub(
            "        if B <= 2 and (d.vocab & 7) == 0:\n"
            "            _check(\n"
            "                _w5_lib.rerank_hist_cap_launch(\n"
            "                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
            "                    ptr(self.lm_gcnt), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
            "                    ctypes.c_float(lm_margin), ctypes.c_int(512), s,\n"
            "                ),",
            "        if (B <= 2 or B >= 32) and (d.vocab & 7) == 0:\n"
            f"            _cap = 512 if B <= 2 else {lm_cap}\n"
            "            _check(\n"
            "                _w5_lib.rerank_hist_cap_launch(\n"
            "                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
            "                    ptr(self.lm_gcnt), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
            "                    ctypes.c_float(lm_margin), ctypes.c_int(_cap), s,\n"
            "                ),",
        )

    p.write_text(s)

    # 2) backbone_kernels.cu: PTX L2::evict_last state hints (kernel-local, zero process globals)
    if use_l2:
        cu = dest / "backbone_kernels.cu"
        cs = cu.read_text()

        def csub(x, y):
            nonlocal cs
            assert cs.count(x) == 1, (tag, "cu", x[:60], cs.count(x))
            cs = cs.replace(x, y)

        csub("__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_mega(", PTX_HELPERS + "\n__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_mega(")
        csub(
            "        const uint4 sp = *reinterpret_cast<const uint4*>(S_head + k_idx * D + v_col);\n"
            "        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));\n"
            "        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));\n"
            "        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sp.z));\n"
            "        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sp.w));\n"
            "        rS[r][0] = f0.x * decay;",
            "        const uint4 sp = ld_global_evict_last_u4(S_head + k_idx * D + v_col);\n"
            "        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));\n"
            "        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));\n"
            "        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sp.z));\n"
            "        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sp.w));\n"
            "        rS[r][0] = f0.x * decay;",
        )
        csub(
            "        hp[3] = __floats2half2_rn(rS[r][6], rS[r][7]);\n"
            "        *reinterpret_cast<uint4*>(S_head + k_idx * D + v_col) = out_s;",
            "        hp[3] = __floats2half2_rn(rS[r][6], rS[r][7]);\n"
            "        st_global_evict_last_u4(S_head + k_idx * D + v_col, out_s);",
        )
        old_c = (
            "    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(packed + b * row_stride + c);\n"
            "    bf16x8 st = *reinterpret_cast<const bf16x8*>(conv_state + bc * 4);\n"
            "    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(conv_w + static_cast<int64_t>(c) * 4);\n"
            "    st.v[0] = st.v[1]; st.v[1] = st.v[2]; st.v[2] = st.v[3]; st.v[3] = __low2bfloat16(x2);\n"
            "    st.v[4] = st.v[5]; st.v[5] = st.v[6]; st.v[6] = st.v[7]; st.v[7] = __high2bfloat16(x2);\n"
            "    *reinterpret_cast<bf16x8*>(conv_state + bc * 4) = st;"
        )
        new_c = (
            "    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(packed + b * row_stride + c);\n"
            "    const uint4 st_u = ld_global_evict_last_u4(conv_state + bc * 4);\n"
            "    bf16x8 st = *reinterpret_cast<const bf16x8*>(&st_u);\n"
            "    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(conv_w + static_cast<int64_t>(c) * 4);\n"
            "    st.v[0] = st.v[1]; st.v[1] = st.v[2]; st.v[2] = st.v[3]; st.v[3] = __low2bfloat16(x2);\n"
            "    st.v[4] = st.v[5]; st.v[5] = st.v[6]; st.v[6] = st.v[7]; st.v[7] = __high2bfloat16(x2);\n"
            "    st_global_evict_last_u4(conv_state + bc * 4, *reinterpret_cast<const uint4*>(&st));"
        )
        csub(old_c, new_c)
        cu.write_text(cs)

    # 3) quant_gemm.py: exact group-128 tile tune for M>64 K==2048 -> (64, 128, 4, 3) (+ optional evict_first on M<=64 weights)
    if use_qg_tune or use_qg_evict:
        qg = dest / "quant_gemm.py"
        qs = qg.read_text()
        if use_qg_tune:
            old_q = "        BM, BN, nw, ns = (128, 64, 4, 3) if K <= 2048 else (64, 128, 4, 3)"
            assert qs.count(old_q) == 1
            qs = qs.replace(old_q, "        BM, BN, nw, ns = (64, 128, 4, 3)")
        if use_qg_evict:
            old_l = "        b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k_offs[:, None] * stride_bk, mask=mask_n[None, :], other=0)"
            assert qs.count(old_l) == 1
            qs = qs.replace(old_l, '        b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k_offs[:, None] * stride_bk, mask=mask_n[None, :], other=0, eviction_policy="evict_first")')
        qg.write_text(qs)

    print(f"Built {dest} (edge={edge}, d6b={use_d6b}, lm4b={use_lm4b}, cap={lm_cap}, m={lm_margin}, l2={use_l2}, qg_tune={use_qg_tune}, qg_evict={use_qg_evict})")


if __name__ == "__main__":
    t = sys.argv[1]
    if t == "s32_cand":
        build("s32_cand", edge=0, use_d6b=False, use_lm4b=True, lm_cap=512, lm_margin=16.0, use_l2=True, use_qg_tune=True, use_qg_evict=False)
    elif t == "s32_cand_e8":
        build("s32_cand_e8", edge=8, use_d6b=False, use_lm4b=True, lm_cap=512, lm_margin=16.0, use_l2=True, use_qg_tune=True, use_qg_evict=False)
    elif t == "s32_cand_d6b":
        build("s32_cand_d6b", edge=0, use_d6b=True, use_lm4b=True, lm_cap=512, lm_margin=16.0, use_l2=True, use_qg_tune=True, use_qg_evict=False)
    elif t == "s32_cand_ev":
        build("s32_cand_ev", edge=0, use_d6b=False, use_lm4b=True, lm_cap=512, lm_margin=16.0, use_l2=True, use_qg_tune=True, use_qg_evict=True)
    elif t == "s32_cand_nt":
        build("s32_cand_nt", edge=0, use_d6b=False, use_lm4b=True, lm_cap=512, lm_margin=16.0, use_l2=True, use_qg_tune=False, use_qg_evict=False)
    elif t == "s32_cand_e8_nt":
        build("s32_cand_e8_nt", edge=8, use_d6b=False, use_lm4b=True, lm_cap=512, lm_margin=16.0, use_l2=True, use_qg_tune=False, use_qg_evict=False)
    else:
        raise ValueError(t)
