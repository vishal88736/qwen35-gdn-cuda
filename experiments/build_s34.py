"""Build isolated Stage 34 candidates in experiments/.build/s32/s34_*.

Uses build_s33.build(..., fp16_s0=False, d32_evict_bn16=True) so GDN fla_vn_bv16 + splitt_p8,
Stage 32 FP12 MMA S0, and d32 evict_first + BN=16 (N<=1024) are cleanly preserved.
Leaves canonical my_submission/, old builds, old results, gdnbench/, data/, evaluate.py untouched.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_s33 import ROOT, build as build_s33


def build_s34(
    tag: str,
    src_tag: str,
    no_sage_le_512: bool = True,
    use_i8_row_prefill: bool = False,
    i8r_min_n: int = 1024,
    flush_grid_512: bool = True,
    d1_warps4_n1024: bool = False,
):
    build_s33(
        tag, src_tag,
        gdn_mode="hybrid_fla16_splitt8",
        fp16_s0=False,
        d32_evict_bn16=True,
        force_local=False,
    )
    dst = ROOT / tag

    # Always install Stage 34 quant_gemm.py (exact g128 128x64_w4s3 + EVEN_MN + i8_row kernels + d32_evict_bn16)
    shutil.copyfile("experiments/quant_gemm_s34.py", dst / "quant_gemm.py")

    # Optional flush grid 256 -> 512 in s0_fp10_win32.cu (fills 142 SMs * 3 CTAs/SM = 426 slots on L40S)
    if flush_grid_512:
        sp = dst / "s0_fp10_win32.cu"
        ss = sp.read_text()
        assert ss.count("const int grid = (total_bh < 256) ? total_bh : 256;") == 2
        ss = ss.replace(
            "const int grid = (total_bh < 256) ? total_bh : 256;",
            "const int grid = (total_bh < 512) ? total_bh : 512;",
        )
        sp.write_text(ss)

    # Optional B=1 w8g128_gemm_a16 WARPS=4 for N<=1024 (256 CTAs vs 128 CTAs on 142-SM L40S)
    if d1_warps4_n1024:
        bkp = dst / "backbone_kernels.cu"
        bks = bkp.read_text()
        old_l = (
            "    if (B == 1) {\n"
            "        const unsigned int gn8 = static_cast<unsigned int>((N + 7) / 8);\n"
            "        w8g128_gemm_a16_kernel<1, 8><<<dim3(gn8, 1), 256, 0, s>>>(\n"
            "            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),\n"
            "            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);\n"
            "    }"
        )
        new_l = (
            "    if (B == 1) {\n"
            "        if (N <= 1024) {\n"
            "            w8g128_gemm_a16_kernel<1, 4><<<dim3(gn, 1), 128, 0, s>>>(\n"
            "                reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),\n"
            "                reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);\n"
            "        } else {\n"
            "            const unsigned int gn8 = static_cast<unsigned int>((N + 7) / 8);\n"
            "            w8g128_gemm_a16_kernel<1, 8><<<dim3(gn8, 1), 256, 0, s>>>(\n"
            "                reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),\n"
            "                reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);\n"
            "        }\n"
            "    }"
        )
        assert bks.count(old_l) == 1, f"{tag}: b1 launch pattern mismatch"
        bks = bks.replace(old_l, new_l, 1)
        bkp.write_text(bks)

    bp = dst / "backbone.py"
    bs = bp.read_text()

    def sub(old, new, n=1):
        nonlocal bs
        assert bs.count(old) == n, (tag, old[:80], bs.count(old))
        bs = bs.replace(old, new)

    if no_sage_le_512:
        sub("use_sage = T >= 128", "use_sage = T > 512")

    if use_i8_row_prefill:
        shutil.copyfile("experiments/i8_row_s34.cu", dst / "i8_row_s34.cu")
        sub(
            "from quant_gemm import quantize_weight_i8_g128, w8a8_g128_gemm, w8a8_g128_mlp_swiglu_h128_q8, w8a16_g128_gemm",
            "from quant_gemm import (\n"
            "    quantize_weight_i8_g128, w8a8_g128_gemm, w8a8_g128_mlp_swiglu_h128_q8, w8a16_g128_gemm,\n"
            "    w8a8_i8_row_gemm, w8a8_i8_row_mlp_swiglu_h128_q8,\n"
            ")",
        )
        sub(
            '_sf_lib = load_cuda([os.path.join(_DIR, "s0_fp10_win32.cu")], name="s0_fp10_win32_k")',
            '_sf_lib = load_cuda([os.path.join(_DIR, "s0_fp10_win32.cu")], name="s0_fp10_win32_k")\n'
            '_i8r_lib = load_cuda([os.path.join(_DIR, "i8_row_s34.cu")], name="i8_row_s34_k")\n'
            'for _fn in ("rmsnorm_1024_q8_h1024_row_launch", "h128_q8_to_h2048_i8r_launch", "h128_q8_to_row_i8_3584_launch"):\n'
            '    getattr(_i8r_lib, _fn).restype = ctypes.c_int',
        )
        sub(
            'def _make_hadamard_128(device: torch.device) -> torch.Tensor:\n'
            '    """Normalized Sylvester Walsh-Hadamard matrix H_128 (fp32, H^T = H, H^2 = I)."""\n'
            '    h = torch.ones((1, 1), device=device, dtype=torch.float32)\n'
            '    for _ in range(7):\n'
            '        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)\n'
            '    return (h * (128.0 ** -0.5)).contiguous()',
            'def _make_hadamard_128(device: torch.device) -> torch.Tensor:\n'
            '    """Normalized Sylvester Walsh-Hadamard matrix H_128 (fp32, H^T = H, H^2 = I)."""\n'
            '    h = torch.ones((1, 1), device=device, dtype=torch.float32)\n'
            '    for _ in range(7):\n'
            '        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)\n'
            '    return (h * (128.0 ** -0.5)).contiguous()\n\n\n'
            'def _make_hadamard(n: int, device: torch.device) -> torch.Tensor:\n'
            '    h = torch.ones((1, 1), device=device, dtype=torch.float32)\n'
            '    k = 1\n'
            '    while k < n:\n'
            '        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)\n'
            '        k *= 2\n'
            '    return (h * (n ** -0.5)).contiguous()\n\n\n'
            'def _rotate_and_quantize_i8_row(w: torch.Tensor, h_mat: torch.Tensor):\n'
            '    N, K = w.shape\n'
            '    bh = h_mat.shape[0]\n'
            '    assert K % bh == 0\n'
            '    q = torch.empty((N, K), device=w.device, dtype=torch.int8)\n'
            '    sc = torch.empty((N,), device=w.device, dtype=torch.float32)\n'
            '    chunk = 2048\n'
            '    for i in range(0, N, chunk):\n'
            '        j = min(i + chunk, N)\n'
            '        wr = (w[i:j].float().view(j - i, K // bh, bh) @ h_mat).view(j - i, K)\n'
            '        s_ = _refine_scale(wr, 127)\n'
            '        q[i:j] = (wr / s_.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)\n'
            '        sc[i:j] = s_\n'
            '    return q, sc',
        )
        sub(
            '        h128 = _make_hadamard_128(self.device)',
            '        h128 = _make_hadamard_128(self.device)\n'
            '        h1024 = _make_hadamard(1024, self.device)\n'
            '        h2048 = _make_hadamard(2048, self.device)',
        )
        sub(
            '            w_gu_q, w_gu_sc = _rotate_and_quantize_i8_g128(w_gu_bf, h128)\n'
            '            w_dn_q, w_dn_sc = _rotate_and_quantize_i8_g128(weights[p + "mlp.down_proj.weight"], h128)\n'
            '            del w_gu_bf',
            '            w_gu_q, w_gu_sc = _rotate_and_quantize_i8_g128(w_gu_bf, h128)\n'
            '            w_gu_rq, w_gu_rsc = _rotate_and_quantize_i8_row(w_gu_bf, h1024)\n'
            '            w_dn_q, w_dn_sc = _rotate_and_quantize_i8_g128(weights[p + "mlp.down_proj.weight"], h128)\n'
            '            w_dn_rq, w_dn_rsc = _rotate_and_quantize_i8_row(weights[p + "mlp.down_proj.weight"], h128)\n'
            '            del w_gu_bf',
        )
        sub(
            '                "w_dn_q": w_dn_q,\n'
            '                "w_dn_sc": w_dn_sc,',
            '                "wg_rq": w_gu_rq[:dims.intermediate],\n'
            '                "wg_rsc": w_gu_rsc[:dims.intermediate],\n'
            '                "wu_rq": w_gu_rq[dims.intermediate:],\n'
            '                "wu_rsc": w_gu_rsc[dims.intermediate:],\n'
            '                "w_dn_q": w_dn_q,\n'
            '                "w_dn_sc": w_dn_sc,\n'
            '                "w_dn_rq": w_dn_rq,\n'
            '                "w_dn_rsc": w_dn_rsc,',
        )
        sub(
            '                w_qkvz_q, w_qkvz_sc = _rotate_and_quantize_i8_g128(w_qkvz_bf, h128)',
            '                w_qkvz_q, w_qkvz_sc = _rotate_and_quantize_i8_g128(w_qkvz_bf, h128)\n'
            '                w_qkvz_rq, w_qkvz_rsc = _rotate_and_quantize_i8_row(w_qkvz_bf, h1024)',
        )
        sub(
            '                w_out_q, w_out_sc = _rotate_and_quantize_i8_g128(weights[q + "out_proj.weight"], h128)',
            '                w_out_q, w_out_sc = _rotate_and_quantize_i8_g128(weights[q + "out_proj.weight"], h128)\n'
            '                w_out_rq, w_out_rsc = _rotate_and_quantize_i8_row(weights[q + "out_proj.weight"], h2048)',
        )
        sub(
            '                    w_qkvz_q=w_qkvz_q,\n'
            '                    w_qkvz_sc=w_qkvz_sc,',
            '                    w_qkvz_q=w_qkvz_q,\n'
            '                    w_qkvz_sc=w_qkvz_sc,\n'
            '                    w_qkvz_rq=w_qkvz_rq,\n'
            '                    w_qkvz_rsc=w_qkvz_rsc,',
        )
        sub(
            '                    w_out_q=w_out_q,\n'
            '                    w_out_sc=w_out_sc,',
            '                    w_out_q=w_out_q,\n'
            '                    w_out_sc=w_out_sc,\n'
            '                    w_out_rq=w_out_rq,\n'
            '                    w_out_rsc=w_out_rsc,',
        )
        sub(
            '                w_qkv_q, w_qkv_sc = _rotate_and_quantize_i8_g128(w_qkv_bf, h128)',
            '                w_qkv_q, w_qkv_sc = _rotate_and_quantize_i8_g128(w_qkv_bf, h128)\n'
            '                w_qkv_rq, w_qkv_rsc = _rotate_and_quantize_i8_row(w_qkv_bf, h1024)',
        )
        sub(
            '                w_o_q, w_o_sc = _rotate_and_quantize_i8_g128(weights[q + "o_proj.weight"], h128)',
            '                w_o_q, w_o_sc = _rotate_and_quantize_i8_g128(weights[q + "o_proj.weight"], h128)\n'
            '                w_o_rq, w_o_rsc = _rotate_and_quantize_i8_row(weights[q + "o_proj.weight"], h2048)',
        )
        sub(
            '                    w_qkv_q=w_qkv_q,\n'
            '                    w_qkv_sc=w_qkv_sc,\n'
            '                    w_o_q=w_o_q,\n'
            '                    w_o_sc=w_o_sc,',
            '                    w_qkv_q=w_qkv_q,\n'
            '                    w_qkv_sc=w_qkv_sc,\n'
            '                    w_qkv_rq=w_qkv_rq,\n'
            '                    w_qkv_rsc=w_qkv_rsc,\n'
            '                    w_o_q=w_o_q,\n'
            '                    w_o_sc=w_o_sc,\n'
            '                    w_o_rq=w_o_rq,\n'
            '                    w_o_rsc=w_o_rsc,',
        )
        sub('        del h128', '        del h128, h1024, h2048')

        # Prefill dispatch: use pure Triton i8_row for N >= 128 tokens (exact g128 fallback for N < 128)
        sub(
            '        norm_bf = torch.empty_like(h)\n'
            '        norm_q = torch.empty((N, d.hidden), device=dev, dtype=torch.int8)\n'
            '        norm_sc = torch.empty((N, d.hidden // 128), device=dev, dtype=torch.float32)',
            f'        use_i8r = (N >= {i8r_min_n})\n'
            '        norm_bf = torch.empty_like(h)\n'
            '        norm_q = torch.empty((N, d.hidden), device=dev, dtype=torch.int8)\n'
            '        norm_sc = torch.empty((N,) if use_i8r else (N, d.hidden // 128), device=dev, dtype=torch.float32)\n'
            '        act_rq_flat = torch.empty((N * d.intermediate,), device=dev, dtype=torch.int8) if use_i8r else None\n'
            '        act_rsc = torch.empty((N,), device=dev, dtype=torch.float32) if use_i8r else None\n'
            '        y_gdn_rq = act_rq_flat[:N * (d.lin_heads * d.lin_dv)].view(N, d.lin_heads * d.lin_dv) if use_i8r else None\n'
            '        out_attn_rq = act_rq_flat[:N * (d.n_heads * d.head_dim)].view(N, d.n_heads * d.head_dim) if use_i8r else None\n'
            '        mlp_act_rq = act_rq_flat.view(N, d.intermediate) if use_i8r else None',
        )
        # Layer 0 input norm
        sub(
            '        _check(\n'
            '            _bk_lib.rmsnorm_1024_q8_g128_launch(\n'
            '                ptr(h), ptr(self.layers[0]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),\n'
            '                ptr(norm_bf) if l0_is_gdn else _NULL,\n'
            '                ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '            ),\n'
            '            "rmsnorm_1024_q8_g128_launch",\n'
            '        )',
            '        if use_i8r:\n'
            '            _check(\n'
            '                _i8r_lib.rmsnorm_1024_q8_h1024_row_launch(\n'
            '                    ptr(h), ptr(self.layers[0]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),\n'
            '                    ptr(norm_bf) if l0_is_gdn else _NULL,\n'
            '                    ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '                ),\n'
            '                "rmsnorm_1024_q8_h1024_row_launch",\n'
            '            )\n'
            '        else:\n'
            '            _check(\n'
            '                _bk_lib.rmsnorm_1024_q8_g128_launch(\n'
            '                    ptr(h), ptr(self.layers[0]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),\n'
            '                    ptr(norm_bf) if l0_is_gdn else _NULL,\n'
            '                    ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '                ),\n'
            '                "rmsnorm_1024_q8_g128_launch",\n'
            '            )',
        )
        # GDN qkvz & out
        sub(
            '                w8a8_g128_gemm(norm_q, norm_sc, L["w_qkvz_q"], L["w_qkvz_sc"], gdn_packed)',
            '                if use_i8r:\n'
            '                    w8a8_i8_row_gemm(norm_q, norm_sc, L["w_qkvz_rq"], L["w_qkvz_rsc"], gdn_packed)\n'
            '                else:\n'
            '                    w8a8_g128_gemm(norm_q, norm_sc, L["w_qkvz_q"], L["w_qkvz_sc"], gdn_packed)',
        )
        sub(
            '                w8a8_g128_gemm(y_gdn_q, y_gdn_sc, L["w_out_q"], L["w_out_sc_prefill"], h, add_res=True)',
            '                if use_i8r:\n'
            '                    _check(_i8r_lib.h128_q8_to_h2048_i8r_launch(ptr(y_gdn_q), ptr(y_gdn_sc), ptr(y_gdn_rq), ptr(act_rsc), ctypes.c_int64(N), s), "h128_q8_to_h2048_i8r_launch")\n'
            '                    w8a8_i8_row_gemm(y_gdn_rq, act_rsc, L["w_out_rq"], L["w_out_rsc"], h, add_res=True)\n'
            '                else:\n'
            '                    w8a8_g128_gemm(y_gdn_q, y_gdn_sc, L["w_out_q"], L["w_out_sc_prefill"], h, add_res=True)',
        )
        # Attn qkv & o
        sub(
            '                w8a8_g128_gemm(norm_q, norm_sc, L["w_qkv_q"], L["w_qkv_sc"], attn_packed)',
            '                if use_i8r:\n'
            '                    w8a8_i8_row_gemm(norm_q, norm_sc, L["w_qkv_rq"], L["w_qkv_rsc"], attn_packed)\n'
            '                else:\n'
            '                    w8a8_g128_gemm(norm_q, norm_sc, L["w_qkv_q"], L["w_qkv_sc"], attn_packed)',
        )
        sub(
            '                w8a8_g128_gemm(out_attn_q, out_attn_sc, L["w_o_q"], L["w_o_sc_prefill"], h, add_res=True)',
            '                if use_i8r:\n'
            '                    _check(_i8r_lib.h128_q8_to_h2048_i8r_launch(ptr(out_attn_q), ptr(out_attn_sc), ptr(out_attn_rq), ptr(act_rsc), ctypes.c_int64(N), s), "h128_q8_to_h2048_i8r_launch")\n'
            '                    w8a8_i8_row_gemm(out_attn_rq, act_rsc, L["w_o_rq"], L["w_o_rsc"], h, add_res=True)\n'
            '                else:\n'
            '                    w8a8_g128_gemm(out_attn_q, out_attn_sc, L["w_o_q"], L["w_o_sc_prefill"], h, add_res=True)',
        )
        # post_attention_layernorm
        sub(
            '            _check(\n'
            '                _bk_lib.rmsnorm_1024_q8_g128_launch(\n'
            '                    ptr(h), ptr(L["post_norm_p1"]), ptr(norm_q), ptr(norm_sc), _NULL,\n'
            '                    ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '                ),\n'
            '                "rmsnorm_1024_q8_g128_launch",\n'
            '            )',
            '            if use_i8r:\n'
            '                _check(\n'
            '                    _i8r_lib.rmsnorm_1024_q8_h1024_row_launch(\n'
            '                        ptr(h), ptr(L["post_norm_p1"]), ptr(norm_q), ptr(norm_sc), _NULL,\n'
            '                        ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '                    ),\n'
            '                    "rmsnorm_1024_q8_h1024_row_launch",\n'
            '                )\n'
            '            else:\n'
            '                _check(\n'
            '                    _bk_lib.rmsnorm_1024_q8_g128_launch(\n'
            '                        ptr(h), ptr(L["post_norm_p1"]), ptr(norm_q), ptr(norm_sc), _NULL,\n'
            '                        ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '                    ),\n'
            '                    "rmsnorm_1024_q8_g128_launch",\n'
            '                )',
        )
        # MLP gate+up & down
        sub(
            '            w8a8_g128_mlp_swiglu_h128_q8(\n'
            '                norm_q, norm_sc, L["wg_q"], L["wg_sc_prefill"], L["wu_q"], L["wu_sc_prefill"],\n'
            '                self.h128_sign_bf, mlp_act_q, mlp_act_sc,\n'
            '            )\n'
            '            w8a8_g128_gemm(mlp_act_q, mlp_act_sc, L["w_dn_q"], L["w_dn_sc_prefill"], h, add_res=True)',
            '            if use_i8r:\n'
            '                w8a8_i8_row_mlp_swiglu_h128_q8(\n'
            '                    norm_q, norm_sc, L["wg_rq"], L["wg_rsc"], L["wu_rq"], L["wu_rsc"],\n'
            '                    self.h128_sign_bf, mlp_act_q, mlp_act_sc,\n'
            '                )\n'
            '                _check(_i8r_lib.h128_q8_to_row_i8_3584_launch(ptr(mlp_act_q), ptr(mlp_act_sc), ptr(mlp_act_rq), ptr(act_rsc), ctypes.c_int64(N), s), "h128_q8_to_row_i8_3584_launch")\n'
            '                w8a8_i8_row_gemm(mlp_act_rq, act_rsc, L["w_dn_rq"], L["w_dn_rsc"], h, add_res=True)\n'
            '            else:\n'
            '                w8a8_g128_mlp_swiglu_h128_q8(\n'
            '                    norm_q, norm_sc, L["wg_q"], L["wg_sc_prefill"], L["wu_q"], L["wu_sc_prefill"],\n'
            '                    self.h128_sign_bf, mlp_act_q, mlp_act_sc,\n'
            '                )\n'
            '                w8a8_g128_gemm(mlp_act_q, mlp_act_sc, L["w_dn_q"], L["w_dn_sc_prefill"], h, add_res=True)',
        )
        # Next layer input_layernorm
        sub(
            '                _check(\n'
            '                    _bk_lib.rmsnorm_1024_q8_g128_launch(\n'
            '                        ptr(h), ptr(self.layers[i + 1]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),\n'
            '                        ptr(norm_bf) if next_is_gdn else _NULL,\n'
            '                        ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '                    ),\n'
            '                    "rmsnorm_1024_q8_g128_launch",\n'
            '                )',
            '                if use_i8r:\n'
            '                    _check(\n'
            '                        _i8r_lib.rmsnorm_1024_q8_h1024_row_launch(\n'
            '                            ptr(h), ptr(self.layers[i + 1]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),\n'
            '                            ptr(norm_bf) if next_is_gdn else _NULL,\n'
            '                            ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '                        ),\n'
            '                        "rmsnorm_1024_q8_h1024_row_launch",\n'
            '                    )\n'
            '                else:\n'
            '                    _check(\n'
            '                        _bk_lib.rmsnorm_1024_q8_g128_launch(\n'
            '                            ptr(h), ptr(self.layers[i + 1]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),\n'
            '                            ptr(norm_bf) if next_is_gdn else _NULL,\n'
            '                            ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,\n'
            '                        ),\n'
            '                        "rmsnorm_1024_q8_g128_launch",\n'
            '                    )',
        )

    bp.write_text(bs)
    print(f"Built Stage 34 candidate {dst} (src={src_tag}, ns512={no_sage_le_512}, i8r={use_i8_row_prefill}, min_n={i8r_min_n}, fg512={flush_grid_512}, d1w4={d1_warps4_n1024})", flush=True)


if __name__ == "__main__":
    build_s34("s34_g128_nt_ns", "s32_cand_nt", no_sage_le_512=True, use_i8_row_prefill=False, flush_grid_512=True, d1_warps4_n1024=False)
    build_s34("s34_i8r_nt_ns_n1024", "s32_cand_nt", no_sage_le_512=True, use_i8_row_prefill=True, i8r_min_n=1024, flush_grid_512=True, d1_warps4_n1024=False)
    build_s34("s34_i8r_e8_ns_n1024", "s32_cand_e8_nt", no_sage_le_512=True, use_i8_row_prefill=True, i8r_min_n=1024, flush_grid_512=True, d1_warps4_n1024=False)
    if "--extra-w4" in sys.argv:
        build_s34("s34_g128_e8_ns_w4", "s32_cand_e8_nt", no_sage_le_512=True, use_i8_row_prefill=False, flush_grid_512=True, d1_warps4_n1024=True)
