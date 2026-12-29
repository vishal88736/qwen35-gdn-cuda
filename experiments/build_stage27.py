"""Build clean Stage 27 candidates combining all verified Stage 26 wins + INT9/INT10 g64_k win32 S0."""
import shutil
from pathlib import Path

from experiments.build_stage26 import patch_backbone_cu, patch_gdn_fused

BASE = Path("experiments/.build/compact21")


def patch_quant_gemm_27(src: str, mlp_b64_64x128: bool = True, mlp_s3: bool = True) -> str:
    old_mlp = """    if M <= 64:
        # 56 CTAs (vs 28) at M=64, N=3584 with 0 spills — saturates 58-SM L4 and beats 64x128 on 4050.
        BM, BN, nw, ns = 32, 128, 4, 2
    else:
        BM, BN, nw, ns = 64, 128, 8, 2"""
    m64_cfg = "64, 128, 8, 2" if mlp_b64_64x128 else "32, 128, 4, 2"
    if mlp_s3:
        new_mlp = f"""    if M <= 64:
        BM, BN, nw, ns = {m64_cfg}
    elif M <= 8192:
        BM, BN, nw, ns = 64, 128, 8, 3
    else:
        BM, BN, nw, ns = 64, 128, 8, 2"""
    else:
        new_mlp = f"""    if M <= 64:
        BM, BN, nw, ns = {m64_cfg}
    else:
        BM, BN, nw, ns = 64, 128, 8, 2"""
    assert src.count(old_mlp) == 1
    src = src.replace(old_mlp, new_mlp, 1)

    rm_kernel = """
@triton.jit
def _w8a16_g128_rowmaj_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_wsn, stride_wsk,
    stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
    for kg in range(0, n_k):
        k_offs = kg * BK + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0)
        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0)
        w_bf = (w.to(tl.float32) * ws[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w_bf), out_dtype=tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )
"""
    old_fn = "def w8a16_g128_gemm(x: torch.Tensor, w_q: torch.Tensor, w_sc: torch.Tensor, out: torch.Tensor) -> torch.Tensor:"
    assert src.count(old_fn) == 1
    src = src.replace(old_fn, rm_kernel + "\n\n" + old_fn, 1)
    old_body = """    if N > 65536:
        if M >= 64:
            BM, BN, nw, ns = 64, 64, 8, 3
        else:
            BM, BN, nw, ns = (16 if M <= 16 else 32), 32, 4, 3"""
    # Strictly restrict rowmaj 32x64_w4_s3 to 16 < M <= 32 so M=64 keeps 64x64_w4_s2/s3!
    new_body = """    if 16 < M <= 32 and (K % 128 == 0):
        BM, BN, nw, ns = 32, 64, 4, 3
        grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
        _w8a16_g128_rowmaj_kernel[grid](
            x, w_q, w_sc, out,
            M, N, K,
            x.stride(0), x.stride(1),
            w_q.stride(0), w_q.stride(1),
            w_sc.stride(0), w_sc.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=128,
            num_warps=nw, num_stages=ns,
        )
        return out
    if N > 65536:
        if M >= 64:
            BM, BN, nw, ns = 64, 64, 8, 3
        else:
            BM, BN, nw, ns = (16 if M <= 16 else 32), 64, 4, 3"""
    assert src.count(old_body) == 1
    return src.replace(old_body, new_body, 1)


def patch_backbone_py_27(src: str, lm_mode: str, lm_k: int, w8_m: float, w6_dn: bool, gt_layers: tuple, s0_bits: int) -> str:
    extra_load = '''
_rr_lib = load_cuda([os.path.join(_DIR, "rerank25_fast.cu")], name="rerank_fast_k")
_rr_lib.rerank_fast_launch.restype = ctypes.c_int
_w5_lib = load_cuda([os.path.join(_DIR, "w5_lm25.cu")], name="w5_lm25_k")
_w5_lib.w5g64_lm_gemv_launch.restype = ctypes.c_int
_w5_lib.rerank_hist_cap_launch.restype = ctypes.c_int
_w4_lib = load_cuda([os.path.join(_DIR, "w4_lm25.cu")], name="w4_lm25_k")
_w4_lib.w4g64_lm_gemv_launch.restype = ctypes.c_int
_w6b_lib = load_cuda([os.path.join(_DIR, "w6_b1_lib.cu")], name="w6_b1_k")
for _fn in ("w6_down_g64_launch", "w6_up_g64_launch", "w6_out_g64_launch"):
    getattr(_w6b_lib, _fn).restype = ctypes.c_int
_s0_lib = load_cuda([os.path.join(_DIR, "s0_win32_q.cu")], name="s0_win32_q_k")
for _fn in (
    "pack_s0_i9_g64_launch", "pack_s0_i10_g64_launch",
    "gdn_mega_win32_b64_i9_launch", "gdn_mega_win32_b64_i10_launch",
    "gdn_win32_flush_all18_i9_launch", "gdn_win32_flush_all18_i10_launch",
):
    getattr(_s0_lib, _fn).restype = ctypes.c_int
'''
    anchor = '    getattr(_bk_lib, _fn).restype = ctypes.c_int\n'
    assert src.count(anchor) == 1
    src = src.replace(anchor, anchor + extra_load, 1)

    pack_helpers = '''
def _rotate_and_quantize_w5_g64_split(w: torch.Tensor, h128: torch.Tensor):
    N, K = w.shape
    lo4 = torch.empty((N, K // 2), device=w.device, dtype=torch.uint8)
    hi1 = torch.empty((N, K // 8), device=w.device, dtype=torch.uint8)
    sc = torch.empty((N, K // 64), device=w.device, dtype=torch.float16)
    chunk = 4096
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wg = (w[i:j].float().view(j - i, K // 128, 128) @ h128).view(-1, 64)
        s_h = _refine_scale(wg, 15).half()
        s_f = s_h.float().clamp_min(1e-30)[:, None]
        u = ((wg / s_f).round().clamp(-15.0, 16.0).to(torch.int16) + 15).view(j - i, K).to(torch.uint8)
        lo4[i:j] = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
        hb = (u >> 4) & 1
        hv = hb[:, 0::8]
        for bit in range(1, 8):
            hv = hv | (hb[:, bit::8] << bit)
        hi1[i:j] = hv
        sc[i:j] = s_h.view(j - i, K // 64)
    return lo4, hi1, sc

def _rotate_and_quantize_w4_g64(w: torch.Tensor, h128: torch.Tensor):
    N, K = w.shape
    q4 = torch.empty((N, K // 2), device=w.device, dtype=torch.uint8)
    sc = torch.empty((N, K // 64), device=w.device, dtype=torch.float16)
    chunk = 4096
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wg = (w[i:j].float().view(j - i, K // 128, 128) @ h128).view(-1, 64)
        s_h = _refine_scale(wg, 7).half()
        s_f = s_h.float().clamp_min(1e-30)[:, None]
        u = ((wg / s_f).round().clamp(-7.0, 8.0).to(torch.int16) + 7).view(j - i, K).to(torch.uint8)
        q4[i:j] = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
        sc[i:j] = s_h.view(j - i, K // 64)
    return q4, sc

def _rotate_and_quantize_w6_g64_split(w: torch.Tensor, h128: torch.Tensor):
    N, K = w.shape
    lo = torch.empty((N, K // 2), device=w.device, dtype=torch.uint8)
    hi = torch.empty((N, K // 4), device=w.device, dtype=torch.uint8)
    sc = torch.empty((N, K // 64), device=w.device, dtype=torch.float16)
    chunk = 2048
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wg = (w[i:j].float().view(j - i, K // 128, 128) @ h128).view(-1, 64)
        s_h = _refine_scale(wg, 31).half()
        s_f = s_h.float().clamp_min(1e-30)[:, None]
        u = ((wg / s_f).round().clamp(-31.0, 32.0).to(torch.int16) + 31).view(j - i, K).to(torch.uint8)
        lo[i:j] = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
        qh = (u >> 4).view(j - i, -1, 4)
        hi[i:j] = qh[..., 0] | (qh[..., 1] << 2) | (qh[..., 2] << 4) | (qh[..., 3] << 6)
        sc[i:j] = s_h.view(j - i, K // 64)
    return lo, hi, sc
'''
    src = src.replace("def _rotate_bf16(", pack_helpers + "\ndef _rotate_bf16(", 1)

    old_lm_init = "        self.lm_w6_lo4, self.lm_w6_hi2, self.lm_w6_sc = _rotate_and_quantize_w6_g128_split(embed, h128)"
    if lm_mode == "w5":
        new_lm_init = "        self.lm_w5_lo4, self.lm_w5_hi1, self.lm_w5_sc = _rotate_and_quantize_w5_g64_split(embed, h128)"
    elif lm_mode == "w4":
        new_lm_init = "        self.lm_w4_q4, self.lm_w4_sc = _rotate_and_quantize_w4_g64(embed, h128)"
    else:
        raise ValueError(lm_mode)
    assert src.count(old_lm_init) == 1
    src = src.replace(old_lm_init, new_lm_init, 1)

    old_l_dict = '            if t == "linear_attention":'
    add_pack = ""
    if w6_dn:
        add_pack += '            L["dn6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.down_proj.weight"], h128)\n'
    if gt_layers:
        add_pack += f'            if i in {tuple(gt_layers)!r}:\n'
        add_pack += '                L["gt6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.gate_proj.weight"], h128)\n'
    assert src.count(old_l_dict) == 1
    src = src.replace(old_l_dict, add_pack + old_l_dict, 1)

    # Init & release s0_lo/hi/sc buffers
    src = src.replace(
        "\n        self._win_s0_all = None\n",
        "\n        self._win_s0_all = None\n        self._s0_lo_all = None\n        self._s0_hi_all = None\n        self._s0_sc_all = None\n",
    )
    src = src.replace(
        "\n            self._win_s0_all = None\n",
        "\n            self._win_s0_all = None\n            self._s0_lo_all = None\n            self._s0_hi_all = None\n            self._s0_sc_all = None\n",
    )
    old_win_alloc = """        if B >= 32:
            self._win_s0_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.float16)
            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dk), device=dev, dtype=torch.float16)
            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dv), device=dev, dtype=torch.float16)
            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 32), device=dev, dtype=torch.float32)
            self.ssm_states = [self._win_s0_all[g] for g in range(n_gdn)]"""
    if s0_bits in (9, 10):
        hi_w = 16 if s0_bits == 9 else 32
        new_win_alloc = f"""        if B >= 32:
            self._win_s0_all = None
            self._s0_lo_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.uint8)
            self._s0_hi_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, {hi_w}), device=dev, dtype=torch.uint8)
            self._s0_sc_all = torch.empty((n_gdn, B, d.lin_heads, 2, d.lin_dv), device=dev, dtype=torch.float16)
            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dk), device=dev, dtype=torch.float16)
            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dv), device=dev, dtype=torch.float16)
            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 32), device=dev, dtype=torch.float32)
            self.ssm_states = None"""
    else:
        new_win_alloc = old_win_alloc
    assert src.count(old_win_alloc) == 1
    src = src.replace(old_win_alloc, new_win_alloc, 1)

    if s0_bits in (9, 10):
        # Allocate single temporary [B, H, D, D] fp16 buffer inside _prefill_chunk and pack into s0_lo/hi/sc per layer
        old_pf_buf = "        qkv_c = torch.empty((B, T, C), device=dev, dtype=dt)"
        new_pf_buf = (
            old_pf_buf
            + "\n        s0_tmp = torch.empty((B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.float16) if self._s0_lo_all is not None else None"
        )
        assert src.count(old_pf_buf) == 1
        src = src.replace(old_pf_buf, new_pf_buf, 1)

        old_gdn_pf = """                if should_use_fused_gdn_q8(B, T, dev):
                    gdn_prefill_fused_gated_q8(
                        qkv_c, a_buf, b_buf, L["A_log"], L["dt_bias"],
                        gdn_packed, L["norm_w"], self.h64_sign_bf,
                        y_gdn_q, y_gdn_sc, self.ssm_states[slot][b0:b1],
                        _GDN_Z_OFF, eps,
                    )
                else:
                    o_gdn, _ = gdn_prefill_fast(
                        qkv_c, a_buf, b_buf, L["A_log"], L["dt_bias"], S_out=self.ssm_states[slot][b0:b1]
                    )
                    _check(
                        _bk_lib.gated_rmsnorm_strided_q8_g128_launch(
                            ptr(o_gdn), ptr(gdn_packed), ptr(L["norm_w"]), ptr(y_gdn_q), ptr(y_gdn_sc),
                            ctypes.c_int64(N * d.lin_heads), ctypes.c_int(_GDN_QKVZ_STRIDE),
                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                        ),
                        "gated_rmsnorm_strided_q8_g128_launch",
                    )"""
        new_gdn_pf = f"""                s_dst = s0_tmp if s0_tmp is not None else self.ssm_states[slot][b0:b1]
                if should_use_fused_gdn_q8(B, T, dev):
                    gdn_prefill_fused_gated_q8(
                        qkv_c, a_buf, b_buf, L["A_log"], L["dt_bias"],
                        gdn_packed, L["norm_w"], self.h64_sign_bf,
                        y_gdn_q, y_gdn_sc, s_dst,
                        _GDN_Z_OFF, eps,
                    )
                else:
                    o_gdn, _ = gdn_prefill_fast(
                        qkv_c, a_buf, b_buf, L["A_log"], L["dt_bias"], S_out=s_dst
                    )
                    _check(
                        _bk_lib.gated_rmsnorm_strided_q8_g128_launch(
                            ptr(o_gdn), ptr(gdn_packed), ptr(L["norm_w"]), ptr(y_gdn_q), ptr(y_gdn_sc),
                            ctypes.c_int64(N * d.lin_heads), ctypes.c_int(_GDN_QKVZ_STRIDE),
                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                        ),
                        "gated_rmsnorm_strided_q8_g128_launch",
                    )
                if s0_tmp is not None:
                    _check(
                        _s0_lib.pack_s0_i{s0_bits}_g64_launch(
                            ptr(s0_tmp), ptr(self._s0_lo_all[slot][b0:b1]),
                            ptr(self._s0_hi_all[slot][b0:b1]), ptr(self._s0_sc_all[slot][b0:b1]),
                            ctypes.c_int(B * d.lin_heads), s,
                        ),
                        "pack_s0_i{s0_bits}_g64_launch",
                    )"""
        assert src.count(old_gdn_pf) == 1
        src = src.replace(old_gdn_pf, new_gdn_pf, 1)

        old_mega = """                    _check(
                        _bk_lib.gdn_mega_win32_b64_launch(
                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L["conv_w"]),
                            ptr(self.ba_buf), ptr(L["A_log"]), ptr(L["dt_bias"]), ptr(L["norm_w"]),
                            ptr(self.ssm_states[slot]), ptr(self.win_k[slot]), ptr(self.win_u[slot]),
                            ptr(self.win_g[slot]), ptr(self.win_pos),
                            ptr(yq) if use_w8a8 else ptr(self.gdn_y), ptr(ysc) if use_w8a8 else _NULL,
                            ctypes.c_int(B), ctypes.c_int(_GDN_QKVZ_STRIDE),
                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                        ),
                        "gdn_mega_win32_b64_launch",
                    )"""
        new_mega = f"""                    _check(
                        _s0_lib.gdn_mega_win32_b64_i{s0_bits}_launch(
                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L["conv_w"]),
                            ptr(self.ba_buf), ptr(L["A_log"]), ptr(L["dt_bias"]), ptr(L["norm_w"]),
                            ptr(self._s0_lo_all[slot]), ptr(self._s0_hi_all[slot]), ptr(self._s0_sc_all[slot]),
                            ptr(self.win_k[slot]), ptr(self.win_u[slot]),
                            ptr(self.win_g[slot]), ptr(self.win_pos),
                            ptr(yq) if use_w8a8 else ptr(self.gdn_y), ptr(ysc) if use_w8a8 else _NULL,
                            ctypes.c_int(B), ctypes.c_int(_GDN_QKVZ_STRIDE),
                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                        ),
                        "gdn_mega_win32_b64_i{s0_bits}_launch",
                    )"""
        assert src.count(old_mega) == 1
        src = src.replace(old_mega, new_mega, 1)

        old_flush = """            _check(
                _bk_lib.gdn_win32_flush_all18_launch(
                    ptr(self._win_s0_all), ptr(self._win_k_all), ptr(self._win_u_all), ptr(self._win_g_all),
                    ptr(self.win_pos), ctypes.c_int(B), ctypes.c_int(len(self._gdn_layer_ids)), s,
                ),
                "gdn_win32_flush_all18_launch",
            )"""
        new_flush = f"""            _check(
                _s0_lib.gdn_win32_flush_all18_i{s0_bits}_launch(
                    ptr(self._s0_lo_all), ptr(self._s0_hi_all), ptr(self._s0_sc_all),
                    ptr(self._win_k_all), ptr(self._win_u_all), ptr(self._win_g_all),
                    ptr(self.win_pos), ctypes.c_int(B), ctypes.c_int(len(self._gdn_layer_ids)), s,
                ),
                "gdn_win32_flush_all18_i{s0_bits}_launch",
            )"""
        assert src.count(old_flush) == 1
        src = src.replace(old_flush, new_flush, 1)

    # Histogram buffers
    old_chunk_max = "        self.lm_chunk_max = torch.empty((B, 32), device=dev, dtype=torch.float32)"
    new_chunk_max = (
        old_chunk_max
        + "\n        self.lm_hist = torch.empty((B, 256), device=dev, dtype=torch.int32) if B <= 2 else None"
        + "\n        self.lm_gcnt = torch.empty((B,), device=dev, dtype=torch.int32) if B <= 2 else None"
    )
    assert src.count(old_chunk_max) == 1
    src = src.replace(old_chunk_max, new_chunk_max, 1)
    src = src.replace(
        "        self.lm_chunk_max = None",
        "        self.lm_chunk_max = None\n        self.lm_hist = None\n        self.lm_gcnt = None",
    )

    for x_name, out_name in (("norm_last", "logits"), ("norm_buf", "self.decode_logits_buf")):
        old_head = f"""            _check(
                _bk_lib.w6a16_g128_lm_gemv_launch(
                    ptr(self.lm_x_rot), ptr(self.lm_w6_lo4), ptr(self.lm_w6_hi2), ptr(self.lm_w6_sc),
                    ptr({out_name}), ctypes.c_int(B), ctypes.c_int(d.vocab), s,
                ),
                "w6a16_g128_lm_gemv_launch",
            )
            lm_margin = 3.5"""
        if lm_mode == "w5":
            new_head = f"""            _check(
                _w5_lib.w5g64_lm_gemv_launch(
                    ptr(self.lm_x_rot), ptr(self.lm_w5_lo4), ptr(self.lm_w5_hi1), ptr(self.lm_w5_sc),
                    ptr({out_name}), ctypes.c_int(B), ctypes.c_int(d.vocab), s,
                ),
                "w5g64_lm_gemv_launch",
            )
            lm_margin = 12.0"""
        else:
            new_head = f"""            _check(
                _w4_lib.w4g64_lm_gemv_launch(
                    ptr(self.lm_x_rot), ptr(self.lm_w4_q4), ptr(self.lm_w4_sc),
                    ptr({out_name}), ctypes.c_int(B), ctypes.c_int(d.vocab), s,
                ),
                "w4g64_lm_gemv_launch",
            )
            lm_margin = 16.0"""
        assert src.count(old_head) == 1, out_name
        src = src.replace(old_head, new_head, 1)

        old_rr = f"""        if B >= 8:
            _check(
                _bk_lib.lm_rerank_bf16_1pass_launch(
                    ptr({x_name}), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_chunk_cnt),
                    ptr(self.lm_cands), ptr({out_name}), ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_1pass_launch",
            )
        else:
            _check(
                _bk_lib.lm_rerank_bf16_launch(
                    ptr({x_name}), ptr(self.embed), ptr(self.lm_chunk_max), ptr({out_name}),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_launch",
            )"""
        new_rr = f"""        if B <= 2 and (d.vocab & 7) == 0:
            _check(
                _w5_lib.rerank_hist_cap_launch(
                    ptr({x_name}), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),
                    ptr(self.lm_gcnt), ptr({out_name}), ctypes.c_int(B), ctypes.c_int(d.vocab),
                    ctypes.c_float(lm_margin), ctypes.c_int({lm_k}), s,
                ),
                "rerank_hist_cap_launch",
            )
        elif (d.vocab & 7) == 0:
            _check(
                _rr_lib.rerank_fast_launch(
                    ptr({x_name}), ptr(self.embed), ptr(self.lm_chunk_max), ptr({out_name}),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "rerank_fast_launch",
            )
        else:
            _check(
                _bk_lib.lm_rerank_bf16_launch(
                    ptr({x_name}), ptr(self.embed), ptr(self.lm_chunk_max), ptr({out_name}),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_launch",
            )"""
        assert src.count(old_rr) == 1, out_name
        src = src.replace(old_rr, new_rr, 1)

    assert src.count("lm_margin = 1.0") == 4
    src = src.replace("lm_margin = 1.0", f"lm_margin = {w8_m}")

    if w6_dn or gt_layers:
        old_m = """                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)
                _check(
                    _bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s),
                    "swiglu_packed_launch",
                )
                self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)"""
        lines = []
        if gt_layers:
            lines.append('                if B == 1 and "gt6" in L:')
            lines.append('                    gl, gh, gs = L["gt6"]')
            lines.append('                    _check(_w6b_lib.w6_up_g64_launch(ptr(norm_buf), ptr(gl), ptr(gh), ptr(gs), ptr(self.mlp_gu), s), "w6_gate")')
            lines.append('                    _check(_bk_lib.w8g128_gemm_a16_launch(ptr(norm_buf), ptr(L["wu_q"]), ptr(L["wu_sc"]), ctypes.c_void_p(self.mlp_gu.data_ptr() + d.intermediate * 2), ctypes.c_int(1), ctypes.c_int(d.intermediate), ctypes.c_int(H), s), "w8_up")')
            lines.append('                else:')
            lines.append('                    self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)')
        else:
            lines.append('                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)')
        lines.append('                _check(_bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s), "swiglu_packed_launch")')
        if w6_dn:
            lines.append('                if B == 1:')
            lines.append('                    dl, dh, ds = L["dn6"]')
            lines.append('                    _check(_w6b_lib.w6_down_g64_launch(ptr(self.mlp_act), ptr(dl), ptr(dh), ptr(ds), ptr(res_buf), s), "w6_down")')
            lines.append('                else:')
            lines.append('                    self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)')
        else:
            lines.append('                self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)')
        assert src.count(old_m) == 1
        src = src.replace(old_m, "\n".join(lines), 1)
    return src


def build(name: str, lm_mode: str, lm_k: int, w6_dn: bool, gt_layers: tuple, s0_bits: int, mlp_b64_64x128: bool = True):
    dst = Path("experiments/.build") / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in BASE.iterdir():
        if f.is_file() and f.suffix in (".py", ".cu"):
            shutil.copy2(f, dst / f.name)
    for cu in ("rerank25_fast.cu", "w5_lm25.cu", "w4_lm25.cu", "w6_b1_lib.cu", "s0_win32_q.cu"):
        shutil.copy2(Path("experiments") / cu, dst / cu)
    (dst / "backbone_kernels.cu").write_text(patch_backbone_cu((BASE / "backbone_kernels.cu").read_text()))
    (dst / "quant_gemm.py").write_text(patch_quant_gemm_27((BASE / "quant_gemm.py").read_text(), mlp_b64_64x128=mlp_b64_64x128, mlp_s3=True))
    (dst / "gdn_fused_epilogue.py").write_text(patch_gdn_fused((BASE / "gdn_fused_epilogue.py").read_text(), enable_b1_t512=True))
    (dst / "backbone.py").write_text(patch_backbone_py_27(
        (BASE / "backbone.py").read_text(), lm_mode, lm_k, 3.5, w6_dn, gt_layers, s0_bits,
    ))
    print(f"Built {dst}", flush=True)


if __name__ == "__main__":
    build("stage27_w4_dn_i10", "w4", 2048, True, (), 10)
    build("stage27_w4_dn_i9", "w4", 2048, True, (), 9)
    build("stage27_w5_k1024_dngt_i10", "w5", 1024, True, tuple(range(24)), 10)
    build("stage27_w5_k512_dn_i9", "w5", 512, True, (), 9)
    build("stage27_w4_dn_gt16_i10", "w4", 2048, True, tuple(range(8, 24)), 10)
