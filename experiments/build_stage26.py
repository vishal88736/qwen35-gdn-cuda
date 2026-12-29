"""Build clean, isolated Stage 26 candidates from compact21.

Always included (verified bit-exact or strictly verified wins):
- __ldcs + __ldg in w6a16_g128_lm_gemv_kernel (+5.5% B1 W6 BW)
- rerank25_fast.cu (49-157x faster exact rerank; fixes 7,760-barrier bug; w8_margin=3.5 for B>=3)
- quant_gemm.py:
  - KEEP compact21's optimal M=4096 w8a8 GEMM tiles (rejected gemm_tune25 regressions)
  - MLP M=4096: num_stages=3 (interleaved -0.58 ms across 24 layers)
  - MLP M<=64: 64x128_w8_s2 (interleaved -15.2%, 0 spills vs 2 spills on B64)
  - w8a16_g128_gemm M=32: row-major coalesced tl.trans(w_bf) with BM=32, BN=64, nw=4, ns=3 (saves 0.31 ms/step)
- Excluded (rejected by benchmarks): win32 warp shuffle, kkt_solve_16, fused_conv_gdn25, 28-CTA gu_swiglu, factor_ws.
"""
import shutil
from pathlib import Path

BASE = Path("experiments/.build/compact21")


def patch_backbone_cu(src: str) -> str:
    old_ld = """    const uint4 lo_v = *reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16);
    const uint2 hi_v = *reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8);
    const float sc = __half2float(w_sc[(int64_t)n * 8 + (lane >> 2)]);"""
    new_ld = """    const uint4 lo_v = __ldcs(reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16));
    const uint2 hi_v = __ldcs(reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8));
    const float sc = __half2float(__ldcs(w_sc + (int64_t)n * 8 + (lane >> 2)));"""
    assert src.count(old_ld) == 1
    src = src.replace(old_ld, new_ld, 1)

    old_x = 'const bf16x8 xv = *reinterpret_cast<const bf16x8*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8);\n                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xv.v);'
    new_x = 'const uint4 xu_ = __ldg(reinterpret_cast<const uint4*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8));\n                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu_);'
    assert src.count(old_x) == 2
    src = src.replace(old_x, new_x)
    return src


def patch_quant_gemm(src: str, use_m32_rm: bool = True, mlp_s3: bool = True) -> str:
    # 1) MLP tile upgrade: M<=64 -> 64x128_w8_s2 (-15.2%, 0 spills); M<=8192 -> s3 if enabled (-0.58 ms).
    old_mlp = """    if M <= 64:
        # 56 CTAs (vs 28) at M=64, N=3584 with 0 spills — saturates 58-SM L4 and beats 64x128 on 4050.
        BM, BN, nw, ns = 32, 128, 4, 2
    else:
        BM, BN, nw, ns = 64, 128, 8, 2"""
    if mlp_s3:
        new_mlp = """    if M <= 64:
        BM, BN, nw, ns = 64, 128, 8, 2
    elif M <= 8192:
        BM, BN, nw, ns = 64, 128, 8, 3
    else:
        BM, BN, nw, ns = 64, 128, 8, 2"""
    else:
        new_mlp = """    if M <= 64:
        BM, BN, nw, ns = 64, 128, 8, 2
    else:
        BM, BN, nw, ns = 64, 128, 8, 2"""
    assert src.count(old_mlp) == 1
    src = src.replace(old_mlp, new_mlp, 1)

    # 2) W8A16 M=32: row-major coalesced load + tl.trans(w_bf) with 32x64_w4_s3 (6.209 vs 6.522 ms/step).
    if use_m32_rm:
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
            BM, BN, nw, ns = (16 if M <= 16 else 32), 32, 4, 3
    elif M >= 64 and K == 1024 and N >= 8192:
        BM, BN, nw, ns = 64, 64, 4, 2
    elif M >= 64:
        BM, BN, nw, ns = 32, 64, 4, (3 if K >= 3584 else 2)
    else:
        BM = 16 if M <= 16 else 32
        BN, nw, ns = 64, 4, (2 if K == 1024 else 3)
    grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
    _w8a16_g128_gemm_kernel[grid]("""
        new_body = """    if 16 < M <= 64 and (K % 128 == 0):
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
            BM, BN, nw, ns = (16 if M <= 16 else 32), 64, 4, 3
    elif M >= 64 and K == 1024 and N >= 8192:
        BM, BN, nw, ns = 64, 64, 4, 2
    elif M >= 64:
        BM, BN, nw, ns = 32, 64, 4, (3 if K >= 3584 else 2)
    else:
        BM = 16 if M <= 16 else 32
        BN, nw, ns = 64, 4, (2 if K == 1024 else 3)
    grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
    _w8a16_g128_gemm_kernel[grid]("""
        assert src.count(old_body) == 1
        src = src.replace(old_body, new_body, 1)
    return src


def patch_gdn_fused(src: str, enable_b1_t512: bool) -> str:
    if not enable_b1_t512:
        return src
    old = "return T >= 64 and (B * 16 >= _get_num_sms(device) * 2)"
    new = "return T >= 512 or (T >= 64 and (B * 16 >= _get_num_sms(device) * 2))"
    assert src.count(old) == 1
    return src.replace(old, new, 1)


def patch_backbone_py(
    src: str,
    lm_mode: str,
    lm_k: int,
    w8_m: float,
    w6_ops: str,
    attn37_qkv_bf16: bool,
    w8a8_min_b: int,
) -> str:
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
    if lm_mode == "w6":
        new_lm_init = old_lm_init
    elif lm_mode == "w5":
        new_lm_init = "        self.lm_w5_lo4, self.lm_w5_hi1, self.lm_w5_sc = _rotate_and_quantize_w5_g64_split(embed, h128)"
    elif lm_mode == "w4":
        new_lm_init = "        self.lm_w4_q4, self.lm_w4_sc = _rotate_and_quantize_w4_g64(embed, h128)"
    else:
        raise ValueError(lm_mode)
    assert src.count(old_lm_init) == 1
    src = src.replace(old_lm_init, new_lm_init, 1)

    # Pack B1 W6g64 weights
    ops = set(w6_ops.split("_")) if w6_ops != "none" else set()
    if ops:
        old_l_dict = '            if t == "linear_attention":'
        add_pack = ""
        if "dn" in ops:
            add_pack += '            L["dn6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.down_proj.weight"], h128)\n'
        if "gt" in ops:
            add_pack += '            L["gt6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.gate_proj.weight"], h128)\n'
        if "up" in ops:
            add_pack += '            L["up6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.up_proj.weight"], h128)\n'
        assert src.count(old_l_dict) == 1
        src = src.replace(old_l_dict, add_pack + old_l_dict, 1)
        if "out" in ops:
            old_gdn_out = '                w_out_q, w_out_sc = _rotate_and_quantize_i8_g128(weights[q + "out_proj.weight"], h128)'
            new_gdn_out = old_gdn_out + '\n                L["out6"] = _rotate_and_quantize_w6_g64_split(weights[q + "out_proj.weight"], h128)'
            old_attn_o = '                w_o_q, w_o_sc = _rotate_and_quantize_i8_g128(weights[q + "o_proj.weight"], h128)'
            new_attn_o = old_attn_o + '\n                L["out6"] = _rotate_and_quantize_w6_g64_split(weights[q + "o_proj.weight"], h128)'
            assert src.count(old_gdn_out) == 1 and src.count(old_attn_o) == 1
            src = src.replace(old_gdn_out, new_gdn_out, 1).replace(old_attn_o, new_attn_o, 1)

    # Selective BF16 prefill qkv for attention layers 3 & 7
    if attn37_qkv_bf16:
        old_attn_qkv = '                w_qkv_q, w_qkv_sc = _rotate_and_quantize_i8_g128(w_qkv_bf, h128)'
        new_attn_qkv = (
            old_attn_qkv
            + '\n                if i in (3, 7):'
            + '\n                    L["prefill_qkv_bf16"] = True'
            + '\n                    L["w_qkv_bf_t"] = _rotate_bf16(w_qkv_bf, h128).t().contiguous()'
        )
        assert src.count(old_attn_qkv) == 1
        src = src.replace(old_attn_qkv, new_attn_qkv, 1)

        # Ensure norm_bf is written before layers 3 and 7 during prefill
        old_next_gdn = '                next_is_gdn = self.layers[i + 1]["type"] == "linear_attention"'
        new_next_gdn = '                next_is_gdn = (self.layers[i + 1]["type"] == "linear_attention") or self.layers[i + 1].get("prefill_qkv_bf16", False)'
        assert src.count(old_next_gdn) == 1
        src = src.replace(old_next_gdn, new_next_gdn, 1)

        old_attn_mm = '                w8a8_g128_gemm(norm_q, norm_sc, L["w_qkv_q"], L["w_qkv_sc"], attn_packed)'
        new_attn_mm = (
            '                if L.get("prefill_qkv_bf16"):\n'
            '                    torch.mm(norm_bf, L["w_qkv_bf_t"], out=attn_packed)\n'
            '                else:\n'
            '                    w8a8_g128_gemm(norm_q, norm_sc, L["w_qkv_q"], L["w_qkv_sc"], attn_packed)'
        )
        assert src.count(old_attn_mm) == 1
        src = src.replace(old_attn_mm, new_attn_mm, 1)

    # Histogram buffers for hist-capped rerank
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

    # Optional w8a8 decode threshold (e.g. B >= 32 instead of B >= 64)
    if w8a8_min_b != 64:
        for nm in ("lm_act_q", "lm_act_sc", "d_act_q_flat", "d_act_sc_flat"):
            old_line = f"if B >= 64 else None"
            assert src.count(old_line) >= 1
        src = src.replace("if B >= 64 else None", f"if B >= {w8a8_min_b} else None")
        src = src.replace("        use_w8a8 = B >= 64\n", f"        use_w8a8 = B >= {w8a8_min_b}\n")
        assert src.count("        if B >= 64:\n") == 2
        src = src.replace("        if B >= 64:\n", f"        if B >= {w8a8_min_b}:\n")

    # LM head launch & rerank in BOTH prefill and decode
    for x_name, out_name in (("norm_last", "logits"), ("norm_buf", "self.decode_logits_buf")):
        old_head = f"""            _check(
                _bk_lib.w6a16_g128_lm_gemv_launch(
                    ptr(self.lm_x_rot), ptr(self.lm_w6_lo4), ptr(self.lm_w6_hi2), ptr(self.lm_w6_sc),
                    ptr({out_name}), ctypes.c_int(B), ctypes.c_int(d.vocab), s,
                ),
                "w6a16_g128_lm_gemv_launch",
            )
            lm_margin = 3.5"""
        if lm_mode == "w6":
            new_head = old_head
        elif lm_mode == "w5":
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
        if lm_mode in ("w5", "w4"):
            small_rr = f"""        if B <= 2 and (d.vocab & 7) == 0:
            _check(
                _w5_lib.rerank_hist_cap_launch(
                    ptr({x_name}), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),
                    ptr(self.lm_gcnt), ptr({out_name}), ctypes.c_int(B), ctypes.c_int(d.vocab),
                    ctypes.c_float(lm_margin), ctypes.c_int({lm_k}), s,
                ),
                "rerank_hist_cap_launch",
            )
        elif (d.vocab & 7) == 0:"""
        else:
            small_rr = "        if (d.vocab & 7) == 0:"
        new_rr = f"""{small_rr}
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

    # Patch B=1 decode MLP
    if ops & {"dn", "gt", "up"}:
        old_m = """                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)
                _check(
                    _bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s),
                    "swiglu_packed_launch",
                )
                self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)"""
        lines = []
        if "gt" in ops and "up" in ops:
            lines.append('                if B == 1:')
            lines.append('                    gl, gh, gs = L["gt6"]')
            lines.append('                    ul, uh, us = L["up6"]')
            lines.append('                    _check(_w6b_lib.w6_up_g64_launch(ptr(norm_buf), ptr(gl), ptr(gh), ptr(gs), ptr(self.mlp_gu), s), "w6_gate")')
            lines.append('                    _check(_w6b_lib.w6_up_g64_launch(ptr(norm_buf), ptr(ul), ptr(uh), ptr(us), ctypes.c_void_p(self.mlp_gu.data_ptr() + d.intermediate * 2), s), "w6_up")')
            lines.append('                else:')
            lines.append('                    self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)')
        elif "gt" in ops:
            lines.append('                if B == 1:')
            lines.append('                    gl, gh, gs = L["gt6"]')
            lines.append('                    _check(_w6b_lib.w6_up_g64_launch(ptr(norm_buf), ptr(gl), ptr(gh), ptr(gs), ptr(self.mlp_gu), s), "w6_gate")')
            lines.append('                    _check(_bk_lib.w8g128_gemm_a16_launch(ptr(norm_buf), ptr(L["wu_q"]), ptr(L["wu_sc"]), ctypes.c_void_p(self.mlp_gu.data_ptr() + d.intermediate * 2), ctypes.c_int(1), ctypes.c_int(d.intermediate), ctypes.c_int(H), s), "w8_up")')
            lines.append('                else:')
            lines.append('                    self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)')
        else:
            lines.append('                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)')
        lines.append('                _check(_bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s), "swiglu_packed_launch")')
        if "dn" in ops:
            lines.append('                if B == 1:')
            lines.append('                    dl, dh, ds = L["dn6"]')
            lines.append('                    _check(_w6b_lib.w6_down_g64_launch(ptr(self.mlp_act), ptr(dl), ptr(dh), ptr(ds), ptr(res_buf), s), "w6_down")')
            lines.append('                else:')
            lines.append('                    self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)')
        else:
            lines.append('                self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)')
        assert src.count(old_m) == 1
        src = src.replace(old_m, "\n".join(lines), 1)

    # Patch B=1 decode out_proj / o_proj
    if "out" in ops:
        for old_o, y_expr in (
            ('self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)', "self.gdn_y"),
            ('self._decode_lin(self.attn_out, L["w_o_q"], L["w_o_sc"], res_buf, B, H, d.n_heads * d.head_dim, s)', "self.attn_out"),
        ):
            idx = src.find(old_o)
            assert idx != -1, old_o
            # Match indentation of occurrence
            line_start = src.rfind("\n", 0, idx) + 1
            ind = src[line_start:idx]
            rep = (
                f'if B == 1:\n'
                f'{ind}    ol, oh, os_ = L["out6"]\n'
                f'{ind}    _check(_w6b_lib.w6_out_g64_launch(ptr({y_expr}), ptr(ol), ptr(oh), ptr(os_), ptr(res_buf), s), "w6_out")\n'
                f'{ind}else:\n'
                f'{ind}    {old_o}'
            )
            # Replace ALL occurrences of gdn_y out_proj (win_k and fallback) and attn_out o_proj
            src = src.replace(ind + old_o, ind + rep)
    return src


def build(
    name: str,
    lm_mode: str,
    lm_k: int,
    w8_m: float = 3.5,
    w6_ops: str = "none",
    fus_gdn_b1: bool = False,
    attn37_qkv_bf16: bool = False,
    w8a8_min_b: int = 64,
    use_m32_rm: bool = True,
    mlp_s3: bool = True,
):
    dst = Path("experiments/.build") / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in BASE.iterdir():
        if f.is_file() and f.suffix in (".py", ".cu"):
            shutil.copy2(f, dst / f.name)
    for cu in ("rerank25_fast.cu", "w5_lm25.cu", "w4_lm25.cu", "w6_b1_lib.cu"):
        shutil.copy2(Path("experiments") / cu, dst / cu)
    (dst / "backbone_kernels.cu").write_text(patch_backbone_cu((BASE / "backbone_kernels.cu").read_text()))
    (dst / "quant_gemm.py").write_text(patch_quant_gemm((BASE / "quant_gemm.py").read_text(), use_m32_rm=use_m32_rm, mlp_s3=mlp_s3))
    (dst / "gdn_fused_epilogue.py").write_text(patch_gdn_fused((BASE / "gdn_fused_epilogue.py").read_text(), enable_b1_t512=fus_gdn_b1))
    (dst / "backbone.py").write_text(patch_backbone_py(
        (BASE / "backbone.py").read_text(), lm_mode, lm_k, w8_m, w6_ops, attn37_qkv_bf16, w8a8_min_b,
    ))
    print(f"Built {dst}", flush=True)


if __name__ == "__main__":
    build("stage26_w5_k512_dn", "w5", 512, w6_ops="dn")
    build("stage26_w5_k1024_dngt", "w5", 1024, w6_ops="dn_gt")
    build("stage26_w4_k2048_dn", "w4", 2048, w6_ops="dn")
    build("stage26_w4_dn_fusgdn", "w4", 2048, w6_ops="dn", fus_gdn_b1=True)
    build("stage26_w4_dngt_attn37", "w4", 2048, w6_ops="dn_gt", fus_gdn_b1=True, attn37_qkv_bf16=True)
    build("stage26_w4_dngtout_attn37", "w4", 2048, w6_ops="dn_gt_out", fus_gdn_b1=True, attn37_qkv_bf16=True)
    build("stage26_w5_k1024_dngtout_a37", "w5", 1024, w6_ops="dn_gt_out", fus_gdn_b1=True, attn37_qkv_bf16=True)
    build("stage26_w4_dn_w8a8b32", "w4", 2048, w6_ops="dn", fus_gdn_b1=True, w8a8_min_b=32)
