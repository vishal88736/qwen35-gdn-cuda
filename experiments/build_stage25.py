"""Build clean, isolated Stage 25 candidate submissions from compact21 and integrate:
- __ldcs streaming hint on w6a16_g128_lm_gemv_kernel (bit-exact +5.5% B1 W6 BW)
- rerank25_fast.cu (fixes 7,760-barrier overflow bug; bit-exact vs orig; w8_margin=3.5 for B>=3)
- gdn_mega_win32_b64 warp-level shfl_xor(16) reduction (~0.5-1% on w>0)
- gemm_tune25 / w4_cap_probe Triton tile upgrades in quant_gemm.py (bit-exact)
- Optional B<=2 LM head: W6g128 (orig) | W5g64+hist_cap(K=512/1024) | W4g64+hist_cap(K=2048)
- Optional B=1 packed W6g64 MLP: none | dn | dn_gt | dn_gt_up
"""
import shutil
import sys
from pathlib import Path

BASE = Path("experiments/.build/compact21")
W5_CU = Path("experiments/w5_lm25.cu").read_text()
W4_CU = Path("experiments/w4_lm25.cu").read_text()
RR_CU = Path("experiments/rerank25_fast.cu").read_text()
W6_CU = Path("experiments/w6_b1_lib.cu").read_text()

# Combine extra kernels cleanly into backbone_kernels_extra.cu (linked alongside backbone_kernels.cu)
def make_extra_cu():
    return f"""// Stage 25 isolated kernels: fast rerank, histogram-capped rerank, W5g64/W4g64 LM head, W6g64 B1 MLP.
{RR_CU}
"""

def patch_backbone_cu(src: str, use_win32_warp: bool = True) -> str:
    # 1) Add __ldcs streaming hint to w6a16_g128_lm_gemv_kernel (lo, hi, sc)
    old_ld = """    const uint4 lo_v = *reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16);
    const uint2 hi_v = *reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8);
    const float sc = __half2float(w_sc[(int64_t)n * 8 + (lane >> 2)]);"""
    new_ld = """    const uint4 lo_v = __ldcs(reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16));
    const uint2 hi_v = __ldcs(reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8));
    const float sc = __half2float(__ldcs(w_sc + (int64_t)n * 8 + (lane >> 2)));"""
    assert src.count(old_ld) == 1
    src = src.replace(old_ld, new_ld, 1)

    # 2) Use __ldg for x_rot in w6a16_g128_lm_gemv_kernel
    old_x = 'const bf16x8 xv = *reinterpret_cast<const bf16x8*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8);'
    new_x = 'const uint4 xu_ = __ldg(reinterpret_cast<const uint4*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8));\n                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu_);'
    assert src.count(old_x) == 2
    src = src.replace(
        'const bf16x8 xv = *reinterpret_cast<const bf16x8*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8);\n                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xv.v);',
        new_x,
    )

    # 3) Warp-level shfl_xor(16) reduction in gdn_mega_win32_b64_kernel
    if use_win32_warp:
        old_d = "__shared__ float s_red_k[8][16][8], s_red_q[8][16][8];"
        new_d = "__shared__ float s_red_k[4][16][8], s_red_q[4][16][8];"
        old_s = """    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_red_k[ky][vx][j] = fmaf(yk[j], e_gcur, vpc[j]);
        s_red_q[ky][vx][j] = fmaf(yq[j], e_gcur, oc[j]);
    }
    __syncthreads();

    if (warp_id == 0) {
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (ky == 0) {
            float vp[8] = {0.f}, oq[8] = {0.f};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { vp[j] += s_red_k[r][vx][j]; oq[j] += s_red_q[r][vx][j]; }
            }"""
        new_s = """    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float tk = fmaf(yk[j], e_gcur, vpc[j]);
        float tq = fmaf(yq[j], e_gcur, oc[j]);
        tk += __shfl_xor_sync(0xffffffffu, tk, 16);
        tq += __shfl_xor_sync(0xffffffffu, tq, 16);
        if ((ky & 1) == 0) {
            s_red_k[warp_id][vx][j] = tk;
            s_red_q[warp_id][vx][j] = tq;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (ky == 0) {
            float vp[8] = {0.f}, oq[8] = {0.f};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { vp[j] += s_red_k[r][vx][j]; oq[j] += s_red_q[r][vx][j]; }
            }"""
        assert src.count(old_d) == 1 and src.count(old_s) == 1
        src = src.replace(old_d, new_d, 1).replace(old_s, new_s, 1)
    return src

def patch_quant_gemm(src: str) -> str:
    old_gemm = """    if N > 65536 and M <= 128:
        BM, BN, nw, ns = 64, 32, 4, 3
    elif M <= 64:
        # High-parallelism tiles for M<=64 decode (prevents SM starvation on 20-SM 4050 and 58-SM L4).
        if N >= 4096 and K == 1024:
            BM, BN, nw, ns = 64, 64, 4, 3
        else:
            BM, BN, nw, ns = 32, 32, 2, 3
    elif N >= 4096 and K == 1024:
        BM, BN, nw, ns = 64, 128, 4, 3
    else:
        BM, BN, nw, ns = (128, 64, 4, 3) if K <= 2048 else (64, 128, 4, 3)"""
    new_gemm = """    gm = 8
    if N > 65536 and M <= 128:
        BM, BN, nw, ns = 64, 128, 8, 3
    elif M <= 64:
        if N >= 8192 and K == 1024:
            BM, BN, nw, ns = 64, 128, 4, 2
        elif N >= 4096 and K == 1024:
            BM, BN, nw, ns = 64, 128, 4, 3
        elif K == 2048:
            BM, BN, nw, ns = 32, 64, 4, 3
        else:
            BM, BN, nw, ns = 32, 32, 2, 3
    elif M <= 8192:
        if N >= 8192 and K == 1024:
            BM, BN, nw, ns = 128, 64, 4, 3
        elif N >= 4096 and K == 1024:
            BM, BN, nw, ns, gm = 64, 128, 4, 3, 4
        else:
            BM, BN, nw, ns = 64, 128, 4, 3
    else:
        BM, BN, nw, ns = 128, 64, 4, 3"""
    assert old_gemm in src
    src = src.replace(old_gemm, new_gemm, 1)
    old_g_call = "BM=BM, BN=BN, BK=128,\n        ADD_RES=add_res,\n        num_warps=nw, num_stages=ns,"
    new_g_call = "BM=BM, BN=BN, BK=128,\n        ADD_RES=add_res, GROUP_M=gm,\n        num_warps=nw, num_stages=ns,"
    assert old_g_call in src
    src = src.replace(old_g_call, new_g_call, 1)

    old_mlp = """    if M <= 64:
        # 56 CTAs (vs 28) at M=64, N=3584 with 0 spills — saturates 58-SM L4 and beats 64x128 on 4050.
        BM, BN, nw, ns = 32, 128, 4, 2
    else:
        BM, BN, nw, ns = 64, 128, 8, 2"""
    new_mlp = """    gm = 8
    if M <= 64:
        BM, BN, nw, ns = 64, 128, 8, 2
    elif M <= 8192:
        BM, BN, nw, ns, gm = 64, 128, 8, 3, 4
    else:
        BM, BN, nw, ns = 64, 128, 8, 2"""
    assert old_mlp in src
    src = src.replace(old_mlp, new_mlp, 1)
    old_m_call = "BM=BM, BN=BN, BK=128,\n        num_warps=nw, num_stages=ns,"
    new_m_call = "BM=BM, BN=BN, BK=128, GROUP_M=gm,\n        num_warps=nw, num_stages=ns,"
    assert old_m_call in src
    src = src.replace(old_m_call, new_m_call, 1)
    return src

def patch_backbone_py(src: str, lm_mode: str, lm_k: int, w8_m: float, w6_mlp: str) -> str:
    # Load extra CUDA libs cleanly right after _bk_lib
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
    assert anchor in src
    src = src.replace(anchor, anchor + extra_load, 1)

    # Add pack helpers for W5g64, W4g64, W6g64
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

    # Replace LM head packing according to lm_mode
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

    # Pack B1 W6g64 MLP weights if requested
    if w6_mlp != "none":
        old_l_dict = '            if t == "linear_attention":'
        add_pack = ""
        if "dn" in w6_mlp:
            add_pack += '            L["dn6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.down_proj.weight"], h128)\n'
        if "gt" in w6_mlp:
            add_pack += '            L["gt6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.gate_proj.weight"], h128)\n'
        if "up" in w6_mlp:
            add_pack += '            L["up6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.up_proj.weight"], h128)\n'
        assert src.count(old_l_dict) == 1
        src = src.replace(old_l_dict, add_pack + old_l_dict, 1)

    # Allocate tiny histogram buffers for hist-capped rerank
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

    # Update LM head launch & rerank in BOTH prefill and decode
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

    # Set w8_margin
    assert src.count("lm_margin = 1.0") == 4
    src = src.replace("lm_margin = 1.0", f"lm_margin = {w8_m}")

    # Patch B=1 decode MLP if w6_mlp != "none"
    if w6_mlp != "none":
        old_m = """                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)
                _check(
                    _bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s),
                    "swiglu_packed_launch",
                )
                self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)"""
        lines = []
        if "gt" in w6_mlp and "up" in w6_mlp:
            lines.append('                if B == 1:')
            lines.append('                    gl, gh, gs = L["gt6"]')
            lines.append('                    ul, uh, us = L["up6"]')
            lines.append('                    _check(_w6b_lib.w6_up_g64_launch(ptr(norm_buf), ptr(gl), ptr(gh), ptr(gs), ptr(self.mlp_gu), s), "w6_gate")')
            lines.append('                    _check(_w6b_lib.w6_up_g64_launch(ptr(norm_buf), ptr(ul), ptr(uh), ptr(us), ctypes.c_void_p(self.mlp_gu.data_ptr() + d.intermediate * 2), s), "w6_up")')
            lines.append('                else:')
            lines.append('                    self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)')
        elif "gt" in w6_mlp:
            lines.append('                if B == 1:')
            lines.append('                    gl, gh, gs = L["gt6"]')
            lines.append('                    _check(_w6b_lib.w6_up_g64_launch(ptr(norm_buf), ptr(gl), ptr(gh), ptr(gs), ptr(self.mlp_gu), s), "w6_gate")')
            lines.append('                    _check(_bk_lib.w8g128_gemm_a16_launch(ptr(norm_buf), ptr(L["wu_q"]), ptr(L["wu_sc"]), ctypes.c_void_p(self.mlp_gu.data_ptr() + d.intermediate * 2), ctypes.c_int(1), ctypes.c_int(d.intermediate), ctypes.c_int(H), s), "w8_up")')
            lines.append('                else:')
            lines.append('                    self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)')
        else:
            lines.append('                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)')
        lines.append('                _check(_bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s), "swiglu_packed_launch")')
        if "dn" in w6_mlp:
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

def build(name: str, lm_mode: str, lm_k: int, w8_m: float, w6_mlp: str):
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
    (dst / "quant_gemm.py").write_text(patch_quant_gemm((BASE / "quant_gemm.py").read_text()))
    (dst / "backbone.py").write_text(patch_backbone_py((BASE / "backbone.py").read_text(), lm_mode, lm_k, w8_m, w6_mlp))
    print(f"Built {dst}", flush=True)

if __name__ == "__main__":
    build("stage25_w6_base", "w6", 0, 3.5, "none")
    build("stage25_w5_k512", "w5", 512, 3.5, "none")
    build("stage25_w5_dngt", "w5", 512, 3.5, "dn_gt")
    build("stage25_w4_k2048", "w4", 2048, 3.5, "none")
    build("stage25_w4_dngt", "w4", 2048, 3.5, "dn_gt")
