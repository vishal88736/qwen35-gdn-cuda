"""Quantized Qwen3.5-0.8B with packed weights and CUDA Graph decode.

Prefill uses W8A8 body projections. B1 decode uses W6 input projections
and W6 down projections in the middle layers. The outer four layers on
each side use W8 down projections to reduce long-decode drift.
The output head uses W5 at B<=2 with capped BF16 rescoring, W8 otherwise.
GDN stores FP16 state below batch 32, FP12 checkpoints plus deferred
updates at batch 32 and above. Incoming weights are never modified.
"""
import ctypes
import os

import torch
import torch.nn.functional as F

from gdnbench.cuda import load_cuda, ptr, stream
from gdn_fused_epilogue import gdn_prefill_fused_gated_q8, make_h64_sign_bf16, should_use_fused_gdn_q8
from gdn_prefill import gdn_prefill_fast
from quant_gemm import (
    quantize_weight_i8_g128, w8a8_g128_gemm, w8a8_g128_mlp_swiglu_h128_q8, w8a16_g128_gemm,
    w8a8_i8_row_gemm, w8a8_i8_row_mlp_swiglu_h128_q8,
)
from sage_attn import sage_attn_prefill_gqa
from batched_lm32 import quantize_eo_i8_g64, w4g64_a8g64_gemm, w6g64_a8g64_gemm

_DIR = os.path.dirname(os.path.abspath(__file__))

_bk_lib = load_cuda([os.path.join(_DIR, "backbone_kernels.cu")], name="backbone_k")
for _fn in (
    "embed_gather_1024_launch",
    "rmsnorm_1024_launch",
    "add_rmsnorm_1024_launch",
    "swiglu_packed_launch",
    "conv1d_prefill_strided_launch",
    "extract_ba_prefill_launch",
    "conv1d_decode_strided_launch",
    "gated_rmsnorm_strided_launch",
    "inc_pos_launch",
    "rmsnorm_1024_q8_g128_launch",
    "add_rmsnorm_1024_q8_g128_launch",
    "gated_rmsnorm_strided_q8_g128_launch",
    "attn_gate_epilogue_q8_g128_launch",
    "gdn_decode_strided_fp16_launch",
    "w8g128_gemm_a16_launch",
    "w8g128_qkvz_ba_a16_launch",
    "lm_rerank_bf16_launch",
    "lm_rerank_bf16_1pass_launch",
    "attn_prep_prefill_sage_launch",
    "attn_prep_prefill_q8_launch",
    "attn_prep_decode_q8_launch",
    "attn_decode_gqa_gated_q8_launch",
    "fwht_1024_copy_launch",
    "w6a16_g128_lm_gemv_launch",
    "w6_qkvz_ba_launch",
    "gdn_mega_win32_b64_launch",
    "gdn_mega_fp16_b1_launch",
    "gdn_win32_flush_all18_launch",
    "inc_pos_win_launch",
):
    getattr(_bk_lib, _fn).restype = ctypes.c_int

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
_sf_lib = load_cuda([os.path.join(_DIR, "s0_fp10_win32.cu")], name="s0_fp10_win32_k")
_i8r_lib = load_cuda([os.path.join(_DIR, "i8_row_s34.cu")], name="i8_row_s34_k")
for _fn in ("rmsnorm_1024_q8_h1024_row_launch", "h128_q8_to_h2048_i8r_launch", "h128_q8_to_row_i8_3584_launch"):
    getattr(_i8r_lib, _fn).restype = ctypes.c_int
for _fn in (
    "pack_s0_fp10_launch", "pack_s0_fp12_launch",
    "gdn_mega_win32_b64_fp10_launch", "gdn_mega_win32_b64_fp12_launch",
    "gdn_win32_flush_all18_fp10_launch", "gdn_win32_flush_all18_fp12_launch",
):
    getattr(_sf_lib, _fn).restype = ctypes.c_int

_NULL = ctypes.c_void_p(0)
_DEFAULT_MAX_LEN = 4352  # 4096 prompt + 256 decode steps
_GDN_QKVZ_STRIDE = 8192  # qkv(6144) + z(2048); b/a kept exact BF16 in [B, 32]
_GDN_Z_OFF = 6144
_ATTN_QKV_STRIDE = 5120  # q_gate(4096) + k(512) + v(512)


def _check(err: int, name: str) -> None:
    if err != 0:
        raise RuntimeError(f"{name} failed with CUDA error {err}")


def _make_hadamard_128(device: torch.device) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard matrix H_128 (fp32, H^T = H, H^2 = I)."""
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h * (128.0 ** -0.5)).contiguous()


def _make_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    k = 1
    while k < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        k *= 2
    return (h * (n ** -0.5)).contiguous()


def _rotate_and_quantize_i8_row(w: torch.Tensor, h_mat: torch.Tensor):
    N, K = w.shape
    bh = h_mat.shape[0]
    assert K % bh == 0
    q = torch.empty((N, K), device=w.device, dtype=torch.int8)
    sc = torch.empty((N,), device=w.device, dtype=torch.float32)
    chunk = 2048
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wr = (w[i:j].float().view(j - i, K // bh, bh) @ h_mat).view(j - i, K)
        s_ = _refine_scale(wr, 127)
        q[i:j] = (wr / s_.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        sc[i:j] = s_
    return q, sc


def _refine_scale(wg, limit):
    peak = wg.abs().amax(-1, keepdim=True).clamp_min_(1e-12)
    best = peak / limit
    err = (wg - (wg / best).round() * best).square().sum(-1, keepdim=True)
    for delta in (-1., -0.5, 0., 0.5, 1., 1.5, 2.):
        q = (wg / (peak / (limit + delta))).round_().clamp_(-limit, limit)
        # Optimal real scale for fixed integer codes.
        fit = (wg * q).sum(-1, keepdim=True) / q.square().sum(-1, keepdim=True).clamp_min_(1.)
        fit.clamp_min_(1e-12)
        candidate = (wg - q * fit).square_().sum(-1, keepdim=True)
        best = torch.where(candidate < err, fit, best)
        err = torch.minimum(err, candidate)
    return best.squeeze(-1)


def _refine_scale(wg, limit):
    peak = wg.abs().amax(-1, keepdim=True).clamp_min_(1e-12)
    best = peak / limit
    err = (wg - (wg / best).round() * best).square().sum(-1, keepdim=True)
    for delta in (-1., -0.5, 0., 0.5, 1., 1.5, 2.):
        q = (wg / (peak / (limit + delta))).round_().clamp_(-limit, limit)
        # Optimal real scale for fixed integer codes.
        fit = (wg * q).sum(-1, keepdim=True) / q.square().sum(-1, keepdim=True).clamp_min_(1.)
        fit.clamp_min_(1e-12)
        candidate = (wg - q * fit).square_().sum(-1, keepdim=True)
        best = torch.where(candidate < err, fit, best)
        err = torch.minimum(err, candidate)
    return best.squeeze(-1)


def _prefill_row(w,h128):
    x = (w.float().view(-1,128) @ h128).view_as(w)
    scale = _refine_scale(x,127)[:,None].contiguous()
    return (x/scale).round_().clamp_(-127,127).to(torch.int8), scale


def _rotate_and_quantize_i8_g128(w: torch.Tensor, h128: torch.Tensor):
    """Blockwise W @ H_128 in fp32 (chunked for low peak VRAM) -> symmetric INT8 g128."""
    N, K = w.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    q = torch.empty((N, K), device=w.device, dtype=torch.int8)
    sc = torch.empty((N, K // 128), device=w.device, dtype=torch.float32)
    chunk = 2048
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wg = w[i:j].float().view(j - i, K // 128, 128) @ h128
        s_ = _refine_scale(wg, 127)
        q[i:j] = (wg / s_.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(j - i, K)
        sc[i:j] = s_
    return q, sc


def _rotate_and_quantize_w6_g128_split(w: torch.Tensor, h128: torch.Tensor):
    """Blockwise W @ H_128 in fp32 -> symmetric W6g128 (4+2 bit split, +31 bias, fp16 scale)."""
    N, K = w.shape
    assert K == 1024, f"Expected K=1024 for lm_head W6 split packing, got {K}"
    lo4 = torch.empty((N, K // 2), device=w.device, dtype=torch.uint8)
    hi2 = torch.empty((N, K // 4), device=w.device, dtype=torch.uint8)
    sc = torch.empty((N, K // 128), device=w.device, dtype=torch.float16)
    chunk = 2048
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wg = w[i:j].float().view(j - i, K // 128, 128) @ h128
        s_h = _refine_scale(wg, 31).unsqueeze(-1).half()
        s_f = s_h.float().clamp(min=1e-30)
        u = ((wg / s_f).round().clamp(-31.0, 32.0).to(torch.int16) + 31).view(j - i, K).to(torch.uint8)
        lo4[i:j] = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
        h = (u >> 4) & 0x03
        hi2[i:j] = h[:, 0::4] | (h[:, 1::4] << 2) | (h[:, 2::4] << 4) | (h[:, 3::4] << 6)
        sc[i:j] = s_h.squeeze(-1)
    return lo4, hi2, sc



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

def _rotate_bf16(w: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    """Blockwise W @ H_128 in fp32 -> bf16 (non-mutating; used for exact BF16 GDN b/a gates)."""
    N, K = w.shape
    return (w.float().view(N, K // 128, 128) @ h128).view(N, K).to(w.dtype).contiguous()


def _choose_num_splits(B: int, num_sms: int) -> int:
    # Target ~24x SM blocks (capped at 32, and at 8 for B>=32 to keep partial_o <= 4 MB).
    kv_blocks = B * 2
    cap = 8 if B >= 32 else 32
    return max(1, min(cap, (num_sms * 24 + kv_blocks - 1) // kv_blocks))


class Backbone:
    def __init__(self, weights: dict, dims):
        self.dims = dims
        embed = weights["embed_tokens.weight"]
        self.device = embed.device
        self.num_sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.dtype = embed.dtype
        assert self.dtype == torch.bfloat16, f"Expected bf16 weights, got {self.dtype}"
        assert dims.hidden == 1024 and dims.intermediate == 3584
        assert dims.n_heads == 8 and dims.n_kv_heads == 2 and dims.head_dim == 256 and dims.rotary_dim == 64
        assert dims.lin_heads == 16 and dims.lin_dk == 128 and dims.lin_dv == 128 and dims.conv_k == 4

        # Direct reference to embed_tokens.weight (509 MB) for gather -- never clone.
        self.embed = embed
        self.lm_q, self.lm_sc = quantize_weight_i8_g128(embed)
        self.final_norm_p1 = (1.0 + weights["norm.weight"].float()).contiguous()
        self.eps = float(dims.eps)

        # Precompute exact bf16 RoPE caches matching gdnbench/model.py.
        self._inv_freq = 1.0 / (
            dims.rope_theta ** (torch.arange(0, dims.rotary_dim, 2, dtype=torch.float32, device=self.device) / dims.rotary_dim)
        )
        self._init_rope(_DEFAULT_MAX_LEN)

        # Pack, apply block-128 Hadamard rotation (H_128), & quantize body weights (non-mutating).
        # lm_head (self.embed) stays unrotated for direct exact BF16 reranking; W5g64 rotated copy serves B<=2.
        h128 = _make_hadamard_128(self.device)
        h1024 = _make_hadamard(1024, self.device)
        h2048 = _make_hadamard(2048, self.device)
        self.h128_sign_bf = (h128 * (128.0 ** 0.5)).to(self.dtype).contiguous()  # exact +-1.0 in bf16 (32 KB)
        self.h64_sign_bf = make_h64_sign_bf16(self.device, self.dtype)  # exact +-1.0 in bf16 (8 KB)
        self.lm_w5_lo4, self.lm_w5_hi1, self.lm_w5_sc = _rotate_and_quantize_w5_g64_split(embed, h128)
        self.lm4, self.sc4 = _rotate_and_quantize_w4_g64(embed, h128)
        self.layers = []
        self._gdn_layer_ids = []
        self._attn_layer_ids = []
        for i, t in enumerate(dims.layer_types):
            p = f"layers.{i}."
            in_norm_p1 = (1.0 + weights[p + "input_layernorm.weight"].float()).contiguous()
            post_norm_p1 = (1.0 + weights[p + "post_attention_layernorm.weight"].float()).contiguous()
            w_gu_bf = torch.cat([weights[p + "mlp.gate_proj.weight"], weights[p + "mlp.up_proj.weight"]], dim=0)
            w_gu_q, w_gu_sc = _rotate_and_quantize_i8_g128(w_gu_bf, h128)
            w_gu_rq, w_gu_rsc = _rotate_and_quantize_i8_row(w_gu_bf, h1024)
            w_dn_q, w_dn_sc = _rotate_and_quantize_i8_g128(weights[p + "mlp.down_proj.weight"], h128)
            w_dn_rq, w_dn_rsc = _rotate_and_quantize_i8_row(weights[p + "mlp.down_proj.weight"], h128)
            del w_gu_bf

            L = {
                "type": t,
                "in_norm_p1": in_norm_p1,
                "post_norm_p1": post_norm_p1,
                "w_gu_q": w_gu_q,
                "w_gu_sc": w_gu_sc,
                "wg_q": w_gu_q[:dims.intermediate],
                "wg_sc": w_gu_sc[:dims.intermediate],
                "wu_q": w_gu_q[dims.intermediate:],
                "wu_sc": w_gu_sc[dims.intermediate:],
                "wg_rq": w_gu_rq[:dims.intermediate],
                "wg_rsc": w_gu_rsc[:dims.intermediate],
                "wu_rq": w_gu_rq[dims.intermediate:],
                "wu_rsc": w_gu_rsc[dims.intermediate:],
                "w_dn_q": w_dn_q,
                "w_dn_sc": w_dn_sc,
                "w_dn_rq": w_dn_rq,
                "w_dn_rsc": w_dn_rsc,
            }
            if 8 <= i < len(dims.layer_types) - 8:
                L["dn6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.down_proj.weight"], h128)
            if t == "linear_attention":
                q = p + "linear_attn."
                w_qkvz_bf = torch.cat(
                    [weights[q + "in_proj_qkv.weight"], weights[q + "in_proj_z.weight"]],
                    dim=0,
                )
                w_qkvz_q, w_qkvz_sc = _rotate_and_quantize_i8_g128(w_qkvz_bf, h128)
                w_qkvz_rq, w_qkvz_rsc = _rotate_and_quantize_i8_row(w_qkvz_bf, h1024)
                if 8 <= i < len(dims.layer_types) - 8:
                    L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkvz_bf, h128)
                del w_qkvz_bf
                w_ba_bf = _rotate_bf16(
                    torch.cat([weights[q + "in_proj_b.weight"], weights[q + "in_proj_a.weight"]], dim=0),
                    h128,
                )
                w_out_q, w_out_sc = _rotate_and_quantize_i8_g128(weights[q + "out_proj.weight"], h128)
                w_out_rq, w_out_rsc = _rotate_and_quantize_i8_row(weights[q + "out_proj.weight"], h2048)
                slot = len(self._gdn_layer_ids)
                self._gdn_layer_ids.append(i)
                L.update(
                    slot=slot,
                    w_qkvz_q=w_qkvz_q,
                    w_qkvz_sc=w_qkvz_sc,
                    w_qkvz_rq=w_qkvz_rq,
                    w_qkvz_rsc=w_qkvz_rsc,
                    w_ba=w_ba_bf,
                    w_ba_t=w_ba_bf.t(),
                    w_out_q=w_out_q,
                    w_out_sc=w_out_sc,
                    w_out_rq=w_out_rq,
                    w_out_rsc=w_out_rsc,
                    conv_w=weights[q + "conv1d.weight"].squeeze(1).contiguous(),
                    A_log=weights[q + "A_log"].float().contiguous(),
                    dt_bias=weights[q + "dt_bias"].float().contiguous(),
                    norm_w=weights[q + "norm.weight"].float().contiguous(),
                )
            else:
                q = p + "self_attn."
                w_qkv_bf = torch.cat(
                    [weights[q + "q_proj.weight"], weights[q + "k_proj.weight"], weights[q + "v_proj.weight"]],
                    dim=0,
                )
                w_qkv_q, w_qkv_sc = _rotate_and_quantize_i8_g128(w_qkv_bf, h128)
                w_qkv_rq, w_qkv_rsc = _rotate_and_quantize_i8_row(w_qkv_bf, h1024)
                if 8 <= i < len(dims.layer_types) - 8:
                    L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkv_bf, h128)
                del w_qkv_bf
                w_o_q, w_o_sc = _rotate_and_quantize_i8_g128(weights[q + "o_proj.weight"], h128)
                w_o_rq, w_o_rsc = _rotate_and_quantize_i8_row(weights[q + "o_proj.weight"], h2048)
                slot = len(self._attn_layer_ids)
                self._attn_layer_ids.append(i)
                L.update(
                    slot=slot,
                    w_qkv_q=w_qkv_q,
                    w_qkv_sc=w_qkv_sc,
                    w_qkv_rq=w_qkv_rq,
                    w_qkv_rsc=w_qkv_rsc,
                    w_o_q=w_o_q,
                    w_o_sc=w_o_sc,
                    w_o_rq=w_o_rq,
                    w_o_rsc=w_o_rsc,
                    q_norm_p1=(1.0 + weights[q + "q_norm.weight"].float()).contiguous(),
                    k_norm_p1=(1.0 + weights[q + "k_norm.weight"].float()).contiguous(),
                )
            # Prefill walks a fixed K group across many output channels.
            # Keep the original contiguous scales for the decode GEMV kernels.
            for key in ("wg_sc", "wu_sc", "w_dn_sc", "w_out_sc", "w_o_sc"):
                if key in L:
                    L[key + "_prefill"] = L[key].t().contiguous().t()
            self.layers.append(L)
        del h128, h1024, h2048

        # Single active static workspace keyed by (B, max_len).
        self._ws_key = None
        self._graph = None
        self._decode_warm = False
        self._num_splits = 1
        self.cache_k = None
        self.cache_v = None
        self.cache_k_sc = None
        self.cache_v_sc = None
        self.conv_states = None
        self.ssm_states = None
        self._win_s0_all = None
        self._s0_hi_all = None
        self._s0_lo_all = None
        self._s0_eb_all = None
        self._win_k_all = None
        self._win_u_all = None
        self._win_g_all = None
        self.win_k = None
        self.win_u = None
        self.win_g = None
        self.win_pos = None
        self.pos_buf = None
        self.decode_ids_buf = None
        self.decode_logits_buf = None
        self.lm_chunk_max = None
        self.lm_hist = None
        self.lm_gcnt = None
        self.lm_qe = None
        self.lm_qo = None
        self.lm_a_sc = None
        self.lm_a_sx = None
        self.lm_chunk_cnt = None
        self.lm_cands = None
        self.lm_x_rot = None
        self.lm_act_q = None
        self.lm_act_sc = None
        self.d_act_q_flat = None
        self.d_act_sc_flat = None
        self.h_buf = None
        self.norm_buf = None
        self.res_buf = None
        self.gdn_packed = None
        self.ba_buf = None
        self.q1_buf = None
        self.gdn_o = None
        self.gdn_y = None
        self.attn_packed = None
        self.attn_q = None
        self.attn_out = None
        self.attn_partial_o = None
        self.attn_partial_lse = None
        self.mlp_gu = None
        self.mlp_act = None

    def _init_rope(self, max_len: int) -> None:
        pos = torch.arange(0, max_len, device=self.device, dtype=torch.float32)
        freqs = pos[:, None] * self._inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cache = emb.cos().to(self.dtype).contiguous()
        self.sin_cache = emb.sin().to(self.dtype).contiguous()
        self._rope_len = max_len

    def _release_workspace(self) -> None:
        self._graph = None
        self._decode_warm = False
        self._ws_key = None
        self.cache_k = None
        self.cache_v = None
        self.cache_k_sc = None
        self.cache_v_sc = None
        self.conv_states = None
        self.ssm_states = None
        self._win_s0_all = None
        self._s0_hi_all = None
        self._s0_lo_all = None
        self._s0_eb_all = None
        self._win_k_all = None
        self._win_u_all = None
        self._win_g_all = None
        self.win_k = None
        self.win_u = None
        self.win_g = None
        self.win_pos = None
        self.pos_buf = None
        self.decode_ids_buf = None
        self.decode_logits_buf = None
        self.lm_chunk_max = None
        self.lm_hist = None
        self.lm_gcnt = None
        self.lm_qe = None
        self.lm_qo = None
        self.lm_a_sc = None
        self.lm_a_sx = None
        self.lm_chunk_cnt = None
        self.lm_cands = None
        self.lm_x_rot = None
        self.lm_act_q = None
        self.lm_act_sc = None
        self.d_act_q_flat = None
        self.d_act_sc_flat = None
        self.h_buf = None
        self.norm_buf = None
        self.res_buf = None
        self.gdn_packed = None
        self.ba_buf = None
        self.q1_buf = None
        self.gdn_o = None
        self.gdn_y = None
        self.attn_packed = None
        self.attn_q = None
        self.attn_out = None
        self.attn_partial_o = None
        self.attn_partial_lse = None
        self.mlp_gu = None
        self.mlp_act = None

    def _ensure_workspace(self, B: int, max_len: int) -> None:
        if max_len > self._rope_len:
            self._init_rope(max_len)
        key = (B, max_len)
        if key == self._ws_key:
            return
        self._release_workspace()
        dev = self.device
        dt = self.dtype
        d = self.dims
        n_attn = len(self._attn_layer_ids)
        n_gdn = len(self._gdn_layer_ids)
        ns = _choose_num_splits(B, self.num_sms)

        self.cache_k = [torch.empty((B, d.n_kv_heads, max_len, d.head_dim), device=dev, dtype=torch.int8) for _ in range(n_attn)]
        self.cache_v = [torch.empty((B, d.n_kv_heads, max_len, d.head_dim), device=dev, dtype=torch.int8) for _ in range(n_attn)]
        self.cache_k_sc = [torch.empty((B, d.n_kv_heads, max_len, d.head_dim // 64), device=dev, dtype=dt) for _ in range(n_attn)]
        self.cache_v_sc = [torch.empty((B, d.n_kv_heads, max_len, d.head_dim // 64), device=dev, dtype=dt) for _ in range(n_attn)]
        self.conv_states = [torch.empty((B, d.conv_dim, d.conv_k), device=dev, dtype=dt) for _ in range(n_gdn)]
        # Defer state writes for 32 steps at B>=32. Keep BF16 activations below B=64.
        # keep contiguous [n_gdn, ...] allocations so one batched launch flushes all 18 layers.
        if B >= 32:
            self._win_s0_all = None
            self._s0_hi_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.uint8)
            self._s0_lo_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, 64), device=dev, dtype=torch.uint8)
            self._s0_eb_all = torch.empty((n_gdn, B, d.lin_heads), device=dev, dtype=torch.uint8)
            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dk), device=dev, dtype=torch.float16)
            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dv), device=dev, dtype=torch.float16)
            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 32), device=dev, dtype=torch.float32)
            self.ssm_states = None
            self.win_k = [self._win_k_all[g] for g in range(n_gdn)]
            self.win_u = [self._win_u_all[g] for g in range(n_gdn)]
            self.win_g = [self._win_g_all[g] for g in range(n_gdn)]
            self.win_pos = torch.empty((1,), device=dev, dtype=torch.int32)
        else:
            self._win_s0_all = None
            self._s0_hi_all = None
            self._s0_lo_all = None
            self._s0_eb_all = None
            self._win_k_all = None
            self._win_u_all = None
            self._win_g_all = None
            self.ssm_states = [torch.empty((B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.float16) for _ in range(n_gdn)]
            self.win_k = None
            self.win_u = None
            self.win_g = None
            self.win_pos = None

        self.pos_buf = torch.empty((1,), device=dev, dtype=torch.int32)
        self.decode_ids_buf = torch.empty((B,), device=dev, dtype=torch.int64)
        self.decode_logits_buf = torch.empty((B, d.vocab), device=dev, dtype=dt)
        self.lm_chunk_max = torch.empty((B, 32), device=dev, dtype=torch.float32)
        use_cap = (B <= 2) or (B >= 32)
        self.lm_hist = torch.empty((B, 256), device=dev, dtype=torch.int32) if use_cap else None
        self.lm_gcnt = torch.empty((B,), device=dev, dtype=torch.int32) if use_cap else None
        self.lm_qe = torch.empty((B, d.hidden // 2), device=dev, dtype=torch.int8) if B >= 32 else None
        self.lm_qo = torch.empty((B, d.hidden // 2), device=dev, dtype=torch.int8) if B >= 32 else None
        self.lm_a_sc = torch.empty((B, d.hidden // 64), device=dev, dtype=torch.float32) if B >= 32 else None
        self.lm_a_sx = torch.empty((B, d.hidden // 64), device=dev, dtype=torch.int32) if B >= 32 else None
        self.lm_chunk_cnt = torch.empty((B, 32), device=dev, dtype=torch.int32) if B >= 8 else None
        self.lm_cands = torch.empty((B, 32 * 32), device=dev, dtype=torch.int64) if B >= 8 else None
        self.lm_x_rot = torch.empty((B, d.hidden), device=dev, dtype=dt)
        self.lm_act_q = torch.empty((B, d.hidden), device=dev, dtype=torch.int8) if B >= 64 else None
        self.lm_act_sc = torch.empty((B, d.hidden // 128), device=dev, dtype=torch.float32) if B >= 64 else None
        self.d_act_q_flat = torch.empty((B * d.intermediate,), device=dev, dtype=torch.int8) if B >= 64 else None
        self.d_act_sc_flat = torch.empty((B * (d.intermediate // 128),), device=dev, dtype=torch.float32) if B >= 64 else None

        self.h_buf = torch.empty((B, d.hidden), device=dev, dtype=dt)
        self.norm_buf = torch.empty((B, d.hidden), device=dev, dtype=dt)
        self.res_buf = torch.empty((B, d.hidden), device=dev, dtype=dt)

        self.gdn_packed = torch.empty((B, _GDN_QKVZ_STRIDE), device=dev, dtype=dt)
        self.ba_buf = torch.empty((B, 2 * d.lin_heads), device=dev, dtype=dt)
        self.q1_buf = torch.empty((B, d.conv_dim), device=dev, dtype=dt)
        self.gdn_o = torch.empty((B, d.lin_heads, d.lin_dv), device=dev, dtype=dt)
        self.gdn_y = torch.empty((B, d.lin_heads * d.lin_dv), device=dev, dtype=dt)

        self.attn_packed = torch.empty((B, _ATTN_QKV_STRIDE), device=dev, dtype=dt)
        self.attn_q = torch.empty((B, d.n_heads, d.head_dim), device=dev, dtype=dt)
        self.attn_out = torch.empty((B, d.n_heads * d.head_dim), device=dev, dtype=dt)
        self.attn_partial_o = torch.empty((B, d.n_heads, ns, d.head_dim), device=dev, dtype=torch.float32)
        self.attn_partial_lse = torch.empty((B, d.n_heads, ns), device=dev, dtype=torch.float32)

        self.mlp_gu = torch.empty((B, 2 * d.intermediate), device=dev, dtype=dt)
        self.mlp_act = torch.empty((B, d.intermediate), device=dev, dtype=dt)

        self._num_splits = ns
        self._ws_key = key

    def _prefill_chunk(self, ids_sub: torch.Tensor, max_len: int, b0: int, norm_last_out: torch.Tensor) -> None:
        B, T = ids_sub.shape
        b1 = b0 + B
        s = stream()
        eps = self.eps
        d = self.dims
        N = B * T
        C = d.conv_dim
        dev = self.device
        dt = self.dtype

        h = F.embedding(ids_sub, self.embed).view(N, d.hidden)
        use_i8r = (N >= 1024)
        norm_bf = torch.empty_like(h)
        norm_q = torch.empty((N, d.hidden), device=dev, dtype=torch.int8)
        norm_sc = torch.empty((N,) if use_i8r else (N, d.hidden // 128), device=dev, dtype=torch.float32)
        act_rq_flat = torch.empty((N * d.intermediate,), device=dev, dtype=torch.int8) if use_i8r else None
        act_rsc = torch.empty((N,), device=dev, dtype=torch.float32) if use_i8r else None
        y_gdn_rq = act_rq_flat[:N * (d.lin_heads * d.lin_dv)].view(N, d.lin_heads * d.lin_dv) if use_i8r else None
        out_attn_rq = act_rq_flat[:N * (d.n_heads * d.head_dim)].view(N, d.n_heads * d.head_dim) if use_i8r else None
        mlp_act_rq = act_rq_flat.view(N, d.intermediate) if use_i8r else None

        # Alias mutually exclusive prefill buffers to cut peak VRAM (~1.1 GB saved at N=32768).
        packed_flat = torch.empty((N * _GDN_QKVZ_STRIDE,), device=dev, dtype=dt)
        gdn_packed = packed_flat.view(N, _GDN_QKVZ_STRIDE)
        attn_packed = packed_flat[:N * _ATTN_QKV_STRIDE].view(N, _ATTN_QKV_STRIDE)

        act_q_flat = torch.empty((N * d.intermediate,), device=dev, dtype=torch.int8)
        act_sc_flat = torch.empty((N * (d.intermediate // 128),), device=dev, dtype=torch.float32)
        y_gdn_q = act_q_flat[:N * (d.lin_heads * d.lin_dv)].view(N, d.lin_heads * d.lin_dv)
        y_gdn_sc = act_sc_flat[:N * d.lin_heads].view(N, d.lin_heads)
        out_attn_q = act_q_flat[:N * (d.n_heads * d.head_dim)].view(N, d.n_heads * d.head_dim)
        out_attn_sc = act_sc_flat[:N * ((d.n_heads * d.head_dim) // 128)].view(N, (d.n_heads * d.head_dim) // 128)
        mlp_act_q = act_q_flat.view(N, d.intermediate)
        mlp_act_sc = act_sc_flat.view(N, d.intermediate // 128)

        qkv_c = torch.empty((B, T, C), device=dev, dtype=dt)
        s0_tmp = torch.empty((B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.float16) if self._s0_hi_all is not None else None
        ba_buf = torch.empty((N, 2 * d.lin_heads), device=dev, dtype=dt)
        b_buf = torch.empty((B, T, d.lin_heads), device=dev, dtype=dt)
        a_buf = torch.empty((B, T, d.lin_heads), device=dev, dtype=dt)
        q_attn = torch.empty((B, d.n_heads, T, d.head_dim), device=dev, dtype=dt)
        k_tmp = torch.empty((B, d.n_kv_heads, T, d.head_dim), device=dev, dtype=dt)
        v_tmp = torch.empty((B, d.n_kv_heads, T, d.head_dim), device=dev, dtype=dt)
        use_sage = T > 512
        if use_sage:
            sage_q_i8 = torch.empty((B, d.n_heads, T, d.head_dim), device=dev, dtype=torch.int8)
            sage_q_sc = torch.empty((B, d.n_heads, T), device=dev, dtype=torch.float32)
            sage_k_i8 = torch.empty((B, d.n_kv_heads, T, d.head_dim), device=dev, dtype=torch.int8)
            sage_k_sc = torch.empty((B, d.n_kv_heads, T), device=dev, dtype=torch.float32)
            sage_v_fp8_t = torch.empty((B, d.n_kv_heads, d.head_dim, T), device=dev, dtype=torch.float8_e4m3fn)
            sage_k_mean = torch.empty((B, d.n_kv_heads, d.head_dim), device=dev, dtype=torch.float32)
            sage_v_amax = torch.empty((B, d.n_kv_heads, d.head_dim), device=dev, dtype=torch.float32)
            n_sage_blk = (T + 15) // 16
            sage_k_part = torch.empty((B, d.n_kv_heads, n_sage_blk, d.head_dim), device=dev, dtype=torch.float32)
            sage_v_part = torch.empty((B, d.n_kv_heads, n_sage_blk, d.head_dim), device=dev, dtype=torch.float32)

        # Layer 0 is GDN, so emit both Q8 and BF16 (both H_128-rotated; w_ba is rotated too).
        l0_is_gdn = self.layers[0]["type"] == "linear_attention"
        if use_i8r:
            _check(
                _i8r_lib.rmsnorm_1024_q8_h1024_row_launch(
                    ptr(h), ptr(self.layers[0]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),
                    ptr(norm_bf) if l0_is_gdn else _NULL,
                    ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,
                ),
                "rmsnorm_1024_q8_h1024_row_launch",
            )
        else:
            _check(
                _bk_lib.rmsnorm_1024_q8_g128_launch(
                    ptr(h), ptr(self.layers[0]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),
                    ptr(norm_bf) if l0_is_gdn else _NULL,
                    ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,
                ),
                "rmsnorm_1024_q8_g128_launch",
            )

        n_layers = len(self.layers)
        for i, L in enumerate(self.layers):
            if L["type"] == "linear_attention":
                slot = L["slot"]
                cs_sub = self.conv_states[slot][b0:b1]
                if use_i8r:
                    w8a8_i8_row_gemm(norm_q, norm_sc, L["w_qkvz_rq"], L["w_qkvz_rsc"], gdn_packed)
                else:
                    w8a8_g128_gemm(norm_q, norm_sc, L["w_qkvz_q"], L["w_qkvz_sc"], gdn_packed)
                torch.mm(norm_bf, L["w_ba_t"], out=ba_buf)
                _check(
                    _bk_lib.conv1d_prefill_strided_launch(
                        ptr(gdn_packed), ptr(L["conv_w"]), ptr(qkv_c), ptr(cs_sub),
                        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(C), ctypes.c_int(_GDN_QKVZ_STRIDE), s,
                    ),
                    "conv1d_prefill_strided_launch",
                )
                _check(
                    _bk_lib.extract_ba_prefill_launch(
                        ptr(ba_buf), ptr(b_buf), ptr(a_buf),
                        ctypes.c_int64(N), ctypes.c_int(32), ctypes.c_int(0), ctypes.c_int(16), s,
                    ),
                    "extract_ba_prefill_launch",
                )
                s_dst = s0_tmp if s0_tmp is not None else self.ssm_states[slot][b0:b1]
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
                        _sf_lib.pack_s0_fp12_launch(
                            ptr(s0_tmp), ptr(self._s0_hi_all[slot][b0:b1]),
                            ptr(self._s0_lo_all[slot][b0:b1]), ptr(self._s0_eb_all[slot][b0:b1]),
                            ctypes.c_int(B * d.lin_heads), s,
                        ),
                        "pack_s0_fp12_launch",
                    )
                if use_i8r:
                    _check(_i8r_lib.h128_q8_to_h2048_i8r_launch(ptr(y_gdn_q), ptr(y_gdn_sc), ptr(y_gdn_rq), ptr(act_rsc), ctypes.c_int64(N), s), "h128_q8_to_h2048_i8r_launch")
                    w8a8_i8_row_gemm(y_gdn_rq, act_rsc, L["w_out_rq"], L["w_out_rsc"], h, add_res=True)
                else:
                    w8a8_g128_gemm(y_gdn_q, y_gdn_sc, L["w_out_q"], L["w_out_sc_prefill"], h, add_res=True)
            else:
                slot = L["slot"]
                ck_sub = self.cache_k[slot][b0:b1]
                cv_sub = self.cache_v[slot][b0:b1]
                cks_sub = self.cache_k_sc[slot][b0:b1]
                cvs_sub = self.cache_v_sc[slot][b0:b1]
                if use_i8r:
                    w8a8_i8_row_gemm(norm_q, norm_sc, L["w_qkv_rq"], L["w_qkv_rsc"], attn_packed)
                else:
                    w8a8_g128_gemm(norm_q, norm_sc, L["w_qkv_q"], L["w_qkv_sc"], attn_packed)
                if use_sage:
                    _check(
                        _bk_lib.attn_prep_prefill_sage_launch(
                            ptr(attn_packed), ptr(L["q_norm_p1"]), ptr(L["k_norm_p1"]),
                            ptr(self.cos_cache), ptr(self.sin_cache),
                            ptr(sage_q_i8), ptr(sage_q_sc), ptr(k_tmp), ptr(v_tmp),
                            ptr(ck_sub), ptr(cks_sub), ptr(cv_sub), ptr(cvs_sub),
                            ptr(sage_k_part), ptr(sage_v_part), ptr(sage_k_mean), ptr(sage_v_amax),
                            ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(max_len), ctypes.c_float(eps), s,
                        ),
                        "attn_prep_prefill_sage_launch",
                    )
                    sdpa_out = sage_attn_prefill_gqa(
                        None, k_tmp, v_tmp, sage_q_i8, sage_q_sc, sage_k_i8, sage_k_sc, sage_v_fp8_t, q_attn,
                        q_i8_ready=True, k_mean=sage_k_mean, v_amax=sage_v_amax,
                    )
                else:
                    _check(
                        _bk_lib.attn_prep_prefill_q8_launch(
                            ptr(attn_packed), ptr(L["q_norm_p1"]), ptr(L["k_norm_p1"]),
                            ptr(self.cos_cache), ptr(self.sin_cache),
                            ptr(q_attn), ptr(k_tmp), ptr(v_tmp),
                            ptr(ck_sub), ptr(cks_sub), ptr(cv_sub), ptr(cvs_sub),
                            ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(max_len), ctypes.c_float(eps), s,
                        ),
                        "attn_prep_prefill_q8_launch",
                    )
                    sdpa_out = F.scaled_dot_product_attention(
                        q_attn, k_tmp, v_tmp, is_causal=True, enable_gqa=True, scale=0.0625
                    )
                _check(
                    _bk_lib.attn_gate_epilogue_q8_g128_launch(
                        ptr(sdpa_out), ptr(attn_packed), ptr(out_attn_q), ptr(out_attn_sc),
                        ctypes.c_int(B), ctypes.c_int(T), s,
                    ),
                    "attn_gate_epilogue_q8_g128_launch",
                )
                if use_i8r:
                    _check(_i8r_lib.h128_q8_to_h2048_i8r_launch(ptr(out_attn_q), ptr(out_attn_sc), ptr(out_attn_rq), ptr(act_rsc), ctypes.c_int64(N), s), "h128_q8_to_h2048_i8r_launch")
                    w8a8_i8_row_gemm(out_attn_rq, act_rsc, L["w_o_rq"], L["w_o_rsc"], h, add_res=True)
                else:
                    w8a8_g128_gemm(out_attn_q, out_attn_sc, L["w_o_q"], L["w_o_sc_prefill"], h, add_res=True)

            # post_attention_layernorm -> Q8 g128 (H_128-rotated; residual already added in GEMM epilogue)
            if use_i8r:
                _check(
                    _i8r_lib.rmsnorm_1024_q8_h1024_row_launch(
                        ptr(h), ptr(L["post_norm_p1"]), ptr(norm_q), ptr(norm_sc), _NULL,
                        ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,
                    ),
                    "rmsnorm_1024_q8_h1024_row_launch",
                )
            else:
                _check(
                    _bk_lib.rmsnorm_1024_q8_g128_launch(
                        ptr(h), ptr(L["post_norm_p1"]), ptr(norm_q), ptr(norm_sc), _NULL,
                        ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,
                    ),
                    "rmsnorm_1024_q8_g128_launch",
                )

            # MLP (fused W8A8 gate+up + SwiGLU + H_128 + INT8 g128 quant; zero [N, 7168] HBM write)
            if use_i8r:
                w8a8_i8_row_mlp_swiglu_h128_q8(
                    norm_q, norm_sc, L["wg_rq"], L["wg_rsc"], L["wu_rq"], L["wu_rsc"],
                    self.h128_sign_bf, mlp_act_q, mlp_act_sc,
                )
                _check(_i8r_lib.h128_q8_to_row_i8_3584_launch(ptr(mlp_act_q), ptr(mlp_act_sc), ptr(mlp_act_rq), ptr(act_rsc), ctypes.c_int64(N), s), "h128_q8_to_row_i8_3584_launch")
                w8a8_i8_row_gemm(mlp_act_rq, act_rsc, L["w_dn_rq"], L["w_dn_rsc"], h, add_res=True)
            else:
                w8a8_g128_mlp_swiglu_h128_q8(
                    norm_q, norm_sc, L["wg_q"], L["wg_sc_prefill"], L["wu_q"], L["wu_sc_prefill"],
                    self.h128_sign_bf, mlp_act_q, mlp_act_sc,
                )
                w8a8_g128_gemm(mlp_act_q, mlp_act_sc, L["w_dn_q"], L["w_dn_sc_prefill"], h, add_res=True)

            # Next layer input_layernorm (or final norm UNROTATED on last token only; residual already in h)
            if i + 1 < n_layers:
                next_is_gdn = self.layers[i + 1]["type"] == "linear_attention"
                if use_i8r:
                    _check(
                        _i8r_lib.rmsnorm_1024_q8_h1024_row_launch(
                            ptr(h), ptr(self.layers[i + 1]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),
                            ptr(norm_bf) if next_is_gdn else _NULL,
                            ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,
                        ),
                        "rmsnorm_1024_q8_h1024_row_launch",
                    )
                else:
                    _check(
                        _bk_lib.rmsnorm_1024_q8_g128_launch(
                            ptr(h), ptr(self.layers[i + 1]["in_norm_p1"]), ptr(norm_q), ptr(norm_sc),
                            ptr(norm_bf) if next_is_gdn else _NULL,
                            ctypes.c_int64(N), ctypes.c_float(eps), ctypes.c_int(1), s,
                        ),
                        "rmsnorm_1024_q8_g128_launch",
                    )
            else:
                h_last = h.view(B, T, d.hidden)[:, -1, :].contiguous()
                if self.lm_act_q is not None:
                    _check(
                        _bk_lib.rmsnorm_1024_q8_g128_launch(
                            ptr(h_last), ptr(self.final_norm_p1),
                            ptr(self.lm_act_q[b0:b1]), ptr(self.lm_act_sc[b0:b1]), ptr(norm_last_out),
                            ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(0), s,
                        ),
                        "rmsnorm_1024_q8_g128_launch",
                    )
                else:
                    _check(
                        _bk_lib.rmsnorm_1024_launch(
                            ptr(h_last), ptr(self.final_norm_p1), ptr(norm_last_out),
                            ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(0), s,
                        ),
                        "rmsnorm_1024_launch",
                    )

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
        B, T = input_ids.shape
        assert T <= max_len
        self._ensure_workspace(B, max_len)
        s = stream()
        d = self.dims
        dev = self.device
        dt = self.dtype

        norm_last = torch.empty((B, d.hidden), device=dev, dtype=dt)
        if B * T > 32768 and B > 1:
            b_chunk = max(1, 32768 // T)
            for b0 in range(0, B, b_chunk):
                b1 = min(b0 + b_chunk, B)
                self._prefill_chunk(input_ids[b0:b1], max_len, b0, norm_last[b0:b1])
        else:
            self._prefill_chunk(input_ids, max_len, 0, norm_last)

        self.pos_buf.fill_(T)
        if self.win_pos is not None:
            self.win_pos.zero_()
        logits = torch.empty((B, d.vocab), device=dev, dtype=dt)
        if B >= 32:
            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_last), ptr(self.lm_x_rot), ctypes.c_int(B), s), "fwht_1024_copy_launch")
            quantize_eo_i8_g64(self.lm_x_rot, self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, True)
            bm, bn, nw, ns = (64, 128, 4, 2) if B >= 64 else (32, 128, 8, 3)
            w4g64_a8g64_gemm(self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, self.lm4, self.sc4, logits, bm, bn, nw, ns, True)
            lm_margin = 16.0
        elif B <= 2:
            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_last), ptr(self.lm_x_rot), ctypes.c_int(B), s), "fwht_1024_copy_launch")
            _check(
                _w5_lib.w5g64_lm_gemv_launch(
                    ptr(self.lm_x_rot), ptr(self.lm_w5_lo4), ptr(self.lm_w5_hi1), ptr(self.lm_w5_sc),
                    ptr(logits), ctypes.c_int(B), ctypes.c_int(d.vocab), s,
                ),
                "w5g64_lm_gemv_launch",
            )
            lm_margin = 12.0
        else:
            self._decode_lin(norm_last, self.lm_q, self.lm_sc, logits, B, d.vocab, d.hidden, s)
            lm_margin = 3.5
        if (B <= 2 or B >= 32) and (d.vocab & 7) == 0:
            _cap = 512 if B <= 2 else 512
            _check(
                _w5_lib.rerank_hist_cap_launch(
                    ptr(norm_last), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),
                    ptr(self.lm_gcnt), ptr(logits), ctypes.c_int(B), ctypes.c_int(d.vocab),
                    ctypes.c_float(lm_margin), ctypes.c_int(_cap), s,
                ),
                "rerank_hist_cap_launch",
            )
        elif (d.vocab & 7) == 0:
            _check(
                _rr_lib.rerank_fast_launch(
                    ptr(norm_last), ptr(self.embed), ptr(self.lm_chunk_max), ptr(logits),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "rerank_fast_launch",
            )
        else:
            _check(
                _bk_lib.lm_rerank_bf16_launch(
                    ptr(norm_last), ptr(self.embed), ptr(self.lm_chunk_max), ptr(logits),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_launch",
            )
        return logits

    def _decode_lin(self, x: torch.Tensor, w_q: torch.Tensor, w_sc: torch.Tensor, out: torch.Tensor, B: int, N: int, K: int, s) -> None:
        if B <= 4:
            _check(
                _bk_lib.w8g128_gemm_a16_launch(
                    ptr(x), ptr(w_q), ptr(w_sc), ptr(out),
                    ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(K), s,
                ),
                "w8g128_gemm_a16_launch",
            )
        else:
            w8a16_g128_gemm(x, w_q, w_sc, out)

    def _decode_step_body(self) -> None:
        s = stream()
        B, max_len = self._ws_key
        eps = self.eps
        d = self.dims
        C = d.conv_dim
        H = d.hidden
        ns = self._num_splits

        h = self.h_buf
        norm_buf = self.norm_buf
        res_buf = self.res_buf
        use_w8a8 = B >= 64
        if use_w8a8:
            nq = self.lm_act_q
            nsc = self.lm_act_sc
            aq = self.d_act_q_flat.view(B, d.intermediate)
            asc = self.d_act_sc_flat.view(B, d.intermediate // 128)
            yq = self.d_act_q_flat[: B * (d.lin_heads * d.lin_dv)].view(B, d.lin_heads * d.lin_dv)
            ysc = self.d_act_sc_flat[: B * d.lin_heads].view(B, d.lin_heads)

        _check(
            _bk_lib.embed_gather_1024_launch(ptr(self.decode_ids_buf), ptr(self.embed), ptr(h), ctypes.c_int(B), s),
            "embed_gather_1024_launch",
        )
        if use_w8a8:
            l0_gdn = self.layers[0]["type"] == "linear_attention"
            _check(
                _bk_lib.rmsnorm_1024_q8_g128_launch(
                    ptr(h), ptr(self.layers[0]["in_norm_p1"]), ptr(nq), ptr(nsc),
                    ptr(norm_buf) if l0_gdn else _NULL,
                    ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(1), s,
                ),
                "rmsnorm_1024_q8_g128_launch",
            )
        else:
            _check(
                _bk_lib.rmsnorm_1024_launch(
                    ptr(h), ptr(self.layers[0]["in_norm_p1"]), ptr(norm_buf),
                    ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(1), s,
                ),
                "rmsnorm_1024_launch",
            )

        n_layers = len(self.layers)
        for i, L in enumerate(self.layers):
            if L["type"] == "linear_attention":
                slot = L["slot"]
                if use_w8a8:
                    w8a8_g128_gemm(nq, nsc, L["w_qkvz_q"], L["w_qkvz_sc"], self.gdn_packed)
                    torch.mm(norm_buf, L["w_ba_t"], out=self.ba_buf)
                elif B == 1 and "proj6" in L:
                    lo, hi, sc = L["proj6"]
                    _check(
                        _bk_lib.w6_qkvz_ba_launch(
                            ptr(norm_buf), ptr(lo), ptr(hi), ptr(sc), ptr(L["w_ba"]),
                            ptr(self.gdn_packed), ptr(self.ba_buf), s,
                        ),
                        "w6_qkvz_ba_launch",
                    )
                elif B <= 4:
                    _check(
                        _bk_lib.w8g128_qkvz_ba_a16_launch(
                            ptr(norm_buf), ptr(L["w_qkvz_q"]), ptr(L["w_qkvz_sc"]), ptr(L["w_ba"]),
                            ptr(self.gdn_packed), ptr(self.ba_buf), ctypes.c_int(B), s,
                        ),
                        "w8g128_qkvz_ba_a16_launch",
                    )
                else:
                    self._decode_lin(norm_buf, L["w_qkvz_q"], L["w_qkvz_sc"], self.gdn_packed, B, _GDN_QKVZ_STRIDE, H, s)
                    torch.mm(norm_buf, L["w_ba_t"], out=self.ba_buf)
                if self.win_k is not None:
                    _check(
                        _sf_lib.gdn_mega_win32_b64_fp12_launch(
                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L["conv_w"]),
                            ptr(self.ba_buf), ptr(L["A_log"]), ptr(L["dt_bias"]), ptr(L["norm_w"]),
                            ptr(self._s0_hi_all[slot]), ptr(self._s0_lo_all[slot]), ptr(self._s0_eb_all[slot]),
                            ptr(self.win_k[slot]), ptr(self.win_u[slot]),
                            ptr(self.win_g[slot]), ptr(self.win_pos),
                            ptr(yq) if use_w8a8 else ptr(self.gdn_y), ptr(ysc) if use_w8a8 else _NULL,
                            ctypes.c_int(B), ctypes.c_int(_GDN_QKVZ_STRIDE),
                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                        ),
                        "gdn_mega_win32_b64_fp12_launch",
                    )
                    if use_w8a8:
                        w8a8_g128_gemm(yq, ysc, L["w_out_q"], L["w_out_sc"], res_buf)
                    else:
                        self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)
                elif B <= 4:
                    _check(
                        _bk_lib.gdn_mega_fp16_b1_launch(
                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L["conv_w"]),
                            ptr(self.ba_buf), ptr(L["A_log"]), ptr(L["dt_bias"]), ptr(L["norm_w"]),
                            ptr(self.ssm_states[slot]), ptr(self.gdn_y),
                            ctypes.c_int(B), ctypes.c_int(_GDN_QKVZ_STRIDE), ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                        ),
                        "gdn_mega_fp16_b1_launch",
                    )
                    self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)
                else:
                    _check(
                        _bk_lib.conv1d_decode_strided_launch(
                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L["conv_w"]), ptr(self.q1_buf),
                            ctypes.c_int(B), ctypes.c_int(C), ctypes.c_int(_GDN_QKVZ_STRIDE), s,
                        ),
                        "conv1d_decode_strided_launch",
                    )
                    _check(
                        _bk_lib.gdn_decode_strided_fp16_launch(
                            ptr(self.q1_buf), _NULL, ptr(self.ba_buf), ptr(L["A_log"]), ptr(L["dt_bias"]),
                            ptr(self.ssm_states[slot]), ptr(self.gdn_o),
                            ctypes.c_int(B), ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0), s,
                        ),
                        "gdn_decode_strided_fp16_launch",
                    )
                    if use_w8a8:
                        _check(
                            _bk_lib.gated_rmsnorm_strided_q8_g128_launch(
                                ptr(self.gdn_o), ptr(self.gdn_packed), ptr(L["norm_w"]), ptr(yq), ptr(ysc),
                                ctypes.c_int64(B * d.lin_heads), ctypes.c_int(_GDN_QKVZ_STRIDE),
                                ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                            ),
                            "gated_rmsnorm_strided_q8_g128_launch",
                        )
                        w8a8_g128_gemm(yq, ysc, L["w_out_q"], L["w_out_sc"], res_buf)
                    else:
                        _check(
                            _bk_lib.gated_rmsnorm_strided_launch(
                                ptr(self.gdn_o), ptr(self.gdn_packed), ptr(L["norm_w"]), ptr(self.gdn_y),
                                ctypes.c_int64(B * d.lin_heads), ctypes.c_int(_GDN_QKVZ_STRIDE),
                                ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,
                            ),
                            "gated_rmsnorm_strided_launch",
                        )
                        self._decode_lin(self.gdn_y, L["w_out_q"], L["w_out_sc"], res_buf, B, H, d.lin_heads * d.lin_dv, s)
            else:
                slot = L["slot"]
                if use_w8a8:
                    w8a8_g128_gemm(nq, nsc, L["w_qkv_q"], L["w_qkv_sc"], self.attn_packed)
                elif B == 1 and "proj6" in L:
                    lo, hi, sc = L["proj6"]
                    _check(
                        _bk_lib.w6a16_g128_lm_gemv_launch(
                            ptr(norm_buf), ptr(lo), ptr(hi), ptr(sc), ptr(self.attn_packed),
                            ctypes.c_int(B), ctypes.c_int(_ATTN_QKV_STRIDE), s,
                        ),
                        "w6a16_g128_lm_gemv_launch",
                    )
                else:
                    self._decode_lin(norm_buf, L["w_qkv_q"], L["w_qkv_sc"], self.attn_packed, B, _ATTN_QKV_STRIDE, H, s)
                _check(
                    _bk_lib.attn_prep_decode_q8_launch(
                        ptr(self.attn_packed), ptr(L["q_norm_p1"]), ptr(L["k_norm_p1"]),
                        ptr(self.cos_cache), ptr(self.sin_cache), ptr(self.pos_buf),
                        ptr(self.attn_q),
                        ptr(self.cache_k[slot]), ptr(self.cache_k_sc[slot]),
                        ptr(self.cache_v[slot]), ptr(self.cache_v_sc[slot]),
                        ctypes.c_int(B), ctypes.c_int(max_len), ctypes.c_float(eps), s,
                    ),
                    "attn_prep_decode_q8_launch",
                )
                _check(
                    _bk_lib.attn_decode_gqa_gated_q8_launch(
                        ptr(self.attn_q),
                        ptr(self.cache_k[slot]), ptr(self.cache_k_sc[slot]),
                        ptr(self.cache_v[slot]), ptr(self.cache_v_sc[slot]),
                        ptr(self.attn_packed), ptr(self.pos_buf),
                        ptr(self.attn_partial_o), ptr(self.attn_partial_lse), ptr(self.attn_out),
                        ctypes.c_int(B), ctypes.c_int(max_len), ctypes.c_int(ns), s,
                    ),
                    "attn_decode_gqa_gated_q8_launch",
                )
                self._decode_lin(self.attn_out, L["w_o_q"], L["w_o_sc"], res_buf, B, H, d.n_heads * d.head_dim, s)

            if use_w8a8:
                _check(
                    _bk_lib.add_rmsnorm_1024_q8_g128_launch(
                        ptr(h), ptr(res_buf), ptr(L["post_norm_p1"]), ptr(nq), ptr(nsc), _NULL,
                        ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(1), s,
                    ),
                    "add_rmsnorm_1024_q8_g128_launch",
                )
                w8a8_g128_mlp_swiglu_h128_q8(
                    nq, nsc, L["wg_q"], L["wg_sc"], L["wu_q"], L["wu_sc"], self.h128_sign_bf, aq, asc,
                )
                w8a8_g128_gemm(aq, asc, L["w_dn_q"], L["w_dn_sc"], res_buf)
            else:
                _check(
                    _bk_lib.add_rmsnorm_1024_launch(
                        ptr(h), ptr(res_buf), ptr(L["post_norm_p1"]), ptr(norm_buf),
                        ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(1), s,
                    ),
                    "add_rmsnorm_1024_launch",
                )
                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)
                _check(_bk_lib.swiglu_packed_launch(ptr(self.mlp_gu), ptr(self.mlp_act), ctypes.c_int64(B), s), "swiglu_packed_launch")
                if B == 1 and "dn6" in L:
                    dl, dh, ds = L["dn6"]
                    _check(_w6b_lib.w6_down_g64_launch(ptr(self.mlp_act), ptr(dl), ptr(dh), ptr(ds), ptr(res_buf), s), "w6_down")
                else:
                    self._decode_lin(self.mlp_act, L["w_dn_q"], L["w_dn_sc"], res_buf, B, H, d.intermediate, s)

            next_norm = self.layers[i + 1]["in_norm_p1"] if (i + 1 < n_layers) else self.final_norm_p1
            rot_next = 1 if (i + 1 < n_layers) else 0
            if use_w8a8:
                need_bf = (i + 1 == n_layers) or (self.layers[i + 1]["type"] == "linear_attention")
                _check(
                    _bk_lib.add_rmsnorm_1024_q8_g128_launch(
                        ptr(h), ptr(res_buf), ptr(next_norm),
                        ptr(nq), ptr(nsc), ptr(norm_buf) if need_bf else _NULL,
                        ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(rot_next), s,
                    ),
                    "add_rmsnorm_1024_q8_g128_launch",
                )
            else:
                _check(
                    _bk_lib.add_rmsnorm_1024_launch(
                        ptr(h), ptr(res_buf), ptr(next_norm), ptr(norm_buf),
                        ctypes.c_int64(B), ctypes.c_float(eps), ctypes.c_int(rot_next), s,
                    ),
                    "add_rmsnorm_1024_launch",
                )

        if B >= 32:
            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), "fwht_1024_copy_launch")
            quantize_eo_i8_g64(self.lm_x_rot, self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, True)
            bm, bn, nw, ns = (64, 128, 4, 2) if B >= 64 else (32, 128, 8, 3)
            w4g64_a8g64_gemm(self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, self.lm4, self.sc4, self.decode_logits_buf, bm, bn, nw, ns, True)
            lm_margin = 16.0
        elif B == 1:
            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), "fwht_1024_copy_launch")
            _check(_w4_lib.w4g64_lm_gemv_launch(ptr(self.lm_x_rot), ptr(self.lm4), ptr(self.sc4), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab), s), "w4g64_lm_gemv_launch")
            lm_margin = 16.0
        elif B <= 2:
            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), "fwht_1024_copy_launch")
            _check(
                _w5_lib.w5g64_lm_gemv_launch(
                    ptr(self.lm_x_rot), ptr(self.lm_w5_lo4), ptr(self.lm_w5_hi1), ptr(self.lm_w5_sc),
                    ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab), s,
                ),
                "w5g64_lm_gemv_launch",
            )
            lm_margin = 12.0
        else:
            self._decode_lin(norm_buf, self.lm_q, self.lm_sc, self.decode_logits_buf, B, d.vocab, H, s)
            lm_margin = 3.5
        if (B <= 2 or B >= 32) and (d.vocab & 7) == 0:
            _cap = 512 if B <= 2 else 512
            _check(
                _w5_lib.rerank_hist_cap_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),
                    ptr(self.lm_gcnt), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab),
                    ctypes.c_float(lm_margin), ctypes.c_int(_cap), s,
                ),
                "rerank_hist_cap_launch",
            )
        elif (d.vocab & 7) == 0:
            _check(
                _rr_lib.rerank_fast_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.decode_logits_buf),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "rerank_fast_launch",
            )
        else:
            _check(
                _bk_lib.lm_rerank_bf16_launch(
                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.decode_logits_buf),
                    ctypes.c_int(B), ctypes.c_int(d.vocab), ctypes.c_float(lm_margin), s,
                ),
                "lm_rerank_bf16_launch",
            )
        if self.win_pos is not None:
            _check(
                _sf_lib.gdn_win32_flush_all18_fp12_launch(
                    ptr(self._s0_hi_all), ptr(self._s0_lo_all), ptr(self._s0_eb_all),
                    ptr(self._win_k_all), ptr(self._win_u_all), ptr(self._win_g_all),
                    ptr(self.win_pos), ctypes.c_int(B), ctypes.c_int(len(self._gdn_layer_ids)), s,
                ),
                "gdn_win32_flush_all18_fp12_launch",
            )
            _check(_bk_lib.inc_pos_win_launch(ptr(self.pos_buf), ptr(self.win_pos), s), "inc_pos_win_launch")
        else:
            _check(_bk_lib.inc_pos_launch(ptr(self.pos_buf), s), "inc_pos_launch")

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.decode_ids_buf.copy_(input_ids)
        if self._graph is not None:
            self._graph.replay()
            return self.decode_logits_buf
        if not self._decode_warm:
            self._decode_step_body()
            self._decode_warm = True
            return self.decode_logits_buf
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._decode_step_body()
        self._graph = g
        self._graph.replay()
        return self.decode_logits_buf
