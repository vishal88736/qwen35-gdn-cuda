"""Stage 6D: SageAttention2-style INT8 QK^T + FP8 E4M3 PV causal prefill kernel.

Design (specialized for Qwen3.5-0.8B full-attention head_dim=256, 4:1 GQA):
- Exact per-channel K-smoothing: subtracts k_mean[b, kv_h, d] = mean_t K[b, kv_h, t, d]
  in FP32 before symmetric INT8 quantization (cancels identically in causal softmax).
- Per-row INT8 quantization for Q and smoothed K (folds 256^-0.5 * log2(e) into q_sc).
- Per-channel FP8 E4M3 quantization + transpose of V -> V_fp8_t [B, H_KV, 256, T]
  (col-major layout for native Ada sm_89 FP8 Tensor Core P @ V; v_sc / 448 applied once
  in the epilogue).
- Triton INT8 QK^T (int32 acc, split-D=128) + online exp2 FP32 softmax + FP8 P @ V
  (FP32 acc), BM=128, BN=64, nw=8, ns=2, heaviest-first causal scheduling.
"""
import torch
import triton
import triton.language as tl

_LOG2E_SCALE = 0.0625 * 1.4426950408889634  # 256^-0.5 * log2(e)


@triton.jit
def _sage_quant_q_row_kernel(
    Q, Q_i8, Q_sc,
    T,
    BM_R: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1).to(tl.int64)
    offs_r = pid_m * BM_R + tl.arange(0, BM_R)
    offs_d = tl.arange(0, 256)
    mask = offs_r[:, None] < T
    base = pid_bh * T * 256
    q = tl.load(Q + base + offs_r[:, None].to(tl.int64) * 256 + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), axis=1), 1e-12)
    qi = tl.extra.cuda.libdevice.rint(q * (127.0 / amax)[:, None])
    qi = tl.maximum(tl.minimum(qi, 127.0), -127.0).to(tl.int8)
    tl.store(Q_i8 + base + offs_r[:, None].to(tl.int64) * 256 + offs_d[None, :], qi, mask=mask)
    tl.store(Q_sc + pid_bh * T + offs_r, (amax / 127.0) * SCALE, mask=offs_r < T)


@triton.jit
def _sage_quant_k_smooth_row_kernel(
    K, K_mean, K_i8, K_sc,
    T,
    BM_R: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bkv = tl.program_id(1).to(tl.int64)
    offs_r = pid_m * BM_R + tl.arange(0, BM_R)
    offs_d = tl.arange(0, 256)
    mask = offs_r[:, None] < T
    base = pid_bkv * T * 256
    km = tl.load(K_mean + pid_bkv * 256 + offs_d)[None, :].to(tl.float32)
    k = tl.load(K + base + offs_r[:, None].to(tl.int64) * 256 + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    ks = k - km
    amax = tl.maximum(tl.max(tl.abs(ks), axis=1), 1e-12)
    ki = tl.extra.cuda.libdevice.rint(ks * (127.0 / amax)[:, None])
    ki = tl.maximum(tl.minimum(ki, 127.0), -127.0).to(tl.int8)
    tl.store(K_i8 + base + offs_r[:, None].to(tl.int64) * 256 + offs_d[None, :], ki, mask=mask)
    tl.store(K_sc + pid_bkv * T + offs_r, amax / 127.0, mask=offs_r < T)


@triton.jit
def _sage_quant_v_trans_fp8_kernel(
    V, V_sc, V_fp8_t, T,
    BT: tl.constexpr, BD: tl.constexpr,
    V_IS_AMAX: tl.constexpr = False,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_bkv = tl.program_id(2).to(tl.int64)
    offs_t = pid_t * BT + tl.arange(0, BT)
    offs_d = pid_d * BD + tl.arange(0, BD)
    mt = offs_t < T
    sc = tl.load(V_sc + pid_bkv * 256 + offs_d)
    if V_IS_AMAX:
        sc = tl.maximum(sc, 1e-12) * (1.0 / 448.0)
    inv_sc = tl.where(sc > 0.0, 1.0 / sc, 0.0)
    base = pid_bkv * T * 256
    v = tl.load(V + base + offs_t[:, None].to(tl.int64) * 256 + offs_d[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
    vf = tl.clamp(v * inv_sc[None, :], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(V_fp8_t + base + offs_d[:, None].to(tl.int64) * T + offs_t[None, :], tl.trans(vf), mask=mt[None, :])


@triton.jit
def _sage2_attn_prefill_gqa_kernel(
    Q_i8, Q_sc,
    K_i8, K_sc,
    V_fp8_t, V_sc,
    Out,
    T, num_m_blocks,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVEN_T: tl.constexpr,
    V_IS_AMAX: tl.constexpr = False,
):
    pid_m = (num_m_blocks - 1) - tl.program_id(0)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // H_Q
    qh = pid_bh - b * H_Q
    pid_bkv = b * H_KV + (qh // GROUP)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d0 = tl.arange(0, 128)
    offs_d1 = 128 + offs_d0

    q_base = pid_bh * T * 256
    kv_base = pid_bkv * T * 256
    qs_base = pid_bh * T
    ks_base = pid_bkv * T

    mm = offs_m < T
    if EVEN_T:
        q0 = tl.load(Q_i8 + q_base + offs_m[:, None].to(tl.int64) * 256 + offs_d0[None, :])
        q1 = tl.load(Q_i8 + q_base + offs_m[:, None].to(tl.int64) * 256 + offs_d1[None, :])
        q_sc = tl.load(Q_sc + qs_base + offs_m)
    else:
        q0 = tl.load(Q_i8 + q_base + offs_m[:, None].to(tl.int64) * 256 + offs_d0[None, :], mask=mm[:, None], other=0)
        q1 = tl.load(Q_i8 + q_base + offs_m[:, None].to(tl.int64) * 256 + offs_d1[None, :], mask=mm[:, None], other=0)
        q_sc = tl.load(Q_sc + qs_base + offs_m, mask=mm, other=0.0)

    m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc0 = tl.zeros([BM, 128], dtype=tl.float32)
    acc1 = tl.zeros([BM, 128], dtype=tl.float32)

    start_m = pid_m * BM
    hi_diag = tl.minimum(start_m + BM, T)

    # Full unmasked causal KV blocks.
    for start_n in range(0, start_m, BN):
        offs_n = start_n + offs_n0
        off_n64 = offs_n[:, None].to(tl.int64) * 256
        k0 = tl.load(K_i8 + kv_base + off_n64 + offs_d0[None, :])
        qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.int32)
        k1 = tl.load(K_i8 + kv_base + off_n64 + offs_d1[None, :])
        qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.int32)

        k_sc = tl.load(K_sc + ks_base + offs_n)
        s = qk.to(tl.float32) * (q_sc[:, None] * k_sc[None, :])

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(s - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        p_fp8 = (p * 448.0).to(tl.float8e4nv)

        vt0 = tl.load(V_fp8_t + kv_base + offs_d0[:, None].to(tl.int64) * T + offs_n[None, :])
        acc0 = tl.dot(p_fp8, tl.trans(vt0), acc=acc0, out_dtype=tl.float32)
        vt1 = tl.load(V_fp8_t + kv_base + offs_d1[:, None].to(tl.int64) * T + offs_n[None, :])
        acc1 = tl.dot(p_fp8, tl.trans(vt1), acc=acc1, out_dtype=tl.float32)
        m_i = m_ij

    # Diagonal causal KV blocks.
    for start_n in range(start_m, hi_diag, BN):
        offs_n = start_n + offs_n0
        off_n64 = offs_n[:, None].to(tl.int64) * 256
        if EVEN_T:
            k0 = tl.load(K_i8 + kv_base + off_n64 + offs_d0[None, :])
            qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.int32)
            k1 = tl.load(K_i8 + kv_base + off_n64 + offs_d1[None, :])
            qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.int32)
            k_sc = tl.load(K_sc + ks_base + offs_n)
            s = qk.to(tl.float32) * (q_sc[:, None] * k_sc[None, :])
            s = tl.where(offs_m[:, None] >= offs_n[None, :], s, -float("inf"))
        else:
            mn = offs_n < T
            k0 = tl.load(K_i8 + kv_base + off_n64 + offs_d0[None, :], mask=mn[:, None], other=0)
            qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.int32)
            k1 = tl.load(K_i8 + kv_base + off_n64 + offs_d1[None, :], mask=mn[:, None], other=0)
            qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.int32)
            k_sc = tl.load(K_sc + ks_base + offs_n, mask=mn, other=0.0)
            s = qk.to(tl.float32) * (q_sc[:, None] * k_sc[None, :])
            s = tl.where((offs_m[:, None] >= offs_n[None, :]) & mn[None, :], s, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(s - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        p_fp8 = (p * 448.0).to(tl.float8e4nv)

        if EVEN_T:
            vt0 = tl.load(V_fp8_t + kv_base + offs_d0[:, None].to(tl.int64) * T + offs_n[None, :])
            vt1 = tl.load(V_fp8_t + kv_base + offs_d1[:, None].to(tl.int64) * T + offs_n[None, :])
        else:
            mn = offs_n < T
            vt0 = tl.load(V_fp8_t + kv_base + offs_d0[:, None].to(tl.int64) * T + offs_n[None, :], mask=mn[None, :], other=0.0)
            vt1 = tl.load(V_fp8_t + kv_base + offs_d1[:, None].to(tl.int64) * T + offs_n[None, :], mask=mn[None, :], other=0.0)
        acc0 = tl.dot(p_fp8, tl.trans(vt0), acc=acc0, out_dtype=tl.float32)
        acc1 = tl.dot(p_fp8, tl.trans(vt1), acc=acc1, out_dtype=tl.float32)
        m_i = m_ij

    vs0 = tl.load(V_sc + pid_bkv * 256 + offs_d0)
    vs1 = tl.load(V_sc + pid_bkv * 256 + offs_d1)
    if V_IS_AMAX:
        vs0 = tl.maximum(vs0, 1e-12)
        vs1 = tl.maximum(vs1, 1e-12)
        inv_l = tl.where(l_i > 0.0, (1.0 / (448.0 * 448.0)) / l_i, 0.0)
    else:
        inv_l = tl.where(l_i > 0.0, (1.0 / 448.0) / l_i, 0.0)
    acc0 = (acc0 * (inv_l[:, None] * vs0[None, :])).to(tl.bfloat16)
    acc1 = (acc1 * (inv_l[:, None] * vs1[None, :])).to(tl.bfloat16)
    if EVEN_T:
        tl.store(Out + q_base + offs_m[:, None].to(tl.int64) * 256 + offs_d0[None, :], acc0)
        tl.store(Out + q_base + offs_m[:, None].to(tl.int64) * 256 + offs_d1[None, :], acc1)
    else:
        tl.store(Out + q_base + offs_m[:, None].to(tl.int64) * 256 + offs_d0[None, :], acc0, mask=mm[:, None])
        tl.store(Out + q_base + offs_m[:, None].to(tl.int64) * 256 + offs_d1[None, :], acc1, mask=mm[:, None])


def sage_attn_prefill_gqa(
    q: torch.Tensor | None,
    k: torch.Tensor,
    v: torch.Tensor,
    q_i8: torch.Tensor | None = None,
    q_sc: torch.Tensor | None = None,
    k_i8: torch.Tensor | None = None,
    k_sc: torch.Tensor | None = None,
    v_fp8_t: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    q_i8_ready: bool = False,
    k_mean: torch.Tensor | None = None,
    v_amax: torch.Tensor | None = None,
) -> torch.Tensor:
    if q_i8_ready:
        B, H_Q, T, D = q_i8.shape
    else:
        B, H_Q, T, D = q.shape
    H_KV = k.shape[1]
    assert D == 256 and H_Q % H_KV == 0
    if q_i8 is None:
        q_i8 = torch.empty((B, H_Q, T, D), device=k.device, dtype=torch.int8)
    if q_sc is None:
        q_sc = torch.empty((B, H_Q, T), device=k.device, dtype=torch.float32)
    if k_i8 is None:
        k_i8 = torch.empty((B, H_KV, T, D), device=k.device, dtype=torch.int8)
    if k_sc is None:
        k_sc = torch.empty((B, H_KV, T), device=k.device, dtype=torch.float32)
    if v_fp8_t is None:
        v_fp8_t = torch.empty((B, H_KV, D, T), device=v.device, dtype=torch.float8_e4m3fn)
    if out is None:
        out = torch.empty((B, H_Q, T, D), device=k.device, dtype=v.dtype)

    if k_mean is None:
        k_mean = k.mean(dim=2, dtype=torch.float32)
    v_is_amax = v_amax is not None
    v_sc = v_amax if v_is_amax else (v.abs().amax(dim=2).float().clamp(min=1e-12) / 448.0)
    bm_r = 4
    if not q_i8_ready:
        _sage_quant_q_row_kernel[(triton.cdiv(T, bm_r), B * H_Q)](
            q, q_i8, q_sc, T, BM_R=bm_r, SCALE=_LOG2E_SCALE, num_warps=4,
        )
    _sage_quant_k_smooth_row_kernel[(triton.cdiv(T, bm_r), B * H_KV)](
        k, k_mean, k_i8, k_sc, T, BM_R=bm_r, num_warps=4,
    )
    _sage_quant_v_trans_fp8_kernel[(triton.cdiv(T, 32), 256 // 32, B * H_KV)](
        v, v_sc, v_fp8_t, T, BT=32, BD=32, V_IS_AMAX=v_is_amax, num_warps=4,
    )
    bm, bn = 128, 64
    num_m = triton.cdiv(T, bm)
    _sage2_attn_prefill_gqa_kernel[(num_m, B * H_Q)](
        q_i8, q_sc, k_i8, k_sc, v_fp8_t, v_sc, out,
        T, num_m,
        H_Q=H_Q, H_KV=H_KV, GROUP=H_Q // H_KV,
        BM=bm, BN=bn, EVEN_T=(T % bm == 0 and T % bn == 0),
        V_IS_AMAX=v_is_amax,
        num_warps=8, num_stages=2,
    )
    return out
