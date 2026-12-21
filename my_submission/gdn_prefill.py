import ctypes
import os
import torch
import triton
import triton.language as tl

from gdnbench.cuda import load_cuda, ptr, stream

_DIR = os.path.dirname(os.path.abspath(__file__))
_solve_lib = load_cuda([os.path.join(_DIR, "solve_tril.cu")], name="solve_tril_k")
_solve_lib.solve_tril_64_bf16_launch.restype = ctypes.c_int
_solve_lib.solve_tril_32_bf16_launch.restype = ctypes.c_int
_solve_lib.solve_tril_16_bf16_launch.restype = ctypes.c_int


# =============================================================================
# Kernel 1: Prep (k l2norm, beta, g, gc * log2(e)) + strictly-lower KKT A [BT, BT]
# Stores gc in base-2 log units so Kernel 3 uses single-instruction exp2 everywhere.
# =============================================================================
@triton.jit
def _gdn_kkt_kernel(
    qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
    A_ptr, gc_ptr, beta_ptr,
    T, NT,
    stride_qkv_b, stride_qkv_t,
    stride_ab_b, stride_ab_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
):
    cid_t = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    cid = bh * NT + cid_t

    offs_t = cid_t * BT + tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    mask_t = offs_t < T

    LOG2E: tl.constexpr = 1.4426950408889634

    ab_base = b * stride_ab_b + h
    a_val = tl.load(a_ptr + ab_base + offs_t * stride_ab_t, mask=mask_t, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + ab_base + offs_t * stride_ab_t, mask=mask_t, other=0.0).to(tl.float32)
    A_log_h = tl.load(A_log_ptr + h).to(tl.float32)
    dt_h = tl.load(dt_bias_ptr + h).to(tl.float32)

    x_sp = a_val + dt_h
    sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
    g = tl.where(mask_t, -tl.exp(A_log_h) * sp, 0.0)
    beta = tl.where(mask_t, tl.sigmoid(b_val), 0.0)
    gc = tl.cumsum(g, axis=0) * LOG2E

    t_idx = tl.arange(0, BT)
    tl.store(gc_ptr + cid * BT + t_idx, gc)
    tl.store(beta_ptr + cid * BT + t_idx, beta)

    k_base = b * stride_qkv_b + H * D + h * D
    k = tl.load(qkv_ptr + k_base + offs_t[:, None] * stride_qkv_t + offs_d[None, :],
                mask=mask_t[:, None], other=0.0).to(tl.float32)
    k_bf = (k * tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)

    kk = tl.dot(k_bf, tl.trans(k_bf), out_dtype=tl.float32)
    strict_lower = t_idx[:, None] > t_idx[None, :]
    diff = tl.where(strict_lower, gc[:, None] - gc[None, :], -float("inf"))
    A = tl.where(strict_lower, kk * beta[:, None] * tl.math.exp2(diff), 0.0)
    tl.store(A_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :], A.to(tl.bfloat16))


# =============================================================================
# Kernel 3: Fused WY rhs (u, w) + State Scan + Intra-chunk Output (zero S_chunks/u/w HBM!)
# gc is pre-scaled by log2(e). Uses acc= fusion to minimize live fp32 registers.
# =============================================================================
@triton.jit
def _gdn_scan_out_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    o_ptr, S_out_ptr,
    T, NT,
    stride_qkv_b, stride_qkv_t,
    stride_o_b, stride_o_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
    K_RELOAD: tl.constexpr,
):
    bh = tl.program_id(0)
    v_tile = tl.program_id(1)
    b = bh // H
    h = bh - b * H

    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v = v_tile * BV + tl.arange(0, BV)
    lower = t_idx[:, None] >= t_idx[None, :]

    INV_SQRT_D: tl.constexpr = 0.08838834764831845

    q_base = b * stride_qkv_b + h * D
    k_base = q_base + H * D
    v_base = q_base + 2 * H * D + offs_v[None, :]
    o_base = b * stride_o_b + h * D + offs_v[None, :]

    S = tl.zeros([D, BV], dtype=tl.float32)

    for cid_t in range(0, NT):
        cid = bh * NT + cid_t
        offs_t = cid_t * BT + t_idx
        mask_t = offs_t < T
        row_t = offs_t[:, None] * stride_qkv_t

        gc = tl.load(gc_ptr + cid * BT + t_idx)
        beta = tl.load(beta_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])

        e_gc = tl.math.exp2(gc)
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)

        # Normalize k and immediately drop fp32 k
        kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)

        beta_bf = beta.to(tl.bfloat16)
        e_gc_bf = e_gc.to(tl.bfloat16)

        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)

        S_bf = S.to(tl.bfloat16)
        v = tl.load(qkv_ptr + v_base + row_t, mask=mask_t[:, None], other=0.0)
        vb = v * beta_bf[:, None]
        u = tl.dot(M, vb, out_dtype=tl.float32)

        vn_bf = (u - tl.dot(w, S_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        if K_RELOAD:
            kf2 = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
            k_bf2 = (kf2 * tl.rsqrt(tl.sum(kf2 * kf2, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        else:
            k_bf2 = k_bf

        # Load q and immediately drop fp32 q
        qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)

        qk = tl.dot(q_bf, tl.trans(k_bf2), out_dtype=tl.float32)
        diff = tl.where(lower, gc[:, None] - gc[None, :], -float("inf"))
        attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)

        qd = q_bf * e_gc_bf[:, None]
        o_c = tl.dot(qd, S_bf, out_dtype=tl.float32)
        o_c = tl.dot(attn, vn_bf, acc=o_c, out_dtype=tl.float32)
        tl.store(o_ptr + o_base + offs_t[:, None] * stride_o_t, o_c.to(tl.bfloat16), mask=mask_t[:, None])

        kd = k_bf2 * e_kd.to(tl.bfloat16)[:, None]
        S = tl.dot(tl.trans(kd), vn_bf, acc=S * cd, out_dtype=tl.float32)

    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v[None, :], S.to(S_out_ptr.dtype.element_ty))


_NUM_SMS_CACHE = {}


def _get_num_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _NUM_SMS_CACHE.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _NUM_SMS_CACHE[idx] = n
    return n


def gdn_prefill_fast(qkv, a, b, A_log, dt_bias, bt=None, bv=None, nw1=2, nw3=4, ns3=None, k_reload=False, S_out=None):
    B, T, C = qkv.shape
    H = 16
    D = 128
    num_sms = _get_num_sms(qkv.device)
    if bv is None:
        # Use BV=32 when BV=64's grid (B * 16 * 2) would leave SMs idle (e.g. 1x16384 on 58-SM L4).
        bv = 32 if (B * H * 2 < num_sms) else 64
    if bt is None:
        # BT=32, ns3=2 (47.7 KB smem = 2 CTAs/SM, 86 spills vs 128) beats BT=64 once the grid
        # saturates 2+ CTAs/SM (e.g. 4x2048 and 64x512 on both 20-SM 4050 and 58-SM L4).
        if bv == 64 and T >= 512 and (B * H * 2 >= num_sms * 2):
            bt = 32
            if ns3 is None:
                ns3 = 2
        else:
            bt = 64
            if ns3 is None:
                ns3 = 1
    elif ns3 is None:
        ns3 = 1
    NT = triton.cdiv(T, bt)
    n_chunks = B * H * NT

    A = torch.empty((n_chunks, bt, bt), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((n_chunks, bt), device=qkv.device, dtype=torch.float32)
    beta = torch.empty((n_chunks, bt), device=qkv.device, dtype=torch.float32)

    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt_bias,
        A, gc, beta,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        a.stride(0), a.stride(1),
        H=H, D=D, BT=bt,
        num_warps=nw1, num_stages=2,
    )

    if bt == 64:
        err = _solve_lib.solve_tril_64_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
    elif bt == 32:
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
    else:
        err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
    if err != 0:
        raise RuntimeError(f"solve_tril_launch failed with CUDA error {err}")

    o = torch.empty((B, T, H, D), device=qkv.device, dtype=qkv.dtype)
    S = torch.empty((B, H, D, D), device=qkv.device, dtype=torch.float32) if S_out is None else S_out

    _gdn_scan_out_kernel[(B * H, D // bv)](
        qkv, A, gc, beta,
        o, S,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        o.stride(0), o.stride(1),
        H=H, D=D, BT=bt, BV=bv, K_RELOAD=k_reload,
        num_warps=nw3, num_stages=ns3,
    )
    return o, S
