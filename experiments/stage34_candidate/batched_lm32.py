"""Stage 32 batched W4g64 / W5g64 / W6g64 INT8-Tensor-Core kernels (even/odd nibble split).

Computes exact signed weights (u - bias) in registers with zero interleave/transpose,
using native sm_89 INT8 Tensor Core mma.sync (tl.dot int8 -> int32) and evict_first
hints on streaming packed weights.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant_eo_i8_g64_kernel(
    x_ptr, qe_ptr, qo_ptr, sc_ptr, sx_ptr,
    B, K,
    stride_xb, stride_qb, stride_sb,
    NG: tl.constexpr,
    COMPUTE_SUM: tl.constexpr,
):
    # One program per (batch row, group of 64)
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)
    j = tl.arange(0, 32)
    x_base = x_ptr + pid_b * stride_xb + pid_g * 64
    xe = tl.load(x_base + 2 * j).to(tl.float32)
    xo = tl.load(x_base + 2 * j + 1).to(tl.float32)
    amax = tl.maximum(tl.max(tl.maximum(tl.abs(xe), tl.abs(xo)), axis=0), 1e-12)
    sc = amax * (1.0 / 127.0)
    inv_sc = 127.0 / amax
    qe = tl.clamp(tl.extra.cuda.libdevice.rint(xe * inv_sc), -127.0, 127.0).to(tl.int8)
    qo = tl.clamp(tl.extra.cuda.libdevice.rint(xo * inv_sc), -127.0, 127.0).to(tl.int8)
    q_off = pid_b * stride_qb + pid_g * 32 + j
    tl.store(qe_ptr + q_off, qe)
    tl.store(qo_ptr + q_off, qo)
    tl.store(sc_ptr + pid_b * stride_sb + pid_g, sc)
    if COMPUTE_SUM:
        s_val = tl.sum(qe.to(tl.int32) + qo.to(tl.int32), axis=0)
        tl.store(sx_ptr + pid_b * stride_sb + pid_g, s_val)


def quantize_eo_i8_g64(
    x: torch.Tensor,
    qe: torch.Tensor | None = None,
    qo: torch.Tensor | None = None,
    sc: torch.Tensor | None = None,
    sx: torch.Tensor | None = None,
    compute_sum: bool = True,
):
    B, K = x.shape
    assert K % 64 == 0
    NG = K // 64
    KH = K // 2
    if qe is None:
        qe = torch.empty((B, KH), device=x.device, dtype=torch.int8)
    if qo is None:
        qo = torch.empty((B, KH), device=x.device, dtype=torch.int8)
    if sc is None:
        sc = torch.empty((B, NG), device=x.device, dtype=torch.float32)
    if compute_sum and sx is None:
        sx = torch.empty((B, NG), device=x.device, dtype=torch.int32)
    _quant_eo_i8_g64_kernel[(B, NG)](
        x, qe, qo, sc, sx if compute_sum else sc,
        B, K,
        x.stride(0), qe.stride(0), sc.stride(0),
        NG=NG, COMPUTE_SUM=compute_sum,
        num_warps=1,
    )
    return qe, qo, sc, sx


@triton.jit
def _w4g64_a8g64_eo_kernel(
    ae_ptr, ao_ptr, sa_ptr, sx_ptr,
    wq_ptr, ws_ptr,
    out_ptr,
    M, N,
    stride_ab, stride_sab,
    stride_wn, stride_wsn,
    stride_ob, stride_on,
    NG: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    USE_SX: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    # 1D sweep over N (small M=32/64 fits in 1-2 CTAs along M)
    pid_n = pid % num_n
    pid_m = pid // num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    j = tl.arange(0, 32)
    mm = offs_m < M
    mn = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(0, NG):
        k32 = kg * 32 + j
        ae = tl.load(ae_ptr + offs_m[:, None] * stride_ab + k32[None, :], mask=mm[:, None], other=0)
        ao = tl.load(ao_ptr + offs_m[:, None] * stride_ab + k32[None, :], mask=mm[:, None], other=0)
        bb = tl.load(
            wq_ptr + offs_n[:, None] * stride_wn + k32[None, :],
            mask=mn[:, None], other=0, eviction_policy="evict_first",
        )
        if USE_SX:
            we = (bb & 0x0F).to(tl.int8)
            wo = (bb >> 4).to(tl.int8)
            p = tl.dot(ae, tl.trans(we), out_dtype=tl.int32)
            p = tl.dot(ao, tl.trans(wo), acc=p, out_dtype=tl.int32)
            sx = tl.load(sx_ptr + offs_m * stride_sab + kg, mask=mm, other=0)
            p = p - 7 * sx[:, None]
        else:
            we = (bb & 0x0F).to(tl.int8) - 7
            wo = (bb >> 4).to(tl.int8) - 7
            p = tl.dot(ae, tl.trans(we), out_dtype=tl.int32)
            p = tl.dot(ao, tl.trans(wo), acc=p, out_dtype=tl.int32)
        sa = tl.load(sa_ptr + offs_m * stride_sab + kg, mask=mm, other=0.0)
        sb = tl.load(ws_ptr + offs_n * stride_wsn + kg, mask=mn, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += p.to(tl.float32) * (sa[:, None] * sb[None, :])

    tl.store(
        out_ptr + offs_m[:, None] * stride_ob + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mm[:, None] & mn[None, :],
    )


@triton.jit
def _w5g64_a8g64_eo_kernel(
    ae_ptr, ao_ptr, sa_ptr, sx_ptr,
    wlo_ptr, whi_ptr, ws_ptr,
    out_ptr,
    M, N,
    stride_ab, stride_sab,
    stride_wn, stride_whn, stride_wsn,
    stride_ob, stride_on,
    NG: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    USE_SX: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_n = pid % num_n
    pid_m = pid // num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    j = tl.arange(0, 32)
    j8 = tl.arange(0, 8)
    sh_e = (tl.arange(0, 4) * 2).to(tl.uint8)
    sh_o = sh_e + 1
    mm = offs_m < M
    mn = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(0, NG):
        k32 = kg * 32 + j
        ae = tl.load(ae_ptr + offs_m[:, None] * stride_ab + k32[None, :], mask=mm[:, None], other=0)
        ao = tl.load(ao_ptr + offs_m[:, None] * stride_ab + k32[None, :], mask=mm[:, None], other=0)
        bl = tl.load(
            wlo_ptr + offs_n[:, None] * stride_wn + k32[None, :],
            mask=mn[:, None], other=0, eviction_policy="evict_first",
        )
        # Coalesced [BN, 8] load (each byte holds 4 even + 4 odd MSBs), unpack to [BN, 32].
        bh8 = tl.load(
            whi_ptr + offs_n[:, None] * stride_whn + (kg * 8 + j8)[None, :],
            mask=mn[:, None], other=0, eviction_policy="evict_first",
        )
        he = tl.reshape(((bh8[:, :, None] >> sh_e[None, None, :]) & 1) << 4, (BN, 32))
        ho = tl.reshape(((bh8[:, :, None] >> sh_o[None, None, :]) & 1) << 4, (BN, 32))
        if USE_SX:
            we = ((bl & 0x0F) | he).to(tl.int8)
            wo = ((bl >> 4) | ho).to(tl.int8)
            p = tl.dot(ae, tl.trans(we), out_dtype=tl.int32)
            p = tl.dot(ao, tl.trans(wo), acc=p, out_dtype=tl.int32)
            sx = tl.load(sx_ptr + offs_m * stride_sab + kg, mask=mm, other=0)
            p = p - 15 * sx[:, None]
        else:
            we = ((bl & 0x0F) | he).to(tl.int8) - 15
            wo = ((bl >> 4) | ho).to(tl.int8) - 15
            p = tl.dot(ae, tl.trans(we), out_dtype=tl.int32)
            p = tl.dot(ao, tl.trans(wo), acc=p, out_dtype=tl.int32)
        sa = tl.load(sa_ptr + offs_m * stride_sab + kg, mask=mm, other=0.0)
        sb = tl.load(ws_ptr + offs_n * stride_wsn + kg, mask=mn, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += p.to(tl.float32) * (sa[:, None] * sb[None, :])

    tl.store(
        out_ptr + offs_m[:, None] * stride_ob + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mm[:, None] & mn[None, :],
    )


@triton.jit
def _w6g64_a8g64_eo_kernel(
    ae_ptr, ao_ptr, sa_ptr, sx_ptr,
    wlo_ptr, whi_ptr, ws_ptr,
    out_ptr,
    M, N,
    stride_ab, stride_sab,
    stride_wn, stride_whn, stride_wsn,
    stride_ob, stride_on,
    NG: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    USE_SX: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_n = pid % num_n
    pid_m = pid // num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    j = tl.arange(0, 32)
    hb_idx = j >> 1
    hb_sh_e = (j & 1) * 4
    hb_sh_o = hb_sh_e + 2
    mm = offs_m < M
    mn = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(0, NG):
        k32 = kg * 32 + j
        ae = tl.load(ae_ptr + offs_m[:, None] * stride_ab + k32[None, :], mask=mm[:, None], other=0)
        ao = tl.load(ao_ptr + offs_m[:, None] * stride_ab + k32[None, :], mask=mm[:, None], other=0)
        bl = tl.load(
            wlo_ptr + offs_n[:, None] * stride_wn + k32[None, :],
            mask=mn[:, None], other=0, eviction_policy="evict_first",
        )
        bh = tl.load(
            whi_ptr + offs_n[:, None] * stride_whn + (kg * 16 + hb_idx)[None, :],
            mask=mn[:, None], other=0, eviction_policy="evict_first",
        )
        he = ((bh >> hb_sh_e[None, :]) & 3) << 4
        ho = ((bh >> hb_sh_o[None, :]) & 3) << 4
        if USE_SX:
            we = ((bl & 0x0F) | he).to(tl.int8)
            wo = ((bl >> 4) | ho).to(tl.int8)
            p = tl.dot(ae, tl.trans(we), out_dtype=tl.int32)
            p = tl.dot(ao, tl.trans(wo), acc=p, out_dtype=tl.int32)
            sx = tl.load(sx_ptr + offs_m * stride_sab + kg, mask=mm, other=0)
            p = p - 31 * sx[:, None]
        else:
            we = ((bl & 0x0F) | he).to(tl.int8) - 31
            wo = ((bl >> 4) | ho).to(tl.int8) - 31
            p = tl.dot(ae, tl.trans(we), out_dtype=tl.int32)
            p = tl.dot(ao, tl.trans(wo), acc=p, out_dtype=tl.int32)
        sa = tl.load(sa_ptr + offs_m * stride_sab + kg, mask=mm, other=0.0)
        sb = tl.load(ws_ptr + offs_n * stride_wsn + kg, mask=mn, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += p.to(tl.float32) * (sa[:, None] * sb[None, :])

    tl.store(
        out_ptr + offs_m[:, None] * stride_ob + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mm[:, None] & mn[None, :],
    )


def w4g64_a8g64_gemm(ae, ao, sa, sx, wq, ws, out, bm=64, bn=64, nw=4, ns=3, use_sx=True):
    M = ae.shape[0]
    N = wq.shape[0]
    NG = ws.shape[1]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _w4g64_a8g64_eo_kernel[grid](
        ae, ao, sa, sx if use_sx else sa, wq, ws, out,
        M, N, ae.stride(0), sa.stride(0), wq.stride(0), ws.stride(0), out.stride(0), out.stride(1),
        NG=NG, BM=bm, BN=bn, USE_SX=use_sx, num_warps=nw, num_stages=ns,
    )
    return out


def w5g64_a8g64_gemm(ae, ao, sa, sx, wlo, whi, ws, out, bm=64, bn=64, nw=4, ns=3, use_sx=True):
    M = ae.shape[0]
    N = wlo.shape[0]
    NG = ws.shape[1]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _w5g64_a8g64_eo_kernel[grid](
        ae, ao, sa, sx if use_sx else sa, wlo, whi, ws, out,
        M, N, ae.stride(0), sa.stride(0), wlo.stride(0), whi.stride(0), ws.stride(0), out.stride(0), out.stride(1),
        NG=NG, BM=bm, BN=bn, USE_SX=use_sx, num_warps=nw, num_stages=ns,
    )
    return out


def w6g64_a8g64_gemm(ae, ao, sa, sx, wlo, whi, ws, out, bm=64, bn=64, nw=4, ns=3, use_sx=True):
    M = ae.shape[0]
    N = wlo.shape[0]
    NG = ws.shape[1]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _w6g64_a8g64_eo_kernel[grid](
        ae, ao, sa, sx if use_sx else sa, wlo, whi, ws, out,
        M, N, ae.stride(0), sa.stride(0), wlo.stride(0), whi.stride(0), ws.stride(0), out.stride(0), out.stride(1),
        NG=NG, BM=bm, BN=bn, USE_SX=use_sx, num_warps=nw, num_stages=ns,
    )
    return out
