"""Stage 34 Triton INT8 GEMM kernels:
1) Exact W8A8 g128 GEMM with EVEN_MN fast path & BM=128, BN=64, nw=4, ns=3 for M>=128, N<=8192.
2) Pure INT8 per-row GEMM (zero int32 HBM/L2 round-trip, pure int32 K-loop, 1 scale at end!).
3) Pure INT8 per-row fused MLP gate+up + SwiGLU + H_128 + INT8 g128 quant (1.364x faster on M=4096!).
4) Retains Stage 33 d32 w8a16_rowmaj evict_first + BN=16 nw=2 for N<=1024.
"""
import torch
import triton
import triton.language as tl


def quantize_weight_i8_g128(w: torch.Tensor):
    N, K = w.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    q = torch.empty((N, K), device=w.device, dtype=torch.int8)
    sc = torch.empty((N, K // 128), device=w.device, dtype=torch.float32)
    chunk = 16384
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wg = w[i:j].float().view(j - i, K // 128, 128)
        s_ = wg.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
        q[i:j] = (wg / s_.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(j - i, K)
        sc[i:j] = s_
    return q, sc


@triton.jit
def _w8a8_g128_gemm_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_sam, stride_sak,
    stride_bn, stride_bk,
    stride_sbn, stride_sbk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False,
    EVEN_MN: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
    if EVEN_MN:
        a_p = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_p = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
        sa_p = sa_ptr + offs_m * stride_sam
        sb_p = sb_ptr + offs_n * stride_sbn
        for _ in range(0, n_k):
            a = tl.load(a_p)
            b = tl.load(b_p)
            sa = tl.load(sa_p)
            sb = tl.load(sb_p)
            p = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
            acc += p * (sa[:, None] * sb[None, :])
            a_p += BK * stride_ak
            b_p += BK * stride_bk
            sa_p += stride_sak
            sb_p += stride_sbk
        c_offs = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if ADD_RES:
            res = tl.load(c_ptr + c_offs).to(tl.float32)
            acc = acc.to(tl.bfloat16).to(tl.float32) + res
        tl.store(c_ptr + c_offs, acc.to(tl.bfloat16))
    else:
        mask_m = offs_m < M
        mask_n = offs_n < N
        for kg in range(0, n_k):
            k_offs = kg * BK + offs_k
            a = tl.load(a_ptr + offs_m[:, None] * stride_am + k_offs[None, :] * stride_ak, mask=mask_m[:, None], other=0)
            b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k_offs[:, None] * stride_bk, mask=mask_n[None, :], other=0)
            sa = tl.load(sa_ptr + offs_m * stride_sam + kg * stride_sak, mask=mask_m, other=0.0)
            sb = tl.load(sb_ptr + offs_n * stride_sbn + kg * stride_sbk, mask=mask_n, other=0.0)
            p = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
            acc += p * (sa[:, None] * sb[None, :])
        c_offs = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        c_mask = mask_m[:, None] & mask_n[None, :]
        if ADD_RES:
            res = tl.load(c_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            acc = acc.to(tl.bfloat16).to(tl.float32) + res
        tl.store(c_ptr + c_offs, acc.to(tl.bfloat16), mask=c_mask)


def w8a8_g128_gemm(
    a_q: torch.Tensor,
    a_sc: torch.Tensor,
    b_q: torch.Tensor,
    b_sc: torch.Tensor,
    out: torch.Tensor,
    add_res: bool = False,
) -> torch.Tensor:
    M, K = a_q.shape
    N = b_q.shape[0]
    if N > 65536 and M <= 128:
        BM, BN, nw, ns = 64, 32, 4, 3
    elif M <= 64:
        if N >= 4096 and K == 1024:
            BM, BN, nw, ns = 64, 64, 4, 3
        else:
            BM, BN, nw, ns = 32, 32, 2, 3
    elif N >= 4096 and K == 1024:
        BM, BN, nw, ns = 64, 128, 4, 3
    else:
        BM, BN, nw, ns = (128, 64, 4, 3) if K <= 2048 else (64, 128, 4, 3)
    even_mn = (M % BM == 0) and (N % BN == 0)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _w8a8_g128_gemm_kernel[grid](
        a_q, a_sc, b_q, b_sc, out,
        M, N, K,
        a_q.stride(0), a_q.stride(1),
        a_sc.stride(0), a_sc.stride(1),
        b_q.stride(0), b_q.stride(1),
        b_sc.stride(0), b_sc.stride(1),
        out.stride(0), out.stride(1),
        BM=BM, BN=BN, BK=128,
        ADD_RES=add_res, EVEN_MN=even_mn,
        num_warps=nw, num_stages=ns,
    )
    return out


@triton.jit
def _w8a8_i8_row_gemm_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False,
    EVEN_MN: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_grp = GROUP_M * num_n
    gid = pid // num_grp
    first_m = gid * GROUP_M
    gsz = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsz)
    pid_n = (pid % num_grp) // gsz

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    n_k = K // BK
    if EVEN_MN:
        a_p = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_p = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
        for _ in range(0, n_k):
            a = tl.load(a_p)
            b = tl.load(b_p)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
            a_p += BK * stride_ak
            b_p += BK * stride_bk
        sa = tl.load(sa_ptr + offs_m)
        sb = tl.load(sb_ptr + offs_n)
        out = acc.to(tl.float32) * (sa[:, None] * sb[None, :])
        co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if ADD_RES:
            out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co).to(tl.float32)
        tl.store(c_ptr + co, out.to(tl.bfloat16))
    else:
        mm = offs_m < M
        mn = offs_n < N
        for kg in range(0, n_k):
            k = kg * BK + offs_k
            a = tl.load(a_ptr + offs_m[:, None] * stride_am + k[None, :] * stride_ak, mask=mm[:, None], other=0)
            b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k[:, None] * stride_bk, mask=mn[None, :], other=0)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
        sa = tl.load(sa_ptr + offs_m, mask=mm, other=0.0)
        sb = tl.load(sb_ptr + offs_n, mask=mn, other=0.0)
        out = acc.to(tl.float32) * (sa[:, None] * sb[None, :])
        co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        cm = mm[:, None] & mn[None, :]
        if ADD_RES:
            out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co, mask=cm, other=0.0).to(tl.float32)
        tl.store(c_ptr + co, out.to(tl.bfloat16), mask=cm)


def w8a8_i8_row_gemm(
    a_q: torch.Tensor,
    a_sc: torch.Tensor,
    b_q: torch.Tensor,
    b_sc: torch.Tensor,
    out: torch.Tensor,
    add_res: bool = False,
) -> torch.Tensor:
    M, K = a_q.shape
    N = b_q.shape[0]
    if M <= 64:
        BM, BN, nw, ns = 32, 64, 4, 3
    elif 1024 <= M <= 8192 and N >= 128 and (M % 128 == 0) and (N % 128 == 0) and (K % 128 == 0):
        BM, BN, nw, ns = 128, 128, 8, 3
    elif N >= 5120:
        BM, BN, nw, ns = 64, 128, 4, 3
    elif M >= 8192 and N >= 2048:
        BM, BN, nw, ns = 128, 128, 8, 3
    else:
        BM, BN, nw, ns = 128, 64, 4, 3
    even_mn = (M % BM == 0) and (N % BN == 0)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _w8a8_i8_row_gemm_kernel[grid](
        a_q, a_sc, b_q, b_sc, out,
        M, N, K,
        a_q.stride(0), a_q.stride(1),
        b_q.stride(0), b_q.stride(1),
        out.stride(0), out.stride(1),
        BM=BM, BN=BN, BK=128,
        ADD_RES=add_res, EVEN_MN=even_mn,
        num_warps=nw, num_stages=ns,
    )
    return out


@triton.jit
def _w8a8_g128_mlp_swiglu_h128_q8_kernel(
    a_ptr, sa_ptr,
    wg_ptr, sg_ptr,
    wu_ptr, su_ptr,
    hsign_ptr,
    oq_ptr, os_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_sam, stride_sak,
    stride_wn, stride_wk,
    stride_swn, stride_swk,
    stride_oqm, stride_oqn,
    stride_osm, stride_osn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
    for kg in range(0, n_k):
        k_offs = kg * BK + offs_k
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + k_offs[None, :] * stride_ak, mask=mask_m[:, None], other=0)
        sa = tl.load(sa_ptr + offs_m * stride_sam + kg * stride_sak, mask=mask_m, other=0.0)
        bg = tl.load(wg_ptr + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk, mask=mask_n[None, :], other=0)
        sg = tl.load(sg_ptr + offs_n * stride_swn + kg * stride_swk, mask=mask_n, other=0.0)
        acc_g += tl.dot(a, bg, out_dtype=tl.int32).to(tl.float32) * (sa[:, None] * sg[None, :])
        bu = tl.load(wu_ptr + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk, mask=mask_n[None, :], other=0)
        su = tl.load(su_ptr + offs_n * stride_swn + kg * stride_swk, mask=mask_n, other=0.0)
        acc_u += tl.dot(a, bu, out_dtype=tl.int32).to(tl.float32) * (sa[:, None] * su[None, :])

    val = acc_g * tl.sigmoid(acc_g) * acc_u
    val_bf = tl.where(mask_n[None, :], val, 0.0).to(tl.bfloat16)
    h_idx = tl.arange(0, BN)
    h_sign = tl.load(hsign_ptr + h_idx[:, None] * BN + h_idx[None, :])
    val_rot = tl.dot(val_bf, h_sign, out_dtype=tl.float32)

    amax = tl.maximum(tl.max(tl.abs(val_rot), axis=1), 1e-12)
    sc = amax * (0.08838834764831845 / 127.0)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(val_rot * (127.0 / amax)[:, None]), -127.0, 127.0).to(tl.int8)
    tl.store(oq_ptr + offs_m[:, None] * stride_oqm + offs_n[None, :] * stride_oqn, q, mask=mask_m[:, None] & mask_n[None, :])
    tl.store(os_ptr + offs_m * stride_osm + pid_n * stride_osn, sc, mask=mask_m)


def w8a8_g128_mlp_swiglu_h128_q8(
    a_q: torch.Tensor, a_sc: torch.Tensor,
    wg_q: torch.Tensor, wg_sc: torch.Tensor,
    wu_q: torch.Tensor, wu_sc: torch.Tensor,
    h_sign_bf: torch.Tensor,
    out_q: torch.Tensor, out_sc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = a_q.shape
    N = wg_q.shape[0]
    if M <= 64:
        BM, BN, nw, ns = 64, 128, 8, 2
    elif M <= 8192:
        BM, BN, nw, ns = 64, 128, 8, 3
    else:
        BM, BN, nw, ns = 64, 128, 8, 2
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _w8a8_g128_mlp_swiglu_h128_q8_kernel[grid](
        a_q, a_sc, wg_q, wg_sc, wu_q, wu_sc, h_sign_bf, out_q, out_sc,
        M, N, K,
        a_q.stride(0), a_q.stride(1),
        a_sc.stride(0), a_sc.stride(1),
        wg_q.stride(0), wg_q.stride(1),
        wg_sc.stride(0), wg_sc.stride(1),
        out_q.stride(0), out_q.stride(1),
        out_sc.stride(0), out_sc.stride(1),
        BM=BM, BN=BN, BK=128,
        num_warps=nw, num_stages=ns,
    )
    return out_q, out_sc


@triton.jit
def _w8a8_i8_row_mlp_swiglu_h128_q8_kernel(
    a_ptr, sa_ptr,
    wg_ptr, sg_ptr,
    wu_ptr, su_ptr,
    hsign_ptr,
    oq_ptr, os_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_oqm, stride_oqn,
    stride_osm, stride_osn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_MN: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_grp = GROUP_M * num_n
    gid = pid // num_grp
    first_m = gid * GROUP_M
    gsz = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsz)
    pid_n = (pid % num_grp) // gsz

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc_g = tl.zeros((BM, BN), dtype=tl.int32)
    acc_u = tl.zeros((BM, BN), dtype=tl.int32)
    n_k = K // BK
    if EVEN_MN:
        a_p = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        wg_p = wg_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk
        wu_p = wu_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk
        for _ in range(0, n_k):
            a = tl.load(a_p)
            acc_g = tl.dot(a, tl.load(wg_p), acc=acc_g, out_dtype=tl.int32)
            acc_u = tl.dot(a, tl.load(wu_p), acc=acc_u, out_dtype=tl.int32)
            a_p += BK * stride_ak
            wg_p += BK * stride_wk
            wu_p += BK * stride_wk
        sa = tl.load(sa_ptr + offs_m)
        sg = tl.load(sg_ptr + offs_n)
        su = tl.load(su_ptr + offs_n)
        g = acc_g.to(tl.float32) * (sa[:, None] * sg[None, :])
        u = acc_u.to(tl.float32) * (sa[:, None] * su[None, :])
        val_bf = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
        hi = tl.arange(0, BN)
        hs = tl.load(hsign_ptr + hi[:, None] * BN + hi[None, :])
        vr = tl.dot(val_bf, hs, out_dtype=tl.float32)
        amax = tl.maximum(tl.max(tl.abs(vr), axis=1), 1e-12)
        sc = amax * (0.08838834764831845 / 127.0)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(vr * (127.0 / amax)[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(oq_ptr + offs_m[:, None] * stride_oqm + offs_n[None, :] * stride_oqn, q)
        tl.store(os_ptr + offs_m * stride_osm + pid_n * stride_osn, sc)
    else:
        mm = offs_m < M
        mn = offs_n < N
        for kg in range(0, n_k):
            k = kg * BK + offs_k
            a = tl.load(a_ptr + offs_m[:, None] * stride_am + k[None, :] * stride_ak, mask=mm[:, None], other=0)
            acc_g = tl.dot(a, tl.load(wg_ptr + offs_n[None, :] * stride_wn + k[:, None] * stride_wk, mask=mn[None, :], other=0), acc=acc_g, out_dtype=tl.int32)
            acc_u = tl.dot(a, tl.load(wu_ptr + offs_n[None, :] * stride_wn + k[:, None] * stride_wk, mask=mn[None, :], other=0), acc=acc_u, out_dtype=tl.int32)
        sa = tl.load(sa_ptr + offs_m, mask=mm, other=0.0)
        sg = tl.load(sg_ptr + offs_n, mask=mn, other=0.0)
        su = tl.load(su_ptr + offs_n, mask=mn, other=0.0)
        g = acc_g.to(tl.float32) * (sa[:, None] * sg[None, :])
        u = acc_u.to(tl.float32) * (sa[:, None] * su[None, :])
        val_bf = tl.where(mn[None, :], g * tl.sigmoid(g) * u, 0.0).to(tl.bfloat16)
        hi = tl.arange(0, BN)
        hs = tl.load(hsign_ptr + hi[:, None] * BN + hi[None, :])
        vr = tl.dot(val_bf, hs, out_dtype=tl.float32)
        amax = tl.maximum(tl.max(tl.abs(vr), axis=1), 1e-12)
        sc = amax * (0.08838834764831845 / 127.0)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(vr * (127.0 / amax)[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(oq_ptr + offs_m[:, None] * stride_oqm + offs_n[None, :] * stride_oqn, q, mask=mm[:, None] & mn[None, :])
        tl.store(os_ptr + offs_m * stride_osm + pid_n * stride_osn, sc, mask=mm)


def w8a8_i8_row_mlp_swiglu_h128_q8(
    a_q: torch.Tensor, a_sc: torch.Tensor,
    wg_q: torch.Tensor, wg_sc: torch.Tensor,
    wu_q: torch.Tensor, wu_sc: torch.Tensor,
    h_sign_bf: torch.Tensor,
    out_q: torch.Tensor, out_sc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = a_q.shape
    N = wg_q.shape[0]
    BM, BN, nw, ns = 64, 128, 8, 3
    even_mn = (M % BM == 0) and (N % BN == 0)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    try:
        _w8a8_i8_row_mlp_swiglu_h128_q8_kernel[grid](
            a_q, a_sc, wg_q, wg_sc, wu_q, wu_sc, h_sign_bf, out_q, out_sc,
            M, N, K,
            a_q.stride(0), a_q.stride(1),
            wg_q.stride(0), wg_q.stride(1),
            out_q.stride(0), out_q.stride(1),
            out_sc.stride(0), out_sc.stride(1),
            BM=BM, BN=BN, BK=128, EVEN_MN=even_mn,
            num_warps=nw, num_stages=ns,
        )
    except triton.runtime.errors.OutOfResources:
        _w8a8_i8_row_mlp_swiglu_h128_q8_kernel[grid](
            a_q, a_sc, wg_q, wg_sc, wu_q, wu_sc, h_sign_bf, out_q, out_sc,
            M, N, K,
            a_q.stride(0), a_q.stride(1),
            wg_q.stride(0), wg_q.stride(1),
            out_q.stride(0), out_q.stride(1),
            out_sc.stride(0), out_sc.stride(1),
            BM=BM, BN=BN, BK=128, EVEN_MN=even_mn,
            num_warps=nw, num_stages=2,
        )
    return out_q, out_sc


@triton.jit
def _w8a16_g128_gemm_kernel(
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
        w = tl.load(w_ptr + offs_n[None, :] * stride_wn + k_offs[:, None] * stride_wk, mask=mask_n[None, :], other=0)
        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0)
        w_bf = (w.to(tl.float32) * ws[None, :]).to(tl.bfloat16)
        acc += tl.dot(x, w_bf, out_dtype=tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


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
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0, eviction_policy="evict_first")
        w_bf = (w.to(tl.float32) * ws[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w_bf), out_dtype=tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def w8a16_g128_gemm(x: torch.Tensor, w_q: torch.Tensor, w_sc: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = w_q.shape[0]
    if 16 < M <= 32 and (K % 128 == 0):
        BM, BN, nw, ns = (32, 16, 2, 3) if N <= 1024 else (32, 64, 4, 3)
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
    _w8a16_g128_gemm_kernel[grid](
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
