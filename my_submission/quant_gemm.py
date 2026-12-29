"""Stage 4B Triton W8A8 group-128 INT8 Tensor Core GEMM (zero int32 HBM writes)."""
import torch
import triton
import triton.language as tl


def quantize_weight_i8_g128(w: torch.Tensor):
    """Symmetric per-group-128 INT8 quantization (non-mutating, chunked for low peak VRAM)."""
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

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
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
    """Compute out [M, N] bf16 = (out if add_res else 0) + dequant(a_q, a_sc) @ dequant(b_q, b_sc)^T."""
    M, K = a_q.shape
    N = b_q.shape[0]
    if N > 65536 and M <= 128:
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
        BM, BN, nw, ns = (128, 64, 4, 3) if K <= 2048 else (64, 128, 4, 3)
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
        ADD_RES=add_res,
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

    # Exact +-1 Hadamard matmul on BF16 Tensor Cores (1/sqrt(128) folded into row scale!).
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
    """Fused gate+up W8A8 g128 GEMM + SwiGLU + H_128 + INT8 g128 quant (zero [M,7168] HBM write)."""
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
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0)
        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0)
        w_bf = (w.to(tl.float32) * ws[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w_bf), out_dtype=tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def w8a16_g128_gemm(x: torch.Tensor, w_q: torch.Tensor, w_sc: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Compute out [M, N] bf16 = x @ dequant(w_q, w_sc)^T using BF16 Tensor Cores (CUDA-Graph safe)."""
    M, K = x.shape
    N = w_q.shape[0]
    if 16 < M <= 32 and (K % 128 == 0):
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
