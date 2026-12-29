"""Build Stage 39 isolated variants from experiments/.build/s38_cloud/s38_base.

Exclusive output directory: experiments/.build/s39_cloud/
Never modifies experiments/.build/s38_cloud/, experiments/fp16_mma_win32_s33.cu,
my_submission/, official files, or any prior stage files.

Variants:
  - s39_base  : exact copy of Stage 38 s38_base (Stage 37 combined, 17 .py/.cu files)
  - s39_pre   : proven Stage 38 gdn_prefill.py (from s38_gdn, old gdn_decode.cu kept)
                + Stage 39 gdn_fused_epilogue.py split-V scheduling for B8/multi-head
                backbone prefills on L40S (contiguous sibling value CTAs on program_id(0),
                BV=32/BT=32/ns=2 for B*H*4>=num_sms*2, BV=16/BT=64/ns=2 for B*H*4<num_sms,
                mask-free EVEN_T / EVEN_T_EP fast paths, arbitrary/odd-T masked fallback,
                full D=128 RMSNorm + H_128 + INT8 g128 quantization preserved)
  - s39_gate  : proven Stage 38 gdn_prefill.py (old gdn_decode.cu kept)
                + B>=64 decode GDN QKVZ INT8 GEMM fused with 32-output BF16 ba projection
                as extra Triton program(s) reading original rotated norm_buf BF16 and
                w_ba BF16 (FP32 accumulate -> BF16, zero extra quantization, same layouts
                and strides, separate torch.mm removed on this path, shape/dtype guards)
  - s39_state : proven Stage 38 gdn_prefill.py (old gdn_decode.cu kept)
                + Win16 accuracy recovery via FP16 batched S0 state writeback (adapts
                prior Stage 33 fp16_mma_win32_s33.cu to GDN_WIN_W=16, PAD_K=24, single
                m16n8k16 K-step, 20.1 KB smem; zero FP12 pack/unpack ALU; same total VRAM
                as old Win32 FP12; preserves all prefill/decode/graph steps)
  - s39_comb  : proven Stage 38 gdn_prefill.py (old gdn_decode.cu kept)
                + s39_pre + s39_gate + s39_state (all disjoint patches)
"""
import difflib
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # ada-lab
SRC_DIR = ROOT / "experiments" / ".build" / "s38_cloud" / "s38_base"
GDN_PREFILL_SRC = ROOT / "experiments" / ".build" / "s38_cloud" / "s38_gdn" / "gdn_prefill.py"
FP16_MMA_SRC = ROOT / "experiments" / "fp16_mma_win32_s33.cu"
OUT_ROOT = ROOT / "experiments" / ".build" / "s39_cloud"

SPECS = {
    "s39_base": {"s38_prefill": False, "pre": False, "gate": False, "state": False},
    "s39_pre": {"s38_prefill": True, "pre": True, "gate": False, "state": False},
    "s39_gate": {"s38_prefill": True, "pre": False, "gate": True, "state": False},
    "s39_state": {"s38_prefill": True, "pre": False, "gate": False, "state": True},
    "s39_comb": {"s38_prefill": True, "pre": True, "gate": True, "state": True},
}

# ---------------------------------------------------------------------------
# s39_pre: gdn_fused_epilogue.py split-V sibling-CTA path + full D=128 epilogue
# ---------------------------------------------------------------------------
SPLITV_KERNELS = '''

@triton.jit
def _gdn_scan_splitv_gated_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    packed_ptr, norm_w_ptr,
    o_g_ptr, ss_ptr, S_out_ptr,
    T, NT,
    stride_qkv_b, stride_qkv_t,
    stride_pk_b, stride_pk_t,
    z_off: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
    NV: tl.constexpr,
    EVEN_T: tl.constexpr = False,
):
    """Stage 39 split-V scan with contiguous sibling value CTAs on program_id(0).

    Computes partial sum-of-squares ss_part[bh, v_tile, t] (FP32) over each BV slice
    and pre-gated o_g = o_bf16 * w * silu(z) (BF16) so the companion epilogue performs
    exact full-D=128 RMSNorm + H_128 + INT8 g128 quantization without re-reading z/w.
    """
    v_tile = tl.program_id(0)
    bh = tl.program_id(1)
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
    z_base = b * stride_pk_b + z_off + h * D + offs_v[None, :]
    og_base = bh * (T * D) + offs_v[None, :]
    ss_base = (bh * NV + v_tile) * T

    w_norm = tl.load(norm_w_ptr + offs_v)
    S = tl.zeros([D, BV], dtype=tl.float32)

    for cid_t in range(0, NT):
        cid = bh * NT + cid_t
        offs_t = cid_t * BT + t_idx
        mask_t = offs_t < T
        row_t = offs_t[:, None] * stride_qkv_t
        row_pk = offs_t[:, None] * stride_pk_t

        gc = tl.load(gc_ptr + cid * BT + t_idx)
        beta = tl.load(beta_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])

        e_gc = tl.math.exp2(gc)
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)
        beta_bf = beta.to(tl.bfloat16)
        e_gc_bf = e_gc.to(tl.bfloat16)

        if EVEN_T:
            kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :]).to(tl.float32)
        else:
            kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)

        S_bf = S.to(tl.bfloat16)
        if EVEN_T:
            v = tl.load(qkv_ptr + v_base + row_t)
        else:
            v = tl.load(qkv_ptr + v_base + row_t, mask=mask_t[:, None], other=0.0)
        u = tl.dot(M, v * beta_bf[:, None], out_dtype=tl.float32)
        vn_bf = (u - tl.dot(w, S_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        if EVEN_T:
            qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :]).to(tl.float32)
        else:
            qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)

        qk = tl.dot(q_bf, tl.trans(k_bf), out_dtype=tl.float32)
        diff = tl.where(lower, gc[:, None] - gc[None, :], -float("inf"))
        attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)
        qd = q_bf * e_gc_bf[:, None]

        o_c = tl.dot(qd, S_bf, out_dtype=tl.float32)
        o_f = tl.dot(attn, vn_bf, acc=o_c, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)

        kd = k_bf * e_kd.to(tl.bfloat16)[:, None]
        S = tl.dot(tl.trans(kd), vn_bf, acc=S * cd, out_dtype=tl.float32)

        ss_part = tl.sum(o_f * o_f, axis=1)
        if EVEN_T:
            z = tl.load(packed_ptr + z_base + row_pk).to(tl.float32)
        else:
            z = tl.load(packed_ptr + z_base + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
        o_g = (o_f * (w_norm[None, :] * (z * tl.sigmoid(z)))).to(tl.bfloat16)

        if EVEN_T:
            tl.store(o_g_ptr + og_base + offs_t[:, None] * D, o_g)
            tl.store(ss_ptr + ss_base + offs_t, ss_part)
        else:
            tl.store(o_g_ptr + og_base + offs_t[:, None] * D, o_g, mask=mask_t[:, None])
            tl.store(ss_ptr + ss_base + offs_t, ss_part, mask=mask_t)

    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v[None, :], S.to(S_out_ptr.dtype.element_ty))


@triton.jit
def _splitv_epilogue_h128_q8_kernel(
    o_g_ptr, ss_ptr, h64_ptr,
    oq_ptr, osc_ptr,
    T,
    stride_oq_b, stride_oq_t,
    stride_os_b, stride_os_t,
    eps,
    H: tl.constexpr, D: tl.constexpr, BT_EP: tl.constexpr,
    NV: tl.constexpr,
    EVEN_T_EP: tl.constexpr = False,
):
    """Full-D=128 RMSNorm reduction + H_128 rotation + INT8 g128 quantization epilogue."""
    cid_t = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    INV_SQRT_D: tl.constexpr = 0.08838834764831845

    t_idx = tl.arange(0, BT_EP)
    offs_t = cid_t * BT_EP + t_idx
    mask_t = offs_t < T
    offs_nv = tl.arange(0, NV)
    offs_v0 = tl.arange(0, 64)
    offs_v1 = 64 + tl.arange(0, 64)

    ss_ptrs = ss_ptr + (bh * NV + offs_nv[:, None]) * T + offs_t[None, :]
    og0_ptrs = o_g_ptr + bh * (T * D) + offs_t[:, None] * D + offs_v0[None, :]
    og1_ptrs = o_g_ptr + bh * (T * D) + offs_t[:, None] * D + offs_v1[None, :]
    if EVEN_T_EP:
        ss_tile = tl.load(ss_ptrs, eviction_policy="evict_first")
        og0 = tl.load(og0_ptrs, eviction_policy="evict_first")
        og1 = tl.load(og1_ptrs, eviction_policy="evict_first")
    else:
        ss_tile = tl.load(ss_ptrs, mask=mask_t[None, :], other=0.0, eviction_policy="evict_first")
        og0 = tl.load(og0_ptrs, mask=mask_t[:, None], other=0.0, eviction_policy="evict_first")
        og1 = tl.load(og1_ptrs, mask=mask_t[:, None], other=0.0, eviction_policy="evict_first")

    ss = tl.sum(ss_tile, axis=0)
    inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)

    y0 = (og0.to(tl.float32) * inv_rms[:, None]).to(tl.bfloat16)
    y1 = (og1.to(tl.float32) * inv_rms[:, None]).to(tl.bfloat16)
    h64 = tl.load(h64_ptr + offs_v0[:, None] * 64 + offs_v0[None, :])
    t0 = tl.dot(y0, h64, out_dtype=tl.float32)
    t1 = tl.dot(y1, h64, out_dtype=tl.float32)
    r0 = t0 + t1
    r1 = t0 - t1

    amax = tl.maximum(tl.max(tl.maximum(tl.abs(r0), tl.abs(r1)), axis=1), 1e-12)
    sc = amax * (INV_SQRT_D / 127.0)
    inv_sc = (127.0 / amax)[:, None]
    q0 = tl.clamp(tl.extra.cuda.libdevice.rint(r0 * inv_sc), -127.0, 127.0).to(tl.int8)
    q1 = tl.clamp(tl.extra.cuda.libdevice.rint(r1 * inv_sc), -127.0, 127.0).to(tl.int8)

    oq0_ptrs = oq_ptr + b * stride_oq_b + h * D + offs_v0[None, :] + offs_t[:, None] * stride_oq_t
    oq1_ptrs = oq_ptr + b * stride_oq_b + h * D + offs_v1[None, :] + offs_t[:, None] * stride_oq_t
    os_ptrs = osc_ptr + b * stride_os_b + h + offs_t * stride_os_t
    if EVEN_T_EP:
        tl.store(oq0_ptrs, q0)
        tl.store(oq1_ptrs, q1)
        tl.store(os_ptrs, sc)
    else:
        tl.store(oq0_ptrs, q0, mask=mask_t[:, None])
        tl.store(oq1_ptrs, q1, mask=mask_t[:, None])
        tl.store(os_ptrs, sc, mask=mask_t)
'''

OLD_FE_ANCHOR = "\n_L2_MB_CACHE = {}\n"
OLD_FE_FALLBACK = (
    "    if B * H <= num_sms:\n"
    "        BT, kkt_nw, scan_nw, scan_ns = 32, 2, 8, 3\n"
    "    else:\n"
    "        BT, kkt_nw, scan_nw, scan_ns = 16, 1, 4, 2\n"
)
NEW_FE_SPLITV = (
    "    # Stage 39: split-V sibling-CTA scheduling on the active non-FLA/non-SplitT path\n"
    "    # (covers backbone 8x512, 8x4096, 4x2048, 64x512 on L40S/L4 while keeping B*T<=32768).\n"
    "    if num_sms >= 48 and T >= 512 and (B * T <= 32768):\n"
    "        if B * H * 4 < num_sms:\n"
    "            bv, BT, scan_ns = 16, 64, 2\n"
    "        elif T >= 512 and (B * H * 4 >= num_sms * 2):\n"
    "            bv, BT, scan_ns = 32, 32, 2\n"
    "        elif B * H * 2 < num_sms:\n"
    "            bv, BT, scan_ns = 32, 64, 1\n"
    "        else:\n"
    "            bv, BT, scan_ns = 32, 32, 2\n"
    "        nv = D // bv\n"
    "        NT = triton.cdiv(T, BT)\n"
    "        n_chunks = B * H * NT\n"
    "        A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)\n"
    "        gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)\n"
    "        beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)\n"
    "        _gdn_kkt_kernel[(NT, B * H)](\n"
    "            qkv, a, b, A_log, dt_bias, A, gc, beta, T, NT,\n"
    "            qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),\n"
    "            H=H, D=D, BT=BT, num_warps=2, num_stages=2,\n"
    "        )\n"
    "        if BT == 64:\n"
    "            err = _solve_lib.solve_tril_64_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())\n"
    "        else:\n"
    "            err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())\n"
    "        if err != 0:\n"
    "            raise RuntimeError(f\"solve_tril_{BT}_bf16_launch failed with CUDA error {err}\")\n"
    "        o_g = torch.empty((B * H, T, D), device=qkv.device, dtype=torch.bfloat16)\n"
    "        ss_part = torch.empty((B * H, nv, T), device=qkv.device, dtype=torch.float32)\n"
    "        even_t = (T % BT == 0)\n"
    "        scan_grid = (nv, B * H)\n"
    "        if scan_ns > 1:\n"
    "            try:\n"
    "                _gdn_scan_splitv_gated_kernel[scan_grid](\n"
    "                    qkv, A, gc, beta, gdn_packed, norm_w, o_g, ss_part, S_out,\n"
    "                    T, NT, qkv.stride(0), qkv.stride(1),\n"
    "                    T * pk_stride_t, pk_stride_t,\n"
    "                    z_off=z_off, H=H, D=D, BT=BT, BV=bv, NV=nv, EVEN_T=even_t,\n"
    "                    num_warps=4, num_stages=scan_ns,\n"
    "                )\n"
    "            except triton.runtime.errors.OutOfResources:\n"
    "                _gdn_scan_splitv_gated_kernel[scan_grid](\n"
    "                    qkv, A, gc, beta, gdn_packed, norm_w, o_g, ss_part, S_out,\n"
    "                    T, NT, qkv.stride(0), qkv.stride(1),\n"
    "                    T * pk_stride_t, pk_stride_t,\n"
    "                    z_off=z_off, H=H, D=D, BT=BT, BV=bv, NV=nv, EVEN_T=even_t,\n"
    "                    num_warps=4, num_stages=1,\n"
    "                )\n"
    "        else:\n"
    "            _gdn_scan_splitv_gated_kernel[scan_grid](\n"
    "                qkv, A, gc, beta, gdn_packed, norm_w, o_g, ss_part, S_out,\n"
    "                T, NT, qkv.stride(0), qkv.stride(1),\n"
    "                T * pk_stride_t, pk_stride_t,\n"
    "                z_off=z_off, H=H, D=D, BT=BT, BV=bv, NV=nv, EVEN_T=even_t,\n"
    "                num_warps=4, num_stages=scan_ns,\n"
    "            )\n"
    "        bt_ep = 64\n"
    "        nt_ep = triton.cdiv(T, bt_ep)\n"
    "        even_t_ep = (T % bt_ep == 0)\n"
    "        _splitv_epilogue_h128_q8_kernel[(nt_ep, B * H)](\n"
    "            o_g, ss_part, h64_sign_bf, out_q, out_sc,\n"
    "            T, T * oq_stride_t, oq_stride_t, T * os_stride_t, os_stride_t,\n"
    "            eps, H=H, D=D, BT_EP=bt_ep, NV=nv, EVEN_T_EP=even_t_ep,\n"
    "            num_warps=8, num_stages=1,\n"
    "        )\n"
    "        return\n"
    "\n"
    "    if B * H <= num_sms:\n"
    "        BT, kkt_nw, scan_nw, scan_ns = 32, 2, 8, 3\n"
    "    else:\n"
    "        BT, kkt_nw, scan_nw, scan_ns = 16, 1, 4, 2\n"
)

# ---------------------------------------------------------------------------
# s39_gate: fused B>=64 decode QKVZ INT8 GEMM + 32-output BF16 ba projection
# ---------------------------------------------------------------------------
FUSED_QKVZ_BA_CODE = '''

@triton.jit
def _w8a8_g128_qkvz_ba_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    bx_ptr, wba_ptr, ba_out_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_sam, stride_sak,
    stride_bn, stride_bk,
    stride_sbn, stride_sbk,
    stride_cm, stride_cn,
    stride_bxm, stride_bxk,
    stride_wban, stride_wbak,
    stride_bom, stride_bon,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    BA_N: tl.constexpr = 32,
    EVEN_MN: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
):
    """Stage 39: fuse B>=64 decode GDN QKVZ W8A8 g128 GEMM with 32-output BF16 ba proj.

    Programs 0..num_pid_m-1 compute ba = norm_buf @ w_ba.T (original rotated BF16 inputs,
    FP32 accumulate, BF16 store, zero extra quantization). Remaining programs execute the
    exact same tiled W8A8 g128 QKVZ GEMM in parallel on idle SMs.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    offs_k = tl.arange(0, BK)
    n_k = K // BK
    if pid < num_pid_m:
        offs_m = pid * BM + tl.arange(0, BM)
        offs_nb = tl.arange(0, BA_N)
        acc_ba = tl.zeros((BM, BA_N), dtype=tl.float32)
        if EVEN_MN:
            bx_p = bx_ptr + offs_m[:, None] * stride_bxm + offs_k[None, :] * stride_bxk
            wba_p = wba_ptr + offs_nb[:, None] * stride_wban + offs_k[None, :] * stride_wbak
            for _ in range(0, n_k):
                x = tl.load(bx_p)
                wb = tl.load(wba_p)
                acc_ba = tl.dot(x, tl.trans(wb), acc=acc_ba, out_dtype=tl.float32)
                bx_p += BK * stride_bxk
                wba_p += BK * stride_wbak
            bo = offs_m[:, None] * stride_bom + offs_nb[None, :] * stride_bon
            tl.store(ba_out_ptr + bo, acc_ba.to(tl.bfloat16))
        else:
            mask_m = offs_m < M
            for kg in range(0, n_k):
                k_offs = kg * BK + offs_k
                x = tl.load(
                    bx_ptr + offs_m[:, None] * stride_bxm + k_offs[None, :] * stride_bxk,
                    mask=mask_m[:, None], other=0.0,
                )
                wb = tl.load(wba_ptr + offs_nb[:, None] * stride_wban + k_offs[None, :] * stride_wbak)
                acc_ba = tl.dot(x, tl.trans(wb), acc=acc_ba, out_dtype=tl.float32)
            bo = offs_m[:, None] * stride_bom + offs_nb[None, :] * stride_bon
            tl.store(ba_out_ptr + bo, acc_ba.to(tl.bfloat16), mask=mask_m[:, None])
    else:
        qkvz_pid = pid - num_pid_m
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = qkvz_pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (qkvz_pid % group_size_m)
        pid_n = (qkvz_pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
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
            tl.store(c_ptr + c_offs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def w8a8_g128_qkvz_ba_gemm(
    a_q: torch.Tensor,
    a_sc: torch.Tensor,
    b_q: torch.Tensor,
    b_sc: torch.Tensor,
    out: torch.Tensor,
    ba_x: torch.Tensor,
    w_ba: torch.Tensor,
    ba_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        a_q.ndim != 2
        or b_q.ndim != 2
        or a_q.dtype != torch.int8
        or b_q.dtype != torch.int8
        or a_sc.dtype != torch.float32
        or b_sc.dtype != torch.float32
        or out.dtype != torch.bfloat16
        or ba_x.dtype != torch.bfloat16
        or w_ba.dtype != torch.bfloat16
        or ba_out.dtype != torch.bfloat16
        or not a_q.is_cuda
        or not (b_q.device == a_q.device == a_sc.device == b_sc.device == out.device == ba_x.device == w_ba.device == ba_out.device)
    ):
        w8a8_g128_gemm(a_q, a_sc, b_q, b_sc, out, add_res=False)
        torch.mm(ba_x, w_ba.t(), out=ba_out)
        return out, ba_out
    M, K = a_q.shape
    N = b_q.shape[0]
    if (
        M < 64
        or N < 128
        or K < 128
        or (N % 128 != 0)
        or (K % 128 != 0)
        or b_q.shape[1] != K
        or a_sc.shape != (M, K // 128)
        or b_sc.shape != (N, K // 128)
        or out.shape != (M, N)
        or ba_x.shape != (M, K)
        or w_ba.shape != (32, K)
        or ba_out.shape != (M, 32)
    ):
        w8a8_g128_gemm(a_q, a_sc, b_q, b_sc, out, add_res=False)
        torch.mm(ba_x, w_ba.t(), out=ba_out)
        return out, ba_out
    BM, BN, nw, ns = 64, 128, 4, 3
    even_mn = (M % BM == 0) and (N % BN == 0)
    num_pid_m = triton.cdiv(M, BM)
    grid = (num_pid_m * (triton.cdiv(N, BN) + 1),)
    try:
        _w8a8_g128_qkvz_ba_kernel[grid](
            a_q, a_sc, b_q, b_sc, out,
            ba_x, w_ba, ba_out,
            M, N, K,
            a_q.stride(0), a_q.stride(1),
            a_sc.stride(0), a_sc.stride(1),
            b_q.stride(0), b_q.stride(1),
            b_sc.stride(0), b_sc.stride(1),
            out.stride(0), out.stride(1),
            ba_x.stride(0), ba_x.stride(1),
            w_ba.stride(0), w_ba.stride(1),
            ba_out.stride(0), ba_out.stride(1),
            BM=BM, BN=BN, BK=128, BA_N=32, EVEN_MN=even_mn,
            num_warps=nw, num_stages=ns,
        )
    except triton.runtime.errors.OutOfResources:
        _w8a8_g128_qkvz_ba_kernel[grid](
            a_q, a_sc, b_q, b_sc, out,
            ba_x, w_ba, ba_out,
            M, N, K,
            a_q.stride(0), a_q.stride(1),
            a_sc.stride(0), a_sc.stride(1),
            b_q.stride(0), b_q.stride(1),
            b_sc.stride(0), b_sc.stride(1),
            out.stride(0), out.stride(1),
            ba_x.stride(0), ba_x.stride(1),
            w_ba.stride(0), w_ba.stride(1),
            ba_out.stride(0), ba_out.stride(1),
            BM=BM, BN=BN, BK=128, BA_N=32, EVEN_MN=even_mn,
            num_warps=nw, num_stages=2,
        )
    return out, ba_out
'''

OLD_BB_IMP = "    w8a8_i8_row_gemm, w8a8_i8_row_mlp_swiglu_h128_q8,"
NEW_BB_IMP = "    w8a8_i8_row_gemm, w8a8_i8_row_mlp_swiglu_h128_q8, w8a8_g128_qkvz_ba_gemm,"

OLD_BB_GATE = (
    "                if use_w8a8:\n"
    "                    w8a8_g128_gemm(nq, nsc, L[\"w_qkvz_q\"], L[\"w_qkvz_sc\"], self.gdn_packed)\n"
    "                    torch.mm(norm_buf, L[\"w_ba_t\"], out=self.ba_buf)\n"
)
NEW_BB_GATE = (
    "                if use_w8a8:\n"
    "                    w8a8_g128_qkvz_ba_gemm(\n"
    "                        nq, nsc, L[\"w_qkvz_q\"], L[\"w_qkvz_sc\"], self.gdn_packed,\n"
    "                        norm_buf, L[\"w_ba\"], self.ba_buf,\n"
    "                    )\n"
)

# ---------------------------------------------------------------------------
# s39_state: Win16 FP16 MMA state recovery adapted from fp16_mma_win32_s33.cu
# ---------------------------------------------------------------------------
OLD_F16_W = "constexpr int GDN_WIN_W = 32;"
NEW_F16_W = "constexpr int GDN_WIN_W = 16;"

OLD_F16_COMMENT = (
    "// Tensor-Core MMA win32 flush directly on exact FP16 S0 (zero bit-pack/unpack ALU).\n"
    "// Same 28.7 KB smem -> 3 CTAs/SM on sm_89 Ada.\n"
    "__global__ void gdn_win32_flush_all18_fp16_mma_kernel("
)
NEW_F16_COMMENT = (
    "// Stage 39: Tensor-Core MMA Win16 flush directly on exact FP16 S0 (zero bit-pack/unpack ALU).\n"
    "// Adapted from Stage 33 fp16_mma_win32_s33.cu: PAD_K=24, 1 m16n8k16 K-step, 20.1 KB smem.\n"
    "__global__ void gdn_win16_flush_all18_fp16_mma_kernel("
)

OLD_F16_PAD = "    constexpr int PAD_K = 40;\n"
NEW_F16_PAD = "    constexpr int PAD_K = 24; // 16 + 8 halves -> bank-conflict-free lds.32 along K\n"

OLD_F16_LOAD = (
    "        #pragma unroll\n"
    "        for (int it = 0; it < 4; ++it) {\n"
    "            const int idx8 = tid + it * 128;\n"
)
NEW_F16_LOAD = (
    "        #pragma unroll\n"
    "        for (int it = 0; it < 2; ++it) {\n"
    "            const int idx8 = tid + it * 128;\n"
)

OLD_F16_MMA = (
    "            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][16 + tidg * 2]);\n"
    "            const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][16 + tidg * 2]);\n"
    "            const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][16 + tidg * 2 + 8]);\n"
    "            const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][16 + tidg * 2 + 8]);\n"
    "\n"
    "            #pragma unroll\n"
    "            for (int nt = 0; nt < 4; ++nt) {\n"
    "                const int n_col = warp_n + nt * 8;\n"
    "                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;\n"
    "                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2]);\n"
    "                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2 + 8]);\n"
    "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);\n"
    "                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][16 + tidg * 2]);\n"
    "                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][16 + tidg * 2 + 8]);\n"
    "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);\n"
)
NEW_F16_MMA = (
    "            #pragma unroll\n"
    "            for (int nt = 0; nt < 4; ++nt) {\n"
    "                const int n_col = warp_n + nt * 8;\n"
    "                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;\n"
    "                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2]);\n"
    "                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2 + 8]);\n"
    "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);\n"
)

OLD_F16_LAUNCH = (
    "extern \"C\" int gdn_win32_flush_all18_fp16_mma_launch(\n"
    "    void* s0_all,\n"
    "    const void* win_k_all, const void* win_u_all, const void* win_g_all,\n"
    "    const void* win_pos, int B, int n_gdn, void* stream\n"
    ") {\n"
    "    const int total_bh = n_gdn * B * 16;\n"
    "    if (total_bh <= 0) return 0;\n"
    "    const int grid = (total_bh < 512) ? total_bh : 512;\n"
    "    gdn_win32_flush_all18_fp16_mma_kernel<<<static_cast<unsigned int>(grid), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(\n"
)
NEW_F16_LAUNCH = (
    "extern \"C\" int gdn_win16_flush_all18_fp16_mma_launch(\n"
    "    void* s0_all,\n"
    "    const void* win_k_all, const void* win_u_all, const void* win_g_all,\n"
    "    const void* win_pos, int B, int n_gdn, void* stream\n"
    ") {\n"
    "    const int total_bh = n_gdn * B * 16;\n"
    "    if (total_bh <= 0) return 0;\n"
    "    const int grid = (total_bh < 512) ? total_bh : 512;\n"
    "    gdn_win16_flush_all18_fp16_mma_kernel<<<static_cast<unsigned int>(grid), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(\n"
)

OLD_BB_SFLIB = '_sf_lib = load_cuda([os.path.join(_DIR, "s0_fp10_win32.cu")], name="s0_fp10_win32_k")'
NEW_BB_SFLIB = (
    '_sf_lib = load_cuda([os.path.join(_DIR, "s0_fp10_win32.cu")], name="s0_fp10_win32_k")\n'
    '_f16m_lib = load_cuda([os.path.join(_DIR, "fp16_mma_win16_s39.cu")], name="fp16_mma_win16_s39_k")\n'
    '_f16m_lib.gdn_win16_flush_all18_fp16_mma_launch.restype = ctypes.c_int'
)

OLD_BB_ALLOC = (
    "        if B >= 32:\n"
    "            self._win_s0_all = None\n"
    "            self._s0_hi_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.uint8)\n"
    "            self._s0_lo_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, 64), device=dev, dtype=torch.uint8)\n"
    "            self._s0_eb_all = torch.empty((n_gdn, B, d.lin_heads), device=dev, dtype=torch.uint8)\n"
    "            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dk), device=dev, dtype=torch.float16)\n"
    "            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dv), device=dev, dtype=torch.float16)\n"
    "            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 32), device=dev, dtype=torch.float32)\n"
    "            self.ssm_states = None"
)
NEW_BB_ALLOC = (
    "        if B >= 32:\n"
    "            self._win_s0_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.float16)\n"
    "            self._s0_hi_all = None\n"
    "            self._s0_lo_all = None\n"
    "            self._s0_eb_all = None\n"
    "            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 16, d.lin_dk), device=dev, dtype=torch.float16)\n"
    "            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 16, d.lin_dv), device=dev, dtype=torch.float16)\n"
    "            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 16), device=dev, dtype=torch.float32)\n"
    "            self.ssm_states = [self._win_s0_all[g] for g in range(n_gdn)]"
)

OLD_BB_MEGA = (
    "                        _sf_lib.gdn_mega_win32_b64_fp12_launch(\n"
    "                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L[\"conv_w\"]),\n"
    "                            ptr(self.ba_buf), ptr(L[\"A_log\"]), ptr(L[\"dt_bias\"]), ptr(L[\"norm_w\"]),\n"
    "                            ptr(self._s0_hi_all[slot]), ptr(self._s0_lo_all[slot]), ptr(self._s0_eb_all[slot]),\n"
    "                            ptr(self.win_k[slot]), ptr(self.win_u[slot]),\n"
    "                            ptr(self.win_g[slot]), ptr(self.win_pos),\n"
    "                            ptr(yq) if use_w8a8 else ptr(self.gdn_y), ptr(ysc) if use_w8a8 else _NULL,\n"
    "                            ctypes.c_int(B), ctypes.c_int(_GDN_QKVZ_STRIDE),\n"
    "                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,\n"
    "                        ),\n"
    "                        \"gdn_mega_win32_b64_fp12_launch\","
)
NEW_BB_MEGA = (
    "                        _bk_lib.gdn_mega_win32_b64_launch(\n"
    "                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L[\"conv_w\"]),\n"
    "                            ptr(self.ba_buf), ptr(L[\"A_log\"]), ptr(L[\"dt_bias\"]), ptr(L[\"norm_w\"]),\n"
    "                            ptr(self._win_s0_all[slot]),\n"
    "                            ptr(self.win_k[slot]), ptr(self.win_u[slot]),\n"
    "                            ptr(self.win_g[slot]), ptr(self.win_pos),\n"
    "                            ptr(yq) if use_w8a8 else ptr(self.gdn_y), ptr(ysc) if use_w8a8 else _NULL,\n"
    "                            ctypes.c_int(B), ctypes.c_int(_GDN_QKVZ_STRIDE),\n"
    "                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,\n"
    "                        ),\n"
    "                        \"gdn_mega_win32_b64_launch\","
)

OLD_BB_FLUSH = (
    "                _sf_lib.gdn_win32_flush_all18_fp12_launch(\n"
    "                    ptr(self._s0_hi_all), ptr(self._s0_lo_all), ptr(self._s0_eb_all),\n"
    "                    ptr(self._win_k_all), ptr(self._win_u_all), ptr(self._win_g_all),\n"
    "                    ptr(self.win_pos), ctypes.c_int(B), ctypes.c_int(len(self._gdn_layer_ids)), s,\n"
    "                ),\n"
    "                \"gdn_win32_flush_all18_fp12_launch\","
)
NEW_BB_FLUSH = (
    "                _f16m_lib.gdn_win16_flush_all18_fp16_mma_launch(\n"
    "                    ptr(self._win_s0_all),\n"
    "                    ptr(self._win_k_all), ptr(self._win_u_all), ptr(self._win_g_all),\n"
    "                    ptr(self.win_pos), ctypes.c_int(B), ctypes.c_int(len(self._gdn_layer_ids)), s,\n"
    "                ),\n"
    "                \"gdn_win16_flush_all18_fp16_mma_launch\","
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    assert cnt == 1, f"{label}: expected 1 match, got {cnt}"
    return text.replace(old, new, 1)


def collect_sources(src_dir: Path) -> list[Path]:
    files = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix in (".py", ".cu"))
    assert len(files) == 17, f"Expected 17 .py/.cu files in {src_dir}, got {len(files)}"
    return files


def patch_pre(dst: Path, name: str) -> None:
    fe_p = dst / "gdn_fused_epilogue.py"
    fe = fe_p.read_text(encoding="utf-8")
    fe = replace_once(fe, OLD_FE_ANCHOR, SPLITV_KERNELS + "\n" + OLD_FE_ANCHOR, f"{name}:fe_kernels")
    fe = replace_once(fe, OLD_FE_FALLBACK, NEW_FE_SPLITV, f"{name}:fe_splitv")
    fe_p.write_text(fe, encoding="utf-8")


def patch_gate(dst: Path, name: str) -> None:
    qg_p = dst / "quant_gemm.py"
    qg = qg_p.read_text(encoding="utf-8")
    assert "_w8a8_g128_qkvz_ba_kernel" not in qg, f"{name}: qkvz_ba already present"
    qg_p.write_text(qg + FUSED_QKVZ_BA_CODE, encoding="utf-8")

    bb_p = dst / "backbone.py"
    bb = bb_p.read_text(encoding="utf-8")
    bb = replace_once(bb, OLD_BB_IMP, NEW_BB_IMP, f"{name}:bb_imp")
    bb = replace_once(bb, OLD_BB_GATE, NEW_BB_GATE, f"{name}:bb_gate")
    bb_p.write_text(bb, encoding="utf-8")


def patch_state(dst: Path, name: str) -> None:
    f16_src = FP16_MMA_SRC.read_text(encoding="utf-8")
    f16 = replace_once(f16_src, OLD_F16_W, NEW_F16_W, f"{name}:f16_w")
    f16 = replace_once(f16, OLD_F16_COMMENT, NEW_F16_COMMENT, f"{name}:f16_comment")
    f16 = replace_once(f16, OLD_F16_PAD, NEW_F16_PAD, f"{name}:f16_pad")
    f16 = replace_once(f16, OLD_F16_LOAD, NEW_F16_LOAD, f"{name}:f16_load")
    f16 = replace_once(f16, OLD_F16_MMA, NEW_F16_MMA, f"{name}:f16_mma")
    f16 = replace_once(f16, OLD_F16_LAUNCH, NEW_F16_LAUNCH, f"{name}:f16_launch")
    (dst / "fp16_mma_win16_s39.cu").write_text(f16, encoding="utf-8")

    bk_p = dst / "backbone_kernels.cu"
    bk = bk_p.read_text(encoding="utf-8")
    bk = replace_once(bk, OLD_F16_W, NEW_F16_W, f"{name}:bk_win_w")
    bk_p.write_text(bk, encoding="utf-8")

    bb_p = dst / "backbone.py"
    bb = bb_p.read_text(encoding="utf-8")
    bb = replace_once(bb, OLD_BB_SFLIB, NEW_BB_SFLIB, f"{name}:bb_sflib")
    bb = replace_once(bb, OLD_BB_ALLOC, NEW_BB_ALLOC, f"{name}:bb_alloc")
    bb = replace_once(bb, OLD_BB_MEGA, NEW_BB_MEGA, f"{name}:bb_mega")
    bb = replace_once(bb, OLD_BB_FLUSH, NEW_BB_FLUSH, f"{name}:bb_flush")
    bb_p.write_text(bb, encoding="utf-8")


def build_variant(name: str, spec: dict, src_files: list[Path]) -> dict:
    dst = OUT_ROOT / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src_files:
        shutil.copyfile(f, dst / f.name)

    if spec["s38_prefill"]:
        shutil.copyfile(GDN_PREFILL_SRC, dst / "gdn_prefill.py")
    if spec["pre"]:
        patch_pre(dst, name)
    if spec["gate"]:
        patch_gate(dst, name)
    if spec["state"]:
        patch_state(dst, name)

    out_files = sorted(p for p in dst.iterdir() if p.is_file() and p.suffix in (".py", ".cu"))
    hashes = {f.name: sha256_bytes(f.read_bytes()) for f in out_files}
    return {"spec": spec, "files": hashes}


def main() -> None:
    assert SRC_DIR.is_dir(), f"Missing baseline dir: {SRC_DIR}"
    assert GDN_PREFILL_SRC.is_file(), f"Missing Stage 38 gdn_prefill.py: {GDN_PREFILL_SRC}"
    assert FP16_MMA_SRC.is_file(), f"Missing Stage 33 fp16 MMA source: {FP16_MMA_SRC}"

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    src_files = collect_sources(SRC_DIR)
    base_hashes = {f.name: sha256_bytes(f.read_bytes()) for f in src_files}
    s38_pref_hash = sha256_bytes(GDN_PREFILL_SRC.read_bytes())
    old_gdn_dec_hash = base_hashes["gdn_decode.cu"]
    assert s38_pref_hash != base_hashes["gdn_prefill.py"], "Stage 38 gdn_prefill.py matches base unexpectedly"

    manifest = {
        "source_dir": str(SRC_DIR),
        "gdn_prefill_source": str(GDN_PREFILL_SRC),
        "fp16_mma_source": str(FP16_MMA_SRC),
        "variants": {},
    }

    for name, spec in SPECS.items():
        manifest["variants"][name] = build_variant(name, spec, src_files)

    assert manifest["variants"]["s39_base"]["files"] == base_hashes
    expected_changed = {
        "s39_base": set(),
        "s39_pre": {"gdn_prefill.py", "gdn_fused_epilogue.py"},
        "s39_gate": {"gdn_prefill.py", "quant_gemm.py", "backbone.py"},
        "s39_state": {"gdn_prefill.py", "fp16_mma_win16_s39.cu", "backbone_kernels.cu", "backbone.py"},
        "s39_comb": {
            "gdn_prefill.py",
            "gdn_fused_epilogue.py",
            "quant_gemm.py",
            "fp16_mma_win16_s39.cu",
            "backbone_kernels.cu",
            "backbone.py",
        },
    }
    for name, exp in expected_changed.items():
        files_map = manifest["variants"][name]["files"]
        got = {fn for fn, h in files_map.items() if base_hashes.get(fn) != h}
        assert got == exp, f"{name}: changed/added files {got} != expected {exp}"
        assert files_map["gdn_decode.cu"] == old_gdn_dec_hash, f"{name}: gdn_decode.cu must stay untouched!"
        if SPECS[name]["s38_prefill"]:
            assert files_map["gdn_prefill.py"] == s38_pref_hash, f"{name}: gdn_prefill.py mismatch"
        else:
            assert files_map["gdn_prefill.py"] == base_hashes["gdn_prefill.py"]
        print(f"[build] {name:10s} spec={SPECS[name]} files={len(files_map)} changed={sorted(got)}")

    base_dir = OUT_ROOT / "s39_base"
    for name in ("s39_pre", "s39_gate", "s39_state"):
        for fn in sorted(expected_changed[name]):
            if fn == "gdn_prefill.py":
                continue
            from_lines = (base_dir / fn).read_text(encoding="utf-8").splitlines(True) if (base_dir / fn).exists() else []
            from_lbl = f"s39_base/{fn}" if from_lines else "/dev/null"
            to_lines = (OUT_ROOT / name / fn).read_text(encoding="utf-8").splitlines(True)
            diff = list(difflib.unified_diff(from_lines, to_lines, fromfile=from_lbl, tofile=f"{name}/{fn}", n=2))
            print(f"\n--- diff {name}/{fn} ({len(diff)} lines) ---")
            if fn != "fp16_mma_win16_s39.cu":
                print("".join(diff), end="")
            else:
                f16_diff = list(difflib.unified_diff(
                    FP16_MMA_SRC.read_text(encoding="utf-8").splitlines(True),
                    to_lines,
                    fromfile="experiments/fp16_mma_win32_s33.cu",
                    tofile=f"{name}/{fn}",
                    n=2,
                ))
                print(f"(diff vs fp16_mma_win32_s33.cu: {len(f16_diff)} lines)")
                print("".join(f16_diff), end="")

    mp = OUT_ROOT / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[build] wrote {mp}")


if __name__ == "__main__":
    main()
