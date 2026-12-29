"""Build Stage 38 2x2 ablation variants from experiments/.build/s37_cloud/s37_comb.

Exclusive output directory: experiments/.build/s38_cloud/
Never modifies experiments/.build/s37_cloud/s37_comb or any existing files.

Variants (2x2 factorial):
  - s38_base  : exact copy of Stage 37 s37_comb (17 .py/.cu files)
  - s38_gdn   : standalone Part 1 GDN optimizations only:
                  * gdn_decode.cu: double value tile for B>=64 (WARPS=8, 64 cols/CTA,
                    grid B*16*2, parallel warps 0..3 Q / 4..7 K prep, shrink unused s_red);
                    same 16-row warp-independent reduction tree, FP32 state, BF16 output
                  * gdn_prefill.py: swap scan grid to (D//bv, B*H) for L2 reuse of q/k/M
                    across sibling v_tiles; shrink BV to 16 when B*H*4 < num_sms (e.g.
                    B=1,T=16384 on 142-SM L40S -> 128 vs 64 CTAs) and BV=32 when
                    T>=512 and B*H*2 >= num_sms*2 (e.g. B=64,T=512 -> halves FP32 S regs
                    64->32/thread); EVEN_T unmasked fast path; ns3=2 (OutOfResources fallback)
  - s38_win16 : reuse build_s36.patch_win16 on top of s37_comb (batched recurrence
                W=32 -> W=16, FP12 MMA flush PAD_K=24, 1 m16n8k16 K-step; never touches
                standalone FP32 state)
  - s38_comb  : s38_gdn + s38_win16 (disjoint files)
"""
import difflib
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # ada-lab
EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from build_s36 import patch_win16  # noqa: E402

SRC_DIR = ROOT / "experiments" / ".build" / "s37_cloud" / "s37_comb"
OUT_ROOT = ROOT / "experiments" / ".build" / "s38_cloud"

SPECS = {
    "s38_base": {"gdn": False, "win16": False},
    "s38_gdn": {"gdn": True, "win16": False},
    "s38_win16": {"gdn": False, "win16": True},
    "s38_comb": {"gdn": True, "win16": True},
}

# ---------------------------------------------------------------------------
# gdn_decode.cu: WARPS=8 (64 cols/CTA) for B>=64, exact same reduction math
# ---------------------------------------------------------------------------
OLD_GDN_DEC_HDR = (
    "template<bool Independent>\n"
    "__global__ void gdn_decode_kernel(\n"
)
NEW_GDN_DEC_HDR = (
    "template<bool Independent, int WARPS = 4>\n"
    "__global__ void gdn_decode_kernel(\n"
)

OLD_GDN_DEC_INDEX = (
    "    const int v_tile = blockIdx.x & 3;         // 0..3 -> 32 cols each\n"
    "    const int64_t bh = blockIdx.x >> 2;        // b * 16 + h\n"
    "    const int64_t b = bh >> 4;\n"
    "    const int h = static_cast<int>(bh & 15);\n"
    "\n"
    "    const int tid = threadIdx.x;               // 0..127\n"
    "    const int warp_id = tid >> 5;              // 0..3\n"
    "    const int lane = tid & 31;                 // 0..31\n"
    "\n"
    "    __shared__ float s_q[D];\n"
    "    __shared__ float s_k[D];\n"
    "    __shared__ float s_q_ws[4];\n"
    "    __shared__ float s_k_ws[4];\n"
    "    __shared__ float s_decay;\n"
    "    __shared__ float s_beta;\n"
    "    __shared__ float4 s_red[4][8];\n"
    "\n"
    "    // 1. Load q and k (1 element per thread) and L2-normalize across D=128\n"
    "    const int64_t q_base = b * C + h * D;\n"
    "    const int64_t k_base = q_base + H * D;\n"
    "    const int64_t v_base_all = q_base + 2 * H * D;\n"
    "\n"
    "    const float q_raw = __bfloat162float(qkv[q_base + tid]);\n"
    "    const float k_raw = __bfloat162float(qkv[k_base + tid]);\n"
    "\n"
    "    const float q_w = warp_sum(q_raw * q_raw);\n"
    "    const float k_w = warp_sum(k_raw * k_raw);\n"
    "    if (lane == 0) {\n"
    "        s_q_ws[warp_id] = q_w;\n"
    "        s_k_ws[warp_id] = k_w;\n"
    "    }\n"
    "    if (tid == 0) {\n"
    "        const float a_f = __bfloat162float(a_in[bh]);\n"
    "        const float b_f = __bfloat162float(b_in[bh]);\n"
    "        const float x_sp = a_f + dt_bias[h];\n"
    "        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));\n"
    "        const float g = -expf(A_log[h]) * sp;\n"
    "        s_decay = expf(g);\n"
    "        s_beta = 1.0f / (1.0f + expf(-b_f));\n"
    "    }\n"
    "    __syncthreads();\n"
    "\n"
    "    const float q_ss = s_q_ws[0] + s_q_ws[1] + s_q_ws[2] + s_q_ws[3];\n"
    "    const float k_ss = s_k_ws[0] + s_k_ws[1] + s_k_ws[2] + s_k_ws[3];\n"
    "    s_q[tid] = q_raw * rsqrtf(q_ss + L2_EPS) * INV_SQRT_D;\n"
    "    s_k[tid] = k_raw * rsqrtf(k_ss + L2_EPS);\n"
    "    __syncthreads();\n"
    "\n"
    "    const float decay = s_decay;\n"
    "    const float beta = s_beta;\n"
    "\n"
    "    const int vx = Independent ? warp_id * 2 + (lane & 1) : (lane & 7);\n"
    "    const int ky = Independent ? lane >> 1 : tid >> 3;\n"
    "    const int v_col = v_tile * 32 + vx * 4;\n"
)

NEW_GDN_DEC_INDEX = (
    "    static_assert(WARPS == 4 || (Independent && WARPS == 8), \"Unsupported WARPS\");\n"
    "    constexpr int V_COLS = WARPS * 8;          // 32 (WARPS=4) or 64 (WARPS=8)\n"
    "    constexpr int V_TILES = D / V_COLS;        // 4 or 2\n"
    "    constexpr int RED_WARPS = Independent ? 1 : 4;\n"
    "\n"
    "    const int v_tile = blockIdx.x & (V_TILES - 1);\n"
    "    const int64_t bh = blockIdx.x >> (V_TILES == 2 ? 1 : 2); // b * 16 + h\n"
    "    const int64_t b = bh >> 4;\n"
    "    const int h = static_cast<int>(bh & 15);\n"
    "\n"
    "    const int tid = threadIdx.x;               // 0..127 or 0..255\n"
    "    const int warp_id = tid >> 5;              // 0..WARPS-1\n"
    "    const int lane = tid & 31;                 // 0..31\n"
    "\n"
    "    __shared__ float s_q[D];\n"
    "    __shared__ float s_k[D];\n"
    "    __shared__ float s_q_ws[4];\n"
    "    __shared__ float s_k_ws[4];\n"
    "    __shared__ float s_decay;\n"
    "    __shared__ float s_beta;\n"
    "    __shared__ float4 s_red[RED_WARPS][8];\n"
    "\n"
    "    // 1. Load q and k and L2-normalize across D=128\n"
    "    const int64_t q_base = b * C + h * D;\n"
    "    const int64_t k_base = q_base + H * D;\n"
    "    const int64_t v_base_all = q_base + 2 * H * D;\n"
    "\n"
    "    if constexpr (WARPS == 8) {\n"
    "        // Warps 0..3 prep q; warps 4..7 prep k in parallel (same 4-warp sum order).\n"
    "        const bool is_k = (warp_id >= 4);\n"
    "        const int d_idx = tid & 127;\n"
    "        const float raw = __bfloat162float(qkv[(is_k ? k_base : q_base) + d_idx]);\n"
    "        const float w = warp_sum(raw * raw);\n"
    "        if (lane == 0) {\n"
    "            if (is_k) s_k_ws[warp_id - 4] = w;\n"
    "            else s_q_ws[warp_id] = w;\n"
    "        }\n"
    "        if (tid == 0) {\n"
    "            const float a_f = __bfloat162float(a_in[bh]);\n"
    "            const float b_f = __bfloat162float(b_in[bh]);\n"
    "            const float x_sp = a_f + dt_bias[h];\n"
    "            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));\n"
    "            const float g = -expf(A_log[h]) * sp;\n"
    "            s_decay = expf(g);\n"
    "            s_beta = 1.0f / (1.0f + expf(-b_f));\n"
    "        }\n"
    "        __syncthreads();\n"
    "        if (is_k) {\n"
    "            const float k_ss = s_k_ws[0] + s_k_ws[1] + s_k_ws[2] + s_k_ws[3];\n"
    "            s_k[d_idx] = raw * rsqrtf(k_ss + L2_EPS);\n"
    "        } else {\n"
    "            const float q_ss = s_q_ws[0] + s_q_ws[1] + s_q_ws[2] + s_q_ws[3];\n"
    "            s_q[d_idx] = raw * rsqrtf(q_ss + L2_EPS) * INV_SQRT_D;\n"
    "        }\n"
    "        __syncthreads();\n"
    "    } else {\n"
    "        const float q_raw = __bfloat162float(qkv[q_base + tid]);\n"
    "        const float k_raw = __bfloat162float(qkv[k_base + tid]);\n"
    "\n"
    "        const float q_w = warp_sum(q_raw * q_raw);\n"
    "        const float k_w = warp_sum(k_raw * k_raw);\n"
    "        if (lane == 0) {\n"
    "            s_q_ws[warp_id] = q_w;\n"
    "            s_k_ws[warp_id] = k_w;\n"
    "        }\n"
    "        if (tid == 0) {\n"
    "            const float a_f = __bfloat162float(a_in[bh]);\n"
    "            const float b_f = __bfloat162float(b_in[bh]);\n"
    "            const float x_sp = a_f + dt_bias[h];\n"
    "            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));\n"
    "            const float g = -expf(A_log[h]) * sp;\n"
    "            s_decay = expf(g);\n"
    "            s_beta = 1.0f / (1.0f + expf(-b_f));\n"
    "        }\n"
    "        __syncthreads();\n"
    "\n"
    "        const float q_ss = s_q_ws[0] + s_q_ws[1] + s_q_ws[2] + s_q_ws[3];\n"
    "        const float k_ss = s_k_ws[0] + s_k_ws[1] + s_k_ws[2] + s_k_ws[3];\n"
    "        s_q[tid] = q_raw * rsqrtf(q_ss + L2_EPS) * INV_SQRT_D;\n"
    "        s_k[tid] = k_raw * rsqrtf(k_ss + L2_EPS);\n"
    "        __syncthreads();\n"
    "    }\n"
    "\n"
    "    const float decay = s_decay;\n"
    "    const float beta = s_beta;\n"
    "\n"
    "    const int vx = Independent ? warp_id * 2 + (lane & 1) : (lane & 7);\n"
    "    const int ky = Independent ? lane >> 1 : tid >> 3;\n"
    "    const int v_col = v_tile * V_COLS + vx * 4;\n"
)

OLD_GDN_DEC_LAUNCH = (
    "    dim3 grid(B * 16 * 4);\n"
    "    dim3 block(128);\n"
    "    auto kernel = B >= 64 ? gdn_decode_kernel<true> : gdn_decode_kernel<false>;\n"
    "    kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(\n"
    "        reinterpret_cast<const __nv_bfloat16*>(qkv),\n"
    "        reinterpret_cast<const __nv_bfloat16*>(a_in),\n"
    "        reinterpret_cast<const __nv_bfloat16*>(b_in),\n"
    "        reinterpret_cast<const float*>(A_log),\n"
    "        reinterpret_cast<const float*>(dt_bias),\n"
    "        reinterpret_cast<float*>(state),\n"
    "        reinterpret_cast<__nv_bfloat16*>(out)\n"
    "    );\n"
)

NEW_GDN_DEC_LAUNCH = (
    "    if (B >= 64) {\n"
    "        dim3 grid(B * 16 * 2);\n"
    "        dim3 block(256);\n"
    "        gdn_decode_kernel<true, 8><<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(\n"
    "            reinterpret_cast<const __nv_bfloat16*>(qkv),\n"
    "            reinterpret_cast<const __nv_bfloat16*>(a_in),\n"
    "            reinterpret_cast<const __nv_bfloat16*>(b_in),\n"
    "            reinterpret_cast<const float*>(A_log),\n"
    "            reinterpret_cast<const float*>(dt_bias),\n"
    "            reinterpret_cast<float*>(state),\n"
    "            reinterpret_cast<__nv_bfloat16*>(out)\n"
    "        );\n"
    "    } else {\n"
    "        dim3 grid(B * 16 * 4);\n"
    "        dim3 block(128);\n"
    "        gdn_decode_kernel<false, 4><<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(\n"
    "            reinterpret_cast<const __nv_bfloat16*>(qkv),\n"
    "            reinterpret_cast<const __nv_bfloat16*>(a_in),\n"
    "            reinterpret_cast<const __nv_bfloat16*>(b_in),\n"
    "            reinterpret_cast<const float*>(A_log),\n"
    "            reinterpret_cast<const float*>(dt_bias),\n"
    "            reinterpret_cast<float*>(state),\n"
    "            reinterpret_cast<__nv_bfloat16*>(out)\n"
    "        );\n"
    "    }\n"
)

# ---------------------------------------------------------------------------
# gdn_prefill.py: swapped grid (D//bv, B*H), BV=16/32 sizing, EVEN_T, ns3=2
# ---------------------------------------------------------------------------
OLD_PREF_SIG = (
    "    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,\n"
    "    K_RELOAD: tl.constexpr,\n"
    "):\n"
    "    bh = tl.program_id(0)\n"
    "    v_tile = tl.program_id(1)\n"
)
NEW_PREF_SIG = (
    "    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,\n"
    "    K_RELOAD: tl.constexpr,\n"
    "    EVEN_T: tl.constexpr = False,\n"
    "):\n"
    "    v_tile = tl.program_id(0)\n"
    "    bh = tl.program_id(1)\n"
)

OLD_PREF_BODY = (
    "        # Normalize k and immediately drop fp32 k\n"
    "        kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)\n"
    "        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)\n"
    "\n"
    "        beta_bf = beta.to(tl.bfloat16)\n"
    "        e_gc_bf = e_gc.to(tl.bfloat16)\n"
    "\n"
    "        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]\n"
    "        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)\n"
    "\n"
    "        S_bf = S.to(tl.bfloat16)\n"
    "        v = tl.load(qkv_ptr + v_base + row_t, mask=mask_t[:, None], other=0.0)\n"
    "        vb = v * beta_bf[:, None]\n"
    "        u = tl.dot(M, vb, out_dtype=tl.float32)\n"
    "\n"
    "        vn_bf = (u - tl.dot(w, S_bf, out_dtype=tl.float32)).to(tl.bfloat16)\n"
    "\n"
    "        if K_RELOAD:\n"
    "            kf2 = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)\n"
    "            k_bf2 = (kf2 * tl.rsqrt(tl.sum(kf2 * kf2, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)\n"
    "        else:\n"
    "            k_bf2 = k_bf\n"
    "\n"
    "        # Load q and immediately drop fp32 q\n"
    "        qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)\n"
    "        q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)\n"
    "\n"
    "        qk = tl.dot(q_bf, tl.trans(k_bf2), out_dtype=tl.float32)\n"
    "        diff = tl.where(lower, gc[:, None] - gc[None, :], -float(\"inf\"))\n"
    "        attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)\n"
    "\n"
    "        qd = q_bf * e_gc_bf[:, None]\n"
    "        o_c = tl.dot(qd, S_bf, out_dtype=tl.float32)\n"
    "        o_c = tl.dot(attn, vn_bf, acc=o_c, out_dtype=tl.float32)\n"
    "        tl.store(o_ptr + o_base + offs_t[:, None] * stride_o_t, o_c.to(tl.bfloat16), mask=mask_t[:, None])\n"
)

NEW_PREF_BODY = (
    "        # Normalize k and immediately drop fp32 k\n"
    "        if EVEN_T:\n"
    "            kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :]).to(tl.float32)\n"
    "        else:\n"
    "            kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)\n"
    "        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)\n"
    "\n"
    "        beta_bf = beta.to(tl.bfloat16)\n"
    "        e_gc_bf = e_gc.to(tl.bfloat16)\n"
    "\n"
    "        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]\n"
    "        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)\n"
    "\n"
    "        S_bf = S.to(tl.bfloat16)\n"
    "        if EVEN_T:\n"
    "            v = tl.load(qkv_ptr + v_base + row_t)\n"
    "        else:\n"
    "            v = tl.load(qkv_ptr + v_base + row_t, mask=mask_t[:, None], other=0.0)\n"
    "        vb = v * beta_bf[:, None]\n"
    "        u = tl.dot(M, vb, out_dtype=tl.float32)\n"
    "\n"
    "        vn_bf = (u - tl.dot(w, S_bf, out_dtype=tl.float32)).to(tl.bfloat16)\n"
    "\n"
    "        if K_RELOAD:\n"
    "            if EVEN_T:\n"
    "                kf2 = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :]).to(tl.float32)\n"
    "            else:\n"
    "                kf2 = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)\n"
    "            k_bf2 = (kf2 * tl.rsqrt(tl.sum(kf2 * kf2, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)\n"
    "        else:\n"
    "            k_bf2 = k_bf\n"
    "\n"
    "        # Load q and immediately drop fp32 q\n"
    "        if EVEN_T:\n"
    "            qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :]).to(tl.float32)\n"
    "        else:\n"
    "            qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)\n"
    "        q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)\n"
    "\n"
    "        qk = tl.dot(q_bf, tl.trans(k_bf2), out_dtype=tl.float32)\n"
    "        diff = tl.where(lower, gc[:, None] - gc[None, :], -float(\"inf\"))\n"
    "        attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)\n"
    "\n"
    "        qd = q_bf * e_gc_bf[:, None]\n"
    "        o_c = tl.dot(qd, S_bf, out_dtype=tl.float32)\n"
    "        o_c = tl.dot(attn, vn_bf, acc=o_c, out_dtype=tl.float32)\n"
    "        if EVEN_T:\n"
    "            tl.store(o_ptr + o_base + offs_t[:, None] * stride_o_t, o_c.to(tl.bfloat16))\n"
    "        else:\n"
    "            tl.store(o_ptr + o_base + offs_t[:, None] * stride_o_t, o_c.to(tl.bfloat16), mask=mask_t[:, None])\n"
)

OLD_PREF_HEUR = (
    "    if bv is None:\n"
    "        # Use BV=32 when BV=64's grid (B * 16 * 2) would leave SMs idle (e.g. 1x16384 on 58-SM L4).\n"
    "        bv = 32 if (B * H * 2 < num_sms) else 64\n"
    "    if bt is None:\n"
    "        # BT=32, ns3=2 (47.7 KB smem = 2 CTAs/SM, 86 spills vs 128) beats BT=64 once the grid\n"
    "        # saturates 2+ CTAs/SM (e.g. 4x2048 and 64x512 on both 20-SM 4050 and 58-SM L4).\n"
    "        if bv == 64 and T >= 512 and (B * H * 2 >= num_sms * 2):\n"
    "            bt = 32\n"
    "            if ns3 is None:\n"
    "                ns3 = 2\n"
    "        else:\n"
    "            bt = 64\n"
    "            if ns3 is None:\n"
    "                ns3 = 1\n"
    "    elif ns3 is None:\n"
    "        ns3 = 1\n"
)

NEW_PREF_HEUR = (
    "    if bv is None:\n"
    "        # Stage 38: with swapped (D//bv, B*H) grid, sibling v_tiles share q/k/M in L2.\n"
    "        # Use BV=16 when B*H*4 < num_sms (e.g. 1x16384 on 142-SM L40S -> 128 vs 64 CTAs)\n"
    "        # and BV=32 when T>=512 & B*H*2 >= num_sms*2 (e.g. 64x512 -> halves FP32 S regs\n"
    "        # 64->32/thread to eliminate the 86-spill cliff of BV=64 at BT=32, ns3=2).\n"
    "        if B * H * 4 < num_sms:\n"
    "            bv = 16\n"
    "        elif B * H * 2 < num_sms:\n"
    "            bv = 32\n"
    "        elif T >= 512 and (B * H * 2 >= num_sms * 2):\n"
    "            bv = 32\n"
    "        else:\n"
    "            bv = 64\n"
    "    if bt is None:\n"
    "        if bv <= 32 and T >= 512 and (B * H * 2 >= num_sms * 2):\n"
    "            bt = 32\n"
    "            if ns3 is None:\n"
    "                ns3 = 2\n"
    "        else:\n"
    "            bt = 64\n"
    "            if ns3 is None:\n"
    "                ns3 = 2 if bv == 16 else 1\n"
    "    elif ns3 is None:\n"
    "        ns3 = 1\n"
)

OLD_PREF_LAUNCH = (
    "    _gdn_scan_out_kernel[(B * H, D // bv)](\n"
    "        qkv, A, gc, beta,\n"
    "        o, S,\n"
    "        T, NT,\n"
    "        qkv.stride(0), qkv.stride(1),\n"
    "        o.stride(0), o.stride(1),\n"
    "        H=H, D=D, BT=bt, BV=bv, K_RELOAD=k_reload,\n"
    "        num_warps=nw3, num_stages=ns3,\n"
    "    )\n"
)

NEW_PREF_LAUNCH = (
    "    even_t = (T % bt == 0)\n"
    "    scan_grid = (D // bv, B * H)\n"
    "    if ns3 > 1:\n"
    "        try:\n"
    "            _gdn_scan_out_kernel[scan_grid](\n"
    "                qkv, A, gc, beta,\n"
    "                o, S,\n"
    "                T, NT,\n"
    "                qkv.stride(0), qkv.stride(1),\n"
    "                o.stride(0), o.stride(1),\n"
    "                H=H, D=D, BT=bt, BV=bv, K_RELOAD=k_reload, EVEN_T=even_t,\n"
    "                num_warps=nw3, num_stages=ns3,\n"
    "            )\n"
    "        except triton.runtime.errors.OutOfResources:\n"
    "            _gdn_scan_out_kernel[scan_grid](\n"
    "                qkv, A, gc, beta,\n"
    "                o, S,\n"
    "                T, NT,\n"
    "                qkv.stride(0), qkv.stride(1),\n"
    "                o.stride(0), o.stride(1),\n"
    "                H=H, D=D, BT=bt, BV=bv, K_RELOAD=k_reload, EVEN_T=even_t,\n"
    "                num_warps=nw3, num_stages=1,\n"
    "            )\n"
    "    else:\n"
    "        _gdn_scan_out_kernel[scan_grid](\n"
    "            qkv, A, gc, beta,\n"
    "            o, S,\n"
    "            T, NT,\n"
    "            qkv.stride(0), qkv.stride(1),\n"
    "            o.stride(0), o.stride(1),\n"
    "            H=H, D=D, BT=bt, BV=bv, K_RELOAD=k_reload, EVEN_T=even_t,\n"
    "            num_warps=nw3, num_stages=ns3,\n"
    "        )\n"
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


def patch_gdn(dst: Path, name: str) -> None:
    dec_p = dst / "gdn_decode.cu"
    dt = dec_p.read_text(encoding="utf-8")
    dt = replace_once(dt, OLD_GDN_DEC_HDR, NEW_GDN_DEC_HDR, f"{name}:gdn_dec_hdr")
    dt = replace_once(dt, OLD_GDN_DEC_INDEX, NEW_GDN_DEC_INDEX, f"{name}:gdn_dec_index")
    dt = replace_once(dt, OLD_GDN_DEC_LAUNCH, NEW_GDN_DEC_LAUNCH, f"{name}:gdn_dec_launch")
    dec_p.write_text(dt, encoding="utf-8")

    pref_p = dst / "gdn_prefill.py"
    pt = pref_p.read_text(encoding="utf-8")
    pt = replace_once(pt, OLD_PREF_SIG, NEW_PREF_SIG, f"{name}:gdn_pref_sig")
    pt = replace_once(pt, OLD_PREF_BODY, NEW_PREF_BODY, f"{name}:gdn_pref_body")
    pt = replace_once(pt, OLD_PREF_HEUR, NEW_PREF_HEUR, f"{name}:gdn_pref_heur")
    pt = replace_once(pt, OLD_PREF_LAUNCH, NEW_PREF_LAUNCH, f"{name}:gdn_pref_launch")
    pref_p.write_text(pt, encoding="utf-8")


def build_variant(name: str, spec: dict, src_files: list[Path]) -> dict:
    dst = OUT_ROOT / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src_files:
        shutil.copyfile(f, dst / f.name)

    if spec["gdn"]:
        patch_gdn(dst, name)

    if spec["win16"]:
        patch_win16(dst)

    hashes = {f.name: sha256_bytes((dst / f.name).read_bytes()) for f in src_files}
    return {"spec": spec, "files": hashes}


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    src_files = collect_sources(SRC_DIR)
    base_hashes = {f.name: sha256_bytes(f.read_bytes()) for f in src_files}
    manifest = {"source_dir": str(SRC_DIR), "variants": {}}

    for name, spec in SPECS.items():
        manifest["variants"][name] = build_variant(name, spec, src_files)

    assert manifest["variants"]["s38_base"]["files"] == base_hashes
    expected_changed = {
        "s38_base": set(),
        "s38_gdn": {"gdn_decode.cu", "gdn_prefill.py"},
        "s38_win16": {"s0_fp10_win32.cu", "backbone_kernels.cu", "backbone.py"},
        "s38_comb": {"gdn_decode.cu", "gdn_prefill.py", "s0_fp10_win32.cu", "backbone_kernels.cu", "backbone.py"},
    }
    for name, exp in expected_changed.items():
        got = {fn for fn, h in manifest["variants"][name]["files"].items() if h != base_hashes[fn]}
        assert got == exp, f"{name}: changed files {got} != expected {exp}"
        print(f"[build] {name:10s} spec={SPECS[name]} files=17 changed={sorted(got)}")

    base_dir = OUT_ROOT / "s38_base"
    for name in ("s38_gdn", "s38_win16"):
        for fn in sorted(expected_changed[name]):
            diff = list(difflib.unified_diff(
                (base_dir / fn).read_text(encoding="utf-8").splitlines(True),
                (OUT_ROOT / name / fn).read_text(encoding="utf-8").splitlines(True),
                fromfile=f"s38_base/{fn}",
                tofile=f"{name}/{fn}",
                n=2,
            ))
            print(f"\n--- diff {name}/{fn} ---")
            print("".join(diff), end="")

    mp = OUT_ROOT / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[build] wrote {mp}")


if __name__ == "__main__":
    main()
