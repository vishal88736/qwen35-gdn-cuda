"""Fused Conv1D + GDN prefill scan + GatedRMSNorm + H128 + INT8 g128 (eliminates qkv_c 7.25 GB HBM round-trip!).

For BT=16 (B8 T512, B8 T4096, B64 T512):
- Kernel 1 (CUDA Tensor Core mma.sync): kkt_solve_16_conv_kernel
    Reads gdn_packed[K] with 3-step causal halo directly, computes 4-tap conv + SiLU + L2 norm,
    runs mma.sync K@K^T + FP32 16x16 triangular inversion -> writes M, gc, beta ONCE!
- Kernel 2 (Triton): _gdn_scan_conv_gated_q8_bt16_kernel
    Reads gdn_packed[Q,K,V,Z] directly with in-register/smem 3-step causal conv halo across chunks,
    writes conv_state directly on last chunk, runs GDN scan + GatedRMSNorm + H128 + INT8 g128!
Zero qkv_c allocation, zero conv1d_prefill_strided launch, zero extract_ba launch, zero solve_tril launch!
"""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from gdn_fused_epilogue import gdn_prefill_fused_gated_q8, make_h64_sign_bf16
from gdnbench.cuda import load_cuda, ptr, stream

CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <math.h>

namespace {
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float inclusive_scan16(float v, int lane) {
    float t;
    t = __shfl_up_sync(0x0000ffffu, v, 1); if (lane >= 1) v += t;
    t = __shfl_up_sync(0x0000ffffu, v, 2); if (lane >= 2) v += t;
    t = __shfl_up_sync(0x0000ffffu, v, 4); if (lane >= 4) v += t;
    t = __shfl_up_sync(0x0000ffffu, v, 8); if (lane >= 8) v += t;
    return v;
}

// Fused: extract_ba + Conv1D(K only, 4-tap + SiLU) + L2norm(K) + KKT(mma.sync) + FP32 solve_tril_16!
// 1 warp per chunk, 4 chunks/CTA (128 threads). Reads directly from gdn_packed [B*T, row_stride].
__global__ void kkt_solve_16_conv_bf16_kernel(
    const __nv_bfloat16* __restrict__ packed,  // [B*T, row_stride], K at offset 2048
    const __nv_bfloat16* __restrict__ conv_w,  // [6144, 4]
    const __nv_bfloat16* __restrict__ ba_buf,  // [B*T, 32] (b: 0..15, a: 16..31)
    const float* __restrict__ A_log,           // [16]
    const float* __restrict__ dt_bias,         // [16]
    __nv_bfloat16* __restrict__ M_out,         // [n_chunks, 16, 16]
    float* __restrict__ gc_out,                // [n_chunks, 16]
    float* __restrict__ beta_out,              // [n_chunks, 16]
    int T, int NT, int row_stride, int64_t n_chunks
) {
    constexpr int H = 16, D = 128, BT = 16;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t cid = (int64_t)blockIdx.x * 4 + warp_id;
    if (cid >= n_chunks) return;

    const int64_t cid_t = cid % NT;
    const int64_t bh = cid / NT;
    const int64_t b = bh >> 4;
    const int h = static_cast<int>(bh & 15);
    const int t0 = static_cast<int>(cid_t) * BT;

    __shared__ __nv_bfloat16 sK[4][BT][D];
    __shared__ float sL[4][BT][BT + 1];
    __shared__ float s_gc[4][BT];
    __shared__ float s_beta[4][BT];

    // 1. g, gc, beta directly from ba_buf [B*T, 32]
    if (lane < 16) {
        const int t = t0 + lane;
        const bool valid = (t < T);
        const int64_t row = b * T + t;
        const float b_val = valid ? __bfloat162float(ba_buf[row * 32 + h]) : 0.0f;
        const float a_val = valid ? __bfloat162float(ba_buf[row * 32 + 16 + h]) : 0.0f;
        float g = 0.0f;
        if (valid) {
            const float x = a_val + dt_bias[h];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            g = -expf(A_log[h]) * sp;
        }
        const float gc = inclusive_scan16(g, lane) * LOG2E;
        const float beta = valid ? (1.0f / (1.0f + expf(-b_val))) : 0.0f;
        s_gc[warp_id][lane] = gc;
        s_beta[warp_id][lane] = beta;
        gc_out[cid * BT + lane] = gc;
        beta_out[cid * BT + lane] = beta;
    }

    // 2. Load K [t0-3 .. t0+15] (19 rows) into registers? Easy: 4 cols/lane (32 lanes x 4 = 128 cols)!
    // Wait: 32 lanes x 4 cols = exact 128 cols! Stream t = t0..t0+15 sequentially with 3-tap halo in regs!
    // Each lane keeps ONLY 4 floats x 3 taps = 12 regs + 4x4=16 weight regs -> ZERO shared memory for raw K!
    // Even better: coalesced bf16x4 (8B) loads -> 16 lines per row (exact 256B!)!
    const int col = lane * 4;
    const int k_c = H * D + h * D + col;
    float w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_bfloat16* wp = conv_w + (int64_t)(k_c + j) * 4;
        w0[j] = __bfloat162float(wp[0]);
        w1[j] = __bfloat162float(wp[1]);
        w2[j] = __bfloat162float(wp[2]);
        w3[j] = __bfloat162float(wp[3]);
    }
    const __nv_bfloat16* pk_b = packed + (b * T) * row_stride + k_c;
    auto load4 = [&](int t) -> float4 {
        if (t < 0 || t >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
        uint2 raw = *reinterpret_cast<const uint2*>(pk_b + (int64_t)t * row_stride);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };
    float4 p0 = load4(t0 - 3), p1 = load4(t0 - 2), p2 = load4(t0 - 1);
    #pragma unroll
    for (int r = 0; r < BT; ++r) {
        const int t = t0 + r;
        const float4 p3 = load4(t);
        float c0 = silu_f(fmaf(w3[0], p3.x, fmaf(w2[0], p2.x, fmaf(w1[0], p1.x, w0[0] * p0.x))));
        float c1 = silu_f(fmaf(w3[1], p3.y, fmaf(w2[1], p2.y, fmaf(w1[1], p1.y, w0[1] * p0.y))));
        float c2 = silu_f(fmaf(w3[2], p3.z, fmaf(w2[2], p2.z, fmaf(w1[2], p1.z, w0[2] * p0.z))));
        float c3 = silu_f(fmaf(w3[3], p3.w, fmaf(w2[3], p2.w, fmaf(w1[3], p1.w, w0[3] * p0.w))));
        // Match BF16 conv output rounding before L2 norm!
        __nv_bfloat162 b01 = __floats2bfloat162_rn(c0, c1);
        __nv_bfloat162 b23 = __floats2bfloat162_rn(c2, c3);
        float2 g01 = __bfloat1622float2(b01), g23 = __bfloat1622float2(b23);
        float ss = (t < T) ? (g01.x*g01.x + g01.y*g01.y + g23.x*g23.x + g23.y*g23.y) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = (t < T) ? rsqrtf(ss + 1e-6f) : 0.0f;
        uint2 out4;
        *reinterpret_cast<__nv_bfloat162*>(&out4.x) = __floats2bfloat162_rn(g01.x * inv, g01.y * inv);
        *reinterpret_cast<__nv_bfloat162*>(&out4.y) = __floats2bfloat162_rn(g23.x * inv, g23.y * inv);
        *reinterpret_cast<uint2*>(&sK[warp_id][r][col]) = out4;
        p0 = p1; p1 = p2; p2 = p3;
    }
    __syncwarp();

    // 3. Tensor Core K @ K^T [16, 16]
    const int gid = lane >> 2, tidg = lane & 3, lc0 = tidg * 2;
    float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
    #pragma unroll
    for (int kt = 0; kt < D; kt += 16) {
        const int c0 = kt + tidg * 2, c1 = c0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[warp_id][gid][c0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[warp_id][gid + 8][c0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[warp_id][gid][c1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[warp_id][gid + 8][c1]);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, a0, a2);
        mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, a1, a3);
    }
    auto wl = [&](int r, int c, float kk) {
        if (r > c) sL[warp_id][r][c] = kk * s_beta[warp_id][r] * exp2f(s_gc[warp_id][r] - s_gc[warp_id][c]);
        else sL[warp_id][r][c] = (r == c) ? 1.0f : 0.0f;
    };
    wl(gid, lc0, d0); wl(gid, lc0+1, d1); wl(gid+8, lc0, d2); wl(gid+8, lc0+1, d3);
    wl(gid, lc0+8, e0); wl(gid, lc0+9, e1); wl(gid+8, lc0+8, e2); wl(gid+8, lc0+9, e3);
    __syncwarp();

    if (lane < 16) {
        const int c = lane;
        float m[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m[r] = (r == c) ? 1.0f : 0.0f;
        for (int r = 1; r < 16; ++r) {
            if (c < r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) sum = fmaf(sL[warp_id][r][k], m[k], sum);
                m[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) sL[warp_id][r][c] = m[r];
    }
    __syncwarp();

    __nv_bfloat16* dst = M_out + cid * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        const int r = idx >> 4, c = idx & 15;
        dst[idx] = __float2bfloat16_rn((r >= c) ? sL[warp_id][r][c] : 0.0f);
    }
}

} // namespace

extern "C" int kkt_solve_16_conv_bf16_launch(
    const void* packed, const void* conv_w, const void* ba_buf,
    const void* A_log, const void* dt_bias,
    void* M_out, void* gc_out, void* beta_out,
    int T, int NT, int row_stride, int64_t n_chunks, void* stream
) {
    if (n_chunks <= 0) return 0;
    kkt_solve_16_conv_bf16_kernel<<<static_cast<unsigned int>((n_chunks + 3) / 4), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        (const __nv_bfloat16*)packed, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)ba_buf,
        (const float*)A_log, (const float*)dt_bias,
        (__nv_bfloat16*)M_out, (float*)gc_out, (float*)beta_out,
        T, NT, row_stride, n_chunks
    );
    return static_cast<int>(cudaGetLastError());
}
"""
cu_p = Path("experiments/.build/kkt_conv25.cu")
cu_p.write_text(CUDA_SRC)
kkt_lib = load_cuda([str(cu_p)], name="kkt_conv25", extra_flags=("--ptxas-options=-v",), verbose=False)
kkt_lib.kkt_solve_16_conv_bf16_launch.restype = ctypes.c_int

@triton.jit
def _conv4_chunk_bf16(x_cur, p0, p1, p2, w0, w1, w2, w3):
    # Shift rows along BT=16 via stacked? No, simpler in Triton: load x with offsets [-3, -2, -1, 0]!
    y = x_cur * w3[None, :] + p2 * w2[None, :] + p1 * w1[None, :] + p0 * w0[None, :]
    return (y * tl.sigmoid(y)).to(tl.bfloat16)

@triton.jit
def _gdn_scan_conv_gated_q8_bt16_kernel(
    packed_ptr, conv_w_ptr, conv_state_ptr,
    M_ptr, gc_ptr, beta_ptr,
    norm_w_ptr, h64_ptr,
    oq_ptr, osc_ptr, S_out_ptr,
    T, NT,
    stride_pk_b, stride_pk_t,
    stride_oq_b, stride_oq_t,
    stride_os_b, stride_os_t,
    z_off: tl.constexpr, eps,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // H
    h = bh - b * H
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v0 = tl.arange(0, BV)
    offs_v1 = BV + tl.arange(0, BV)
    lower = t_idx[:, None] >= t_idx[None, :]
    INV_SQRT_D: tl.constexpr = 0.08838834764831845

    q_c = h * D + offs_d
    k_c = H * D + h * D + offs_d
    v0_c = 2 * H * D + h * D + offs_v0
    v1_c = 2 * H * D + h * D + offs_v1

    q_base = b * stride_pk_b + h * D + offs_d[None, :]
    k_base = q_base + H * D
    v0_base = b * stride_pk_b + 2 * H * D + h * D + offs_v0[None, :]
    v1_base = b * stride_pk_b + 2 * H * D + h * D + offs_v1[None, :]
    z0_base = b * stride_pk_b + z_off + h * D + offs_v0[None, :]
    z1_base = b * stride_pk_b + z_off + h * D + offs_v1[None, :]
    oq0_base = b * stride_oq_b + h * D + offs_v0[None, :]
    oq1_base = b * stride_oq_b + h * D + offs_v1[None, :]
    os_base = b * stride_os_b + h

    # Preload 4 conv taps for Q, K, V0, V1 (stay hot in registers for the entire sequence!)
    qw0 = tl.load(conv_w_ptr + q_c * 4 + 0).to(tl.float32)
    qw1 = tl.load(conv_w_ptr + q_c * 4 + 1).to(tl.float32)
    qw2 = tl.load(conv_w_ptr + q_c * 4 + 2).to(tl.float32)
    qw3 = tl.load(conv_w_ptr + q_c * 4 + 3).to(tl.float32)
    kw0 = tl.load(conv_w_ptr + k_c * 4 + 0).to(tl.float32)
    kw1 = tl.load(conv_w_ptr + k_c * 4 + 1).to(tl.float32)
    kw2 = tl.load(conv_w_ptr + k_c * 4 + 2).to(tl.float32)
    kw3 = tl.load(conv_w_ptr + k_c * 4 + 3).to(tl.float32)
    v0w0 = tl.load(conv_w_ptr + v0_c * 4 + 0).to(tl.float32)
    v0w1 = tl.load(conv_w_ptr + v0_c * 4 + 1).to(tl.float32)
    v0w2 = tl.load(conv_w_ptr + v0_c * 4 + 2).to(tl.float32)
    v0w3 = tl.load(conv_w_ptr + v0_c * 4 + 3).to(tl.float32)
    v1w0 = tl.load(conv_w_ptr + v1_c * 4 + 0).to(tl.float32)
    v1w1 = tl.load(conv_w_ptr + v1_c * 4 + 1).to(tl.float32)
    v1w2 = tl.load(conv_w_ptr + v1_c * 4 + 2).to(tl.float32)
    v1w3 = tl.load(conv_w_ptr + v1_c * 4 + 3).to(tl.float32)

    w0 = tl.load(norm_w_ptr + offs_v0)
    w1 = tl.load(norm_w_ptr + offs_v1)
    h64 = tl.load(h64_ptr + offs_v0[:, None] * BV + offs_v0[None, :])

    S0 = tl.zeros([D, BV], dtype=tl.float32)
    S1 = tl.zeros([D, BV], dtype=tl.float32)

    for cid_t in range(0, NT):
        cid = bh * NT + cid_t
        offs_t = cid_t * BT + t_idx
        mask_t = offs_t < T
        tm1 = offs_t - 1
        tm2 = offs_t - 2
        tm3 = offs_t - 3
        m1 = (tm1 >= 0) & (tm1 < T)
        m2 = (tm2 >= 0) & (tm2 < T)
        m3 = (tm3 >= 0) & (tm3 < T)
        r0 = offs_t[:, None] * stride_pk_t
        r1 = tm1[:, None] * stride_pk_t
        r2 = tm2[:, None] * stride_pk_t
        r3 = tm3[:, None] * stride_pk_t

        gc = tl.load(gc_ptr + cid * BT + t_idx)
        beta = tl.load(beta_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])

        e_gc = tl.math.exp2(gc)
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)
        beta_bf = beta.to(tl.bfloat16)
        e_gc_bf = e_gc.to(tl.bfloat16)

        # Inline 4-tap conv + SiLU for K (hits L1 for tm1,tm2,tm3!)
        kc0 = tl.load(packed_ptr + k_base + r0, mask=mask_t[:, None], other=0.0).to(tl.float32)
        kc1 = tl.load(packed_ptr + k_base + r1, mask=m1[:, None], other=0.0).to(tl.float32)
        kc2 = tl.load(packed_ptr + k_base + r2, mask=m2[:, None], other=0.0).to(tl.float32)
        kc3 = tl.load(packed_ptr + k_base + r3, mask=m3[:, None], other=0.0).to(tl.float32)
        ky = kc0 * kw3[None, :] + kc1 * kw2[None, :] + kc2 * kw1[None, :] + kc3 * kw0[None, :]
        kf = (ky * tl.sigmoid(ky)).to(tl.bfloat16).to(tl.float32)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)

        # Inline conv + SiLU for V0
        S0_bf = S0.to(tl.bfloat16)
        v0c0 = tl.load(packed_ptr + v0_base + r0, mask=mask_t[:, None], other=0.0).to(tl.float32)
        v0c1 = tl.load(packed_ptr + v0_base + r1, mask=m1[:, None], other=0.0).to(tl.float32)
        v0c2 = tl.load(packed_ptr + v0_base + r2, mask=m2[:, None], other=0.0).to(tl.float32)
        v0c3 = tl.load(packed_ptr + v0_base + r3, mask=m3[:, None], other=0.0).to(tl.float32)
        v0y = v0c0 * v0w3[None, :] + v0c1 * v0w2[None, :] + v0c2 * v0w1[None, :] + v0c3 * v0w0[None, :]
        v0 = (v0y * tl.sigmoid(v0y)).to(tl.bfloat16)
        u0 = tl.dot(M, v0 * beta_bf[:, None], out_dtype=tl.float32)
        vn0_bf = (u0 - tl.dot(w, S0_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        # Inline conv + SiLU for V1
        S1_bf = S1.to(tl.bfloat16)
        v1c0 = tl.load(packed_ptr + v1_base + r0, mask=mask_t[:, None], other=0.0).to(tl.float32)
        v1c1 = tl.load(packed_ptr + v1_base + r1, mask=m1[:, None], other=0.0).to(tl.float32)
        v1c2 = tl.load(packed_ptr + v1_base + r2, mask=m2[:, None], other=0.0).to(tl.float32)
        v1c3 = tl.load(packed_ptr + v1_base + r3, mask=m3[:, None], other=0.0).to(tl.float32)
        v1y = v1c0 * v1w3[None, :] + v1c1 * v1w2[None, :] + v1c2 * v1w1[None, :] + v1c3 * v1w0[None, :]
        v1 = (v1y * tl.sigmoid(v1y)).to(tl.bfloat16)
        u1 = tl.dot(M, v1 * beta_bf[:, None], out_dtype=tl.float32)
        vn1_bf = (u1 - tl.dot(w, S1_bf, out_dtype=tl.float32)).to(tl.bfloat16)

        # Inline conv + SiLU for Q
        qc0 = tl.load(packed_ptr + q_base + r0, mask=mask_t[:, None], other=0.0).to(tl.float32)
        qc1 = tl.load(packed_ptr + q_base + r1, mask=m1[:, None], other=0.0).to(tl.float32)
        qc2 = tl.load(packed_ptr + q_base + r2, mask=m2[:, None], other=0.0).to(tl.float32)
        qc3 = tl.load(packed_ptr + q_base + r3, mask=m3[:, None], other=0.0).to(tl.float32)
        qy = qc0 * qw3[None, :] + qc1 * qw2[None, :] + qc2 * qw1[None, :] + qc3 * qw0[None, :]
        qf = (qy * tl.sigmoid(qy)).to(tl.bfloat16).to(tl.float32)
        q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)

        qk = tl.dot(q_bf, tl.trans(k_bf), out_dtype=tl.float32)
        diff = tl.where(lower, gc[:, None] - gc[None, :], -float("inf"))
        attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)
        qd = q_bf * e_gc_bf[:, None]

        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])
        S0 = tl.dot(kd_t, vn0_bf, acc=S0 * cd, out_dtype=tl.float32)
        S1 = tl.dot(kd_t, vn1_bf, acc=S1 * cd, out_dtype=tl.float32)

        o0 = tl.dot(qd, S0_bf, out_dtype=tl.float32)
        o0f = tl.dot(attn, vn0_bf, acc=o0, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
        o1 = tl.dot(qd, S1_bf, out_dtype=tl.float32)
        o1f = tl.dot(attn, vn1_bf, acc=o1, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)

        ss = tl.sum(o0f * o0f + o1f * o1f, axis=1, keep_dims=True)
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)

        z0 = tl.load(packed_ptr + z0_base + r0, mask=mask_t[:, None], other=0.0).to(tl.float32)
        y0 = o0f * inv_rms * w0[None, :] * (z0 * tl.sigmoid(z0))
        z1 = tl.load(packed_ptr + z1_base + r0, mask=mask_t[:, None], other=0.0).to(tl.float32)
        y1 = o1f * inv_rms * w1[None, :] * (z1 * tl.sigmoid(z1))

        t0 = tl.dot(y0.to(tl.bfloat16), h64, out_dtype=tl.float32)
        t1 = tl.dot(y1.to(tl.bfloat16), h64, out_dtype=tl.float32)
        r0_h = t0 + t1
        r1_h = t0 - t1

        amax = tl.maximum(tl.max(tl.maximum(tl.abs(r0_h), tl.abs(r1_h)), axis=1), 1e-12)
        sc = amax * (INV_SQRT_D / 127.0)
        inv_sc = (127.0 / amax)[:, None]
        q0 = tl.clamp(tl.extra.cuda.libdevice.rint(r0_h * inv_sc), -127.0, 127.0).to(tl.int8)
        q1 = tl.clamp(tl.extra.cuda.libdevice.rint(r1_h * inv_sc), -127.0, 127.0).to(tl.int8)

        tl.store(oq_ptr + oq0_base + offs_t[:, None] * stride_oq_t, q0, mask=mask_t[:, None])
        tl.store(oq_ptr + oq1_base + offs_t[:, None] * stride_oq_t, q1, mask=mask_t[:, None])
        tl.store(osc_ptr + os_base + offs_t * stride_os_t, sc, mask=mask_t)

    # Save exact conv_state [B, 6144, 4] for this head's Q, K, V0, V1
    c_off = tl.arange(0, 4)
    ts = (T - 4) + c_off
    ms = (ts >= 0) & (ts < T)
    cs_base = b * (3 * H * D * 4)
    pk_b = b * stride_pk_b
    q_sv = tl.load(packed_ptr + pk_b + ts[:, None] * stride_pk_t + q_c[None, :], mask=ms[:, None], other=0.0)
    tl.store(conv_state_ptr + cs_base + q_c[None, :] * 4 + c_off[:, None], q_sv)
    k_sv = tl.load(packed_ptr + pk_b + ts[:, None] * stride_pk_t + k_c[None, :], mask=ms[:, None], other=0.0)
    tl.store(conv_state_ptr + cs_base + k_c[None, :] * 4 + c_off[:, None], k_sv)
    v0_sv = tl.load(packed_ptr + pk_b + ts[:, None] * stride_pk_t + v0_c[None, :], mask=ms[:, None], other=0.0)
    tl.store(conv_state_ptr + cs_base + v0_c[None, :] * 4 + c_off[:, None], v0_sv)
    v1_sv = tl.load(packed_ptr + pk_b + ts[:, None] * stride_pk_t + v1_c[None, :], mask=ms[:, None], other=0.0)
    tl.store(conv_state_ptr + cs_base + v1_c[None, :] * 4 + c_off[:, None], v1_sv)

    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v0[None, :], S0.to(S_out_ptr.dtype.element_ty))
    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v1[None, :], S1.to(S_out_ptr.dtype.element_ty))

if __name__ == "__main__":
    # Verify + benchmark vs compact21's conv1d + extract_ba + kkt + solve_tril + scan_gated_q8!
    bk_lib = load_cuda(["experiments/.build/compact21/backbone_kernels.cu"], name="bk_chk25")
    bk_lib.conv1d_prefill_strided_launch.restype = ctypes.c_int
    bk_lib.extract_ba_prefill_launch.restype = ctypes.c_int
    h64 = make_h64_sign_bf16(torch.device("cuda"))
    report = {}
    for B, T in ((8, 512), (8, 4096), (64, 512)):
        g = torch.Generator(device="cuda").manual_seed(303 + B + T)
        N = B * T
        packed = torch.randn(N, 8192, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
        conv_w = torch.randn(6144, 4, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
        ba = torch.randn(N, 32, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
        A_log = torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2 - 1.5
        dt_b = torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.3
        nw = torch.ones(128, device="cuda", dtype=torch.float32)

        qkv_c = torch.empty(B, T, 6144, device="cuda", dtype=torch.bfloat16)
        b_buf = torch.empty(B, T, 16, device="cuda", dtype=torch.bfloat16)
        a_buf = torch.empty(B, T, 16, device="cuda", dtype=torch.bfloat16)
        cs_ref = torch.empty(B, 6144, 4, device="cuda", dtype=torch.bfloat16)
        oq_ref = torch.empty(N, 2048, device="cuda", dtype=torch.int8)
        os_ref = torch.empty(N, 16, device="cuda", dtype=torch.float32)
        S_ref = torch.empty(B, 16, 128, 128, device="cuda", dtype=torch.float16)

        NT = triton.cdiv(T, 16)
        nc = B * 16 * NT
        M_f = torch.empty((nc, 16, 16), device="cuda", dtype=torch.bfloat16)
        gc_f = torch.empty((nc, 16), device="cuda", dtype=torch.float32)
        be_f = torch.empty((nc, 16), device="cuda", dtype=torch.float32)
        cs_fus = torch.empty_like(cs_ref)
        oq_fus = torch.empty_like(oq_ref)
        os_fus = torch.empty_like(os_ref)
        S_fus = torch.empty_like(S_ref)

        def run_orig():
            bk_lib.conv1d_prefill_strided_launch(ptr(packed), ptr(conv_w), ptr(qkv_c), ptr(cs_ref), B, T, 6144, 8192, stream())
            bk_lib.extract_ba_prefill_launch(ptr(ba), ptr(b_buf), ptr(a_buf), ctypes.c_int64(N), 32, 0, 16, stream())
            gdn_prefill_fused_gated_q8(qkv_c, a_buf, b_buf, A_log, dt_b, packed, nw, h64, oq_ref, os_ref, S_ref, 6144, 1e-6)

        def run_fus():
            assert kkt_lib.kkt_solve_16_conv_bf16_launch(
                ptr(packed), ptr(conv_w), ptr(ba), ptr(A_log), ptr(dt_b),
                ptr(M_f), ptr(gc_f), ptr(be_f), T, NT, 8192, ctypes.c_int64(nc), stream()
            ) == 0
            _gdn_scan_conv_gated_q8_bt16_kernel[(B * 16,)](
                packed, conv_w, cs_fus, M_f, gc_f, be_f, nw, h64, oq_fus, os_fus, S_fus,
                T, NT, T * 8192, 8192, T * 2048, 2048, T * 16, 16,
                z_off=6144, eps=1e-6, H=16, D=128, BT=16, BV=64, num_warps=4, num_stages=2,
            )

        run_orig(); run_fus(); torch.cuda.synchronize()
        assert torch.equal(cs_ref, cs_fus), "conv_state not bit-exact!"
        s_rel = ((S_ref.float() - S_fus.float()).norm() / S_ref.float().norm()).item()
        dq = (oq_ref.int() - oq_fus.int()).abs().max().item()
        ds_sc = (os_ref - os_fus).abs().max().item()
        assert s_rel < 5e-3 and dq <= 2, (B, T, s_rel, dq, ds_sc)

        t_o, t_f = [], []
        flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
        for it in range(10):
            for mode in (("o", "f") if it % 2 else ("f", "o")):
                flush.zero_()
                e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                e0.record(); (run_orig if mode == "o" else run_fus)(); e1.record(); e1.synchronize()
                if it >= 2: (t_o if mode == "o" else t_f).append(e0.elapsed_time(e1))
        mo, mf = median(t_o), median(t_f)
        report[f"B{B}_T{T}"] = {"orig_med": mo, "fus_med": mf, "speedup": mo / mf, "s_rel": s_rel, "dq": dq}
        print(f"CONV+GDN B{B:2d}_T{T:4d}: orig={mo:.4f} ms  fus={mf:.4f} ms  sp={mo/mf:.3f}x  "
              f"18L_save={(mo-mf)*18:.2f} ms  sRel={s_rel:.2e} maxDq={dq}", flush=True)
        del flush
    Path("experiments/results/fused_conv_gdn25.json").write_text(json.dumps(report, indent=2) + "\n")
