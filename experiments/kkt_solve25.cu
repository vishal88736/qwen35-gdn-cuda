#include <cuda_bf16.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr float LOG2E = 1.4426950408889634f;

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

// Compute inclusive prefix sum over 16 lanes (0..15) inside a half-warp (must use 0x0000ffffu!).
__device__ __forceinline__ float inclusive_scan16(float v, int lane) {
    float t;
    t = __shfl_up_sync(0x0000ffffu, v, 1); if (lane >= 1) v += t;
    t = __shfl_up_sync(0x0000ffffu, v, 2); if (lane >= 2) v += t;
    t = __shfl_up_sync(0x0000ffffu, v, 4); if (lane >= 4) v += t;
    t = __shfl_up_sync(0x0000ffffu, v, 8); if (lane >= 8) v += t;
    return v;
}

__device__ __forceinline__ float softplus_g_beta(
    float a_val, float dt_h, float neg_exp_A, bool valid
) {
    if (!valid) return 0.0f;
    const float x = a_val + dt_h;
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    return neg_exp_A * sp;
}

// =============================================================================
// Fused KKT + solve_tril for BT=16: 1 warp per 16x16 chunk, 4 chunks/CTA (128 threads)
// Uses Tensor Core mma.sync.m16n8k16 directly on normalized K (a0..a3 == b0..b1)!
// Eliminates writing+reading A[n_chunks,16,16] AND eliminates BF16 round-trip before solve_tril!
// =============================================================================
__global__ void kkt_solve_16_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [B, T, 6144]
    const __nv_bfloat16* __restrict__ a_in, // [B, T, 16]
    const __nv_bfloat16* __restrict__ b_in, // [B, T, 16]
    const float* __restrict__ A_log,        // [16]
    const float* __restrict__ dt_bias,      // [16]
    __nv_bfloat16* __restrict__ M_out,      // [B*H*NT, 16, 16]
    float* __restrict__ gc_out,             // [B*H*NT, 16]
    float* __restrict__ beta_out,           // [B*H*NT, 16]
    int T, int NT,
    int64_t stride_qkv_b, int64_t stride_qkv_t,
    int64_t stride_ab_b, int64_t stride_ab_t,
    int64_t n_chunks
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

    // 1. Compute g, gc, beta with warp shuffle scan (lanes 0..15)
    if (lane < 16) {
        const int t = t0 + lane;
        const bool valid = (t < T);
        const int64_t ab_idx = b * stride_ab_b + t * stride_ab_t + h;
        const float a_val = valid ? __bfloat162float(a_in[ab_idx]) : 0.0f;
        const float b_val = valid ? __bfloat162float(b_in[ab_idx]) : 0.0f;
        const float neg_exp_A = -expf(A_log[h]);
        const float g = softplus_g_beta(a_val, dt_bias[h], neg_exp_A, valid);
        const float gc = inclusive_scan16(g, lane) * LOG2E;
        const float beta = valid ? (1.0f / (1.0f + expf(-b_val))) : 0.0f;
        s_gc[warp_id][lane] = gc;
        s_beta[warp_id][lane] = beta;
        gc_out[cid * BT + lane] = gc;
        beta_out[cid * BT + lane] = beta;
    }

    // 2. Load K [16, 128] -> L2 normalize per row in FP32 -> store bf16 in sK
    // 32 lanes = 16 rows x 2 half-rows -> actually 16 rows, 1 row per 2 lanes (64 elems? wait:
    // Better: 16 rows, 2 half-warps = 2 rows/iter x 8 iters! Each half-warp = 16 lanes x 8 elems = 128!)
    const int hw = lane >> 4;     // 0 or 1
    const int gl = lane & 15;     // 0..15
    const int64_t k_base = b * stride_qkv_b + H * D + h * D;
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        const int r = ri * 2 + hw;
        const int t = t0 + r;
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (t < T) {
            const uint4 raw = *reinterpret_cast<const uint4*>(qkv + k_base + (int64_t)t * stride_qkv_t + gl * 8);
            const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(bp[j]);
                vals[2 * j] = f.x; vals[2 * j + 1] = f.y;
                ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            }
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        const float inv = (t < T) ? rsqrtf(ss + 1e-6f) : 0.0f;
        uint4 out_k;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_k);
        #pragma unroll
        for (int j = 0; j < 4; ++j) op[j] = __floats2bfloat162_rn(vals[2 * j] * inv, vals[2 * j + 1] * inv);
        *reinterpret_cast<uint4*>(&sK[warp_id][r][gl * 8]) = out_k;
    }
    __syncwarp();

    // 3. Tensor Core K @ K^T [16, 16] into FP32 registers (dL: cols 0..7, dR: cols 8..15)
    // Only strictly lower triangle is needed -> dR only needs lower-right 8x8!
    const int gid = lane >> 2;        // 0..7
    const int tidg = lane & 3;        // 0..3
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
    #pragma unroll
    for (int kt = 0; kt < D; kt += 16) {
        const int c0 = kt + tidg * 2;
        const int c1 = c0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[warp_id][gid][c0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[warp_id][gid + 8][c0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[warp_id][gid][c1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[warp_id][gid + 8][c1]);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, a0, a2);
        mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, a1, a3);
    }

    // 4. Scale strictly lower entries by beta[r] * exp2(gc[r] - gc[c]) directly into sL FP32
    auto write_l = [&](int r, int c, float kk) {
        if (r > c) {
            const float diff = s_gc[warp_id][r] - s_gc[warp_id][c];
            sL[warp_id][r][c] = kk * s_beta[warp_id][r] * exp2f(diff);
        } else {
            sL[warp_id][r][c] = (r == c) ? 1.0f : 0.0f;
        }
    };
    const int lc0 = tidg * 2;
    write_l(gid,     lc0,     d0);
    write_l(gid,     lc0 + 1, d1);
    write_l(gid + 8, lc0,     d2);
    write_l(gid + 8, lc0 + 1, d3);
    write_l(gid,     lc0 + 8, e0);
    write_l(gid,     lc0 + 9, e1);
    write_l(gid + 8, lc0 + 8, e2);
    write_l(gid + 8, lc0 + 9, e3);
    __syncwarp();

    // 5. Invert 16x16 unit lower triangular matrix in-place (identical to solve_tril_16_bf16_kernel!)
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

    // 6. Store M_out [16, 16] bf16
    __nv_bfloat16* dst = M_out + cid * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        const int r = idx >> 4;
        const int c = idx & 15;
        dst[idx] = __float2bfloat16_rn((r >= c) ? sL[warp_id][r][c] : 0.0f);
    }
}

// =============================================================================
// Fused KKT + solve_tril for BT=32: 1 block = 64 threads (2 warps) per 32x32 chunk!
// Shared: sK[32][128] bf16 (8 KB) + sL[32][33] fp32 (4.2 KB) + sT[16][17] fp32 (1.1 KB) = 13.3 KB!
// =============================================================================
__global__ void kkt_solve_32_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ M_out,
    float* __restrict__ gc_out,
    float* __restrict__ beta_out,
    int T, int NT,
    int64_t stride_qkv_b, int64_t stride_qkv_t,
    int64_t stride_ab_b, int64_t stride_ab_t,
    int64_t n_chunks
) {
    constexpr int H = 16, D = 128, BT = 32;
    const int64_t cid = blockIdx.x;
    if (cid >= n_chunks) return;
    const int tid = threadIdx.x;     // 0..63
    const int warp_id = tid >> 5;    // 0 or 1
    const int lane = tid & 31;       // 0..31

    const int64_t cid_t = cid % NT;
    const int64_t bh = cid / NT;
    const int64_t b = bh >> 4;
    const int h = static_cast<int>(bh & 15);
    const int t0 = static_cast<int>(cid_t) * BT;

    __shared__ __nv_bfloat16 sK[BT][D];
    __shared__ float sL[BT][BT + 1];
    __shared__ float sT[16][17];
    __shared__ float s_gc[BT];
    __shared__ float s_beta[BT];

    // 1. Warp 0 computes gc & beta over 32 steps
    if (warp_id == 0) {
        const int t = t0 + lane;
        const bool valid = (t < T);
        const int64_t ab_idx = b * stride_ab_b + t * stride_ab_t + h;
        const float a_val = valid ? __bfloat162float(a_in[ab_idx]) : 0.0f;
        const float b_val = valid ? __bfloat162float(b_in[ab_idx]) : 0.0f;
        float g = softplus_g_beta(a_val, dt_bias[h], -expf(A_log[h]), valid);
        float tmp;
        tmp = __shfl_up_sync(0xffffffffu, g, 1);  if (lane >= 1)  g += tmp;
        tmp = __shfl_up_sync(0xffffffffu, g, 2);  if (lane >= 2)  g += tmp;
        tmp = __shfl_up_sync(0xffffffffu, g, 4);  if (lane >= 4)  g += tmp;
        tmp = __shfl_up_sync(0xffffffffu, g, 8);  if (lane >= 8)  g += tmp;
        tmp = __shfl_up_sync(0xffffffffu, g, 16); if (lane >= 16) g += tmp;
        const float gc = g * LOG2E;
        const float beta = valid ? (1.0f / (1.0f + expf(-b_val))) : 0.0f;
        s_gc[lane] = gc;
        s_beta[lane] = beta;
        gc_out[cid * BT + lane] = gc;
        beta_out[cid * BT + lane] = beta;
    }

    // 2. Load & L2-normalize K [32, 128]: 4 half-warps (16 lanes each), 8 rows per half-warp
    const int hw_id = tid >> 4;  // 0..3
    const int gl = tid & 15;     // 0..15
    const int64_t k_base = b * stride_qkv_b + H * D + h * D;
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        const int r = ri * 4 + hw_id;
        const int t = t0 + r;
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (t < T) {
            const uint4 raw = *reinterpret_cast<const uint4*>(qkv + k_base + (int64_t)t * stride_qkv_t + gl * 8);
            const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(bp[j]);
                vals[2 * j] = f.x; vals[2 * j + 1] = f.y;
                ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            }
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        const float inv = (t < T) ? rsqrtf(ss + 1e-6f) : 0.0f;
        uint4 out_k;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_k);
        #pragma unroll
        for (int j = 0; j < 4; ++j) op[j] = __floats2bfloat162_rn(vals[2 * j] * inv, vals[2 * j + 1] * inv);
        *reinterpret_cast<uint4*>(&sK[r][gl * 8]) = out_k;
    }
    __syncthreads();

    // 3. Tensor Core K @ K^T [32, 32] lower-triangular tiles (warp 0: diag 16x16s; warp 1: lower-left 16x16)
    const int gid = lane >> 2;
    const int tidg = lane & 3;
    const int lc0 = tidg * 2;
    auto write_l = [&](int r, int c, float kk) {
        if (r > c) sL[r][c] = kk * s_beta[r] * exp2f(s_gc[r] - s_gc[c]);
        else sL[r][c] = (r == c) ? 1.0f : 0.0f;
    };
    if (warp_id == 0) {
        // Compute top-left [0..15, 0..15] and bottom-right [16..31, 16..31]
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        float f0=0,f1=0,f2=0,f3=0, g0=0,g1=0,g2=0,g3=0;
        #pragma unroll
        for (int kt = 0; kt < D; kt += 16) {
            const int c0 = kt + tidg * 2, c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[gid][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[gid][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c1]);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, a0, a2);
            mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, a1, a3);
            a0 = *reinterpret_cast<const uint32_t*>(&sK[16 + gid][c0]);
            a1 = *reinterpret_cast<const uint32_t*>(&sK[24 + gid][c0]);
            a2 = *reinterpret_cast<const uint32_t*>(&sK[16 + gid][c1]);
            a3 = *reinterpret_cast<const uint32_t*>(&sK[24 + gid][c1]);
            mma_m16n8k16_bf16(f0, f1, f2, f3, a0, a1, a2, a3, a0, a2);
            mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, a1, a3);
        }
        write_l(gid, lc0, d0); write_l(gid, lc0+1, d1); write_l(gid+8, lc0, d2); write_l(gid+8, lc0+1, d3);
        write_l(gid, lc0+8, e0); write_l(gid, lc0+9, e1); write_l(gid+8, lc0+8, e2); write_l(gid+8, lc0+9, e3);
        write_l(16+gid, 16+lc0, f0); write_l(16+gid, 16+lc0+1, f1); write_l(24+gid, 16+lc0, f2); write_l(24+gid, 16+lc0+1, f3);
        write_l(16+gid, 24+lc0, g0); write_l(16+gid, 24+lc0+1, g1); write_l(24+gid, 24+lc0, g2); write_l(24+gid, 24+lc0+1, g3);
    } else {
        // Compute lower-left [16..31, 0..15]
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll
        for (int kt = 0; kt < D; kt += 16) {
            const int c0 = kt + tidg * 2, c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[16 + gid][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[24 + gid][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[16 + gid][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[24 + gid][c1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[gid][c0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[gid][c1]);
            uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c0]);
            uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c1]);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b2, b3);
        }
        write_l(16+gid, lc0, d0); write_l(16+gid, lc0+1, d1); write_l(24+gid, lc0, d2); write_l(24+gid, lc0+1, d3);
        write_l(16+gid, lc0+8, e0); write_l(16+gid, lc0+9, e1); write_l(24+gid, lc0+8, e2); write_l(24+gid, lc0+9, e3);
    }
    __syncthreads();

    // 4. Invert both 16x16 diagonal blocks in parallel
    if (lane < 16) {
        const int base = warp_id * 16;
        const int c = lane;
        float m[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m[r] = (r == c) ? 1.0f : 0.0f;
        for (int r = 1; r < 16; ++r) {
            if (c < r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) sum = fmaf(sL[base + r][base + k], m[k], sum);
                m[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) sL[base + r][base + c] = m[r];
    }
    __syncthreads();

    // 5. Merge 16x16 -> 32x32 (2x2 register tile)
    const int r0 = (tid >> 3) * 2;
    const int c0 = (tid & 7) * 2;
    float a00=0,a01=0,a10=0,a11=0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float u0 = sL[16+r0][k], u1 = sL[16+r0+1][k];
        const float v0 = sL[k][c0], v1 = sL[k][c0+1];
        a00 = fmaf(u0,v0,a00); a01 = fmaf(u0,v1,a01); a10 = fmaf(u1,v0,a10); a11 = fmaf(u1,v1,a11);
    }
    sT[r0][c0]=a00; sT[r0][c0+1]=a01; sT[r0+1][c0]=a10; sT[r0+1][c0+1]=a11;
    __syncthreads();
    a00=a01=a10=a11=0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float u0 = sL[16+r0][16+k], u1 = sL[16+r0+1][16+k];
        const float v0 = sT[k][c0], v1 = sT[k][c0+1];
        a00 = fmaf(u0,v0,a00); a01 = fmaf(u0,v1,a01); a10 = fmaf(u1,v0,a10); a11 = fmaf(u1,v1,a11);
    }
    sL[16+r0][c0]=-a00; sL[16+r0][c0+1]=-a01; sL[16+r0+1][c0]=-a10; sL[16+r0+1][c0+1]=-a11;
    __syncthreads();

    // 6. Store M_out [32, 32] bf16 vectorized
    __nv_bfloat16* dst = M_out + cid * 1024;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx8 = tid + i * 64;
        const int r = idx8 >> 2;
        const int cc = (idx8 & 3) * 8;
        uint4 vec;
        auto* p = reinterpret_cast<__nv_bfloat162*>(&vec);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = cc + 2 * k;
            p[k] = __floats2bfloat162_rn((r >= c) ? sL[r][c] : 0.0f, (r >= c + 1) ? sL[r][c + 1] : 0.0f);
        }
        *reinterpret_cast<uint4*>(dst + idx8 * 8) = vec;
    }
}

// =============================================================================
// Fused KKT + solve_tril for BT=64: 1 block = 128 threads (4 warps) per 64x64 chunk!
// Shared: sK[64][128] bf16 (16 KB) + sL[64][65] fp32 (16.6 KB) + sT[32][33] fp32 (4.2 KB) = 37 KB!
// =============================================================================
__global__ void kkt_solve_64_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ M_out,
    float* __restrict__ gc_out,
    float* __restrict__ beta_out,
    int T, int NT,
    int64_t stride_qkv_b, int64_t stride_qkv_t,
    int64_t stride_ab_b, int64_t stride_ab_t,
    int64_t n_chunks
) {
    constexpr int H = 16, D = 128, BT = 64;
    const int64_t cid = blockIdx.x;
    if (cid >= n_chunks) return;
    const int tid = threadIdx.x;     // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane = tid & 31;       // 0..31

    const int64_t cid_t = cid % NT;
    const int64_t bh = cid / NT;
    const int64_t b = bh >> 4;
    const int h = static_cast<int>(bh & 15);
    const int t0 = static_cast<int>(cid_t) * BT;

    __shared__ __nv_bfloat16 sK[BT][D];
    __shared__ float sL[BT][BT + 1];
    __shared__ float sT[32][33];
    __shared__ float s_gc[BT];
    __shared__ float s_beta[BT];
    __shared__ float s_gsum0;

    // 1. Warp 0 computes gc & beta over 64 steps (2 halves of 32)
    if (warp_id == 0) {
        const float neg_exp_A = -expf(A_log[h]);
        const float dt_h = dt_bias[h];
        float g_off = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int i = half * 32 + lane;
            const int t = t0 + i;
            const bool valid = (t < T);
            const int64_t ab_idx = b * stride_ab_b + t * stride_ab_t + h;
            const float a_val = valid ? __bfloat162float(a_in[ab_idx]) : 0.0f;
            const float b_val = valid ? __bfloat162float(b_in[ab_idx]) : 0.0f;
            float g = softplus_g_beta(a_val, dt_h, neg_exp_A, valid);
            float tmp;
            tmp = __shfl_up_sync(0xffffffffu, g, 1);  if (lane >= 1)  g += tmp;
            tmp = __shfl_up_sync(0xffffffffu, g, 2);  if (lane >= 2)  g += tmp;
            tmp = __shfl_up_sync(0xffffffffu, g, 4);  if (lane >= 4)  g += tmp;
            tmp = __shfl_up_sync(0xffffffffu, g, 8);  if (lane >= 8)  g += tmp;
            tmp = __shfl_up_sync(0xffffffffu, g, 16); if (lane >= 16) g += tmp;
            const float gc = (g + g_off) * LOG2E;
            const float beta = valid ? (1.0f / (1.0f + expf(-b_val))) : 0.0f;
            s_gc[i] = gc;
            s_beta[i] = beta;
            gc_out[cid * BT + i] = gc;
            beta_out[cid * BT + i] = beta;
            g_off += __shfl_sync(0xffffffffu, g, 31);
        }
    }
    (void)s_gsum0;

    // 2. Load & L2-normalize K [64, 128]: 8 half-warps, 8 rows per half-warp
    const int hw_id = tid >> 4;  // 0..7
    const int gl = tid & 15;     // 0..15
    const int64_t k_base = b * stride_qkv_b + H * D + h * D;
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        const int r = ri * 8 + hw_id;
        const int t = t0 + r;
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (t < T) {
            const uint4 raw = *reinterpret_cast<const uint4*>(qkv + k_base + (int64_t)t * stride_qkv_t + gl * 8);
            const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(bp[j]);
                vals[2 * j] = f.x; vals[2 * j + 1] = f.y;
                ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            }
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        const float inv = (t < T) ? rsqrtf(ss + 1e-6f) : 0.0f;
        uint4 out_k;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_k);
        #pragma unroll
        for (int j = 0; j < 4; ++j) op[j] = __floats2bfloat162_rn(vals[2 * j] * inv, vals[2 * j + 1] * inv);
        *reinterpret_cast<uint4*>(&sK[r][gl * 8]) = out_k;
    }
    __syncthreads();

    // 3. Tensor Core K @ K^T [64, 64] lower-triangular 16x16 tiles (10 tiles over 4 warps!)
    // Tile mapping (tr, tc) with tr >= tc:
    //   warp 0: (0,0), (1,1), (2,2)
    //   warp 1: (3,3), (1,0), (3,2)
    //   warp 2: (2,0), (2,1)
    //   warp 3: (3,0), (3,1)
    const int gid = lane >> 2;
    const int tidg = lane & 3;
    const int lc0 = tidg * 2;
    auto write_l = [&](int r, int c, float kk) {
        if (r > c) sL[r][c] = kk * s_beta[r] * exp2f(s_gc[r] - s_gc[c]);
        else sL[r][c] = (r == c) ? 1.0f : 0.0f;
    };
    auto compute_tile = [&](int tr, int tc) {
        const int r0 = tr * 16, c0_t = tc * 16;
        float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0;
        #pragma unroll
        for (int kt = 0; kt < D; kt += 16) {
            const int c0 = kt + tidg * 2, c1 = c0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[r0 + gid][c0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[r0 + gid + 8][c0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[r0 + gid][c1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[r0 + gid + 8][c1]);
            if (tr == tc) {
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, a0, a2);
                mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, a1, a3);
            } else {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[c0_t + gid][c0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[c0_t + gid][c1]);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sK[c0_t + gid + 8][c0]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sK[c0_t + gid + 8][c1]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b2, b3);
            }
        }
        write_l(r0+gid, c0_t+lc0, d0); write_l(r0+gid, c0_t+lc0+1, d1);
        write_l(r0+gid+8, c0_t+lc0, d2); write_l(r0+gid+8, c0_t+lc0+1, d3);
        write_l(r0+gid, c0_t+lc0+8, e0); write_l(r0+gid, c0_t+lc0+9, e1);
        write_l(r0+gid+8, c0_t+lc0+8, e2); write_l(r0+gid+8, c0_t+lc0+9, e3);
    };
    if (warp_id == 0)      { compute_tile(0,0); compute_tile(1,1); compute_tile(2,2); }
    else if (warp_id == 1) { compute_tile(3,3); compute_tile(1,0); compute_tile(3,2); }
    else if (warp_id == 2) { compute_tile(2,0); compute_tile(2,1); }
    else                   { compute_tile(3,0); compute_tile(3,1); }
    __syncthreads();

    // 4. Invert 4 x 16x16 diagonal blocks in parallel
    if (lane < 16) {
        const int base = warp_id * 16;
        const int c = lane;
        float m[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m[r] = (r == c) ? 1.0f : 0.0f;
        for (int r = 1; r < 16; ++r) {
            if (c < r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) sum = fmaf(sL[base + r][base + k], m[k], sum);
                m[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) sL[base + r][base + c] = m[r];
    }
    __syncthreads();

    // 5. Merge pairs 16x16 -> 32x32
    {
        const int pair = tid >> 6;
        const int ltid = tid & 63;
        const int off = pair * 32;
        const int t_row = pair * 16;
        const int r0 = (ltid >> 3) * 2;
        const int c0 = (ltid & 7) * 2;
        float a00=0,a01=0,a10=0,a11=0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float u0=sL[off+16+r0][off+k], u1=sL[off+16+r0+1][off+k];
            const float v0=sL[off+k][off+c0], v1=sL[off+k][off+c0+1];
            a00=fmaf(u0,v0,a00); a01=fmaf(u0,v1,a01); a10=fmaf(u1,v0,a10); a11=fmaf(u1,v1,a11);
        }
        sT[t_row+r0][c0]=a00; sT[t_row+r0][c0+1]=a01; sT[t_row+r0+1][c0]=a10; sT[t_row+r0+1][c0+1]=a11;
        __syncthreads();
        a00=a01=a10=a11=0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float u0=sL[off+16+r0][off+16+k], u1=sL[off+16+r0+1][off+16+k];
            const float v0=sT[t_row+k][c0], v1=sT[t_row+k][c0+1];
            a00=fmaf(u0,v0,a00); a01=fmaf(u0,v1,a01); a10=fmaf(u1,v0,a10); a11=fmaf(u1,v1,a11);
        }
        sL[off+16+r0][off+c0]=-a00; sL[off+16+r0][off+c0+1]=-a01;
        sL[off+16+r0+1][off+c0]=-a10; sL[off+16+r0+1][off+c0+1]=-a11;
        __syncthreads();
    }

    // 6. Merge 32x32 -> 64x64 (2x4 register tile)
    {
        const int r0 = (tid >> 3) * 2;
        const int c0 = (tid & 7) * 4;
        float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float u0=sL[32+r0][k], u1=sL[32+r0+1][k];
            const float b0=sL[k][c0], b1=sL[k][c0+1], b2=sL[k][c0+2], b3=sL[k][c0+3];
            a0[0]=fmaf(u0,b0,a0[0]); a0[1]=fmaf(u0,b1,a0[1]); a0[2]=fmaf(u0,b2,a0[2]); a0[3]=fmaf(u0,b3,a0[3]);
            a1[0]=fmaf(u1,b0,a1[0]); a1[1]=fmaf(u1,b1,a1[1]); a1[2]=fmaf(u1,b2,a1[2]); a1[3]=fmaf(u1,b3,a1[3]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) { sT[r0][c0+j]=a0[j]; sT[r0+1][c0+j]=a1[j]; }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 4; ++j) { a0[j]=0; a1[j]=0; }
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float u0=sL[32+r0][32+k], u1=sL[32+r0+1][32+k];
            const float b0=sT[k][c0], b1=sT[k][c0+1], b2=sT[k][c0+2], b3=sT[k][c0+3];
            a0[0]=fmaf(u0,b0,a0[0]); a0[1]=fmaf(u0,b1,a0[1]); a0[2]=fmaf(u0,b2,a0[2]); a0[3]=fmaf(u0,b3,a0[3]);
            a1[0]=fmaf(u1,b0,a1[0]); a1[1]=fmaf(u1,b1,a1[1]); a1[2]=fmaf(u1,b2,a1[2]); a1[3]=fmaf(u1,b3,a1[3]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) { sL[32+r0][c0+j]=-a0[j]; sL[32+r0+1][c0+j]=-a1[j]; }
        __syncthreads();
    }

    // 7. Store M_out [64, 64] bf16 vectorized
    __nv_bfloat16* dst = M_out + cid * 4096;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx8 = tid + i * 128;
        const int r = idx8 >> 3;
        const int cc = (idx8 & 7) * 8;
        uint4 vec;
        auto* p = reinterpret_cast<__nv_bfloat162*>(&vec);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = cc + 2 * k;
            p[k] = __floats2bfloat162_rn((r >= c) ? sL[r][c] : 0.0f, (r >= c + 1) ? sL[r][c + 1] : 0.0f);
        }
        *reinterpret_cast<uint4*>(dst + idx8 * 8) = vec;
    }
}

} // namespace

extern "C" int kkt_solve_16_bf16_launch(
    const void* qkv, const void* a_in, const void* b_in, const void* A_log, const void* dt_bias,
    void* M_out, void* gc_out, void* beta_out,
    int T, int NT, int64_t sqb, int64_t sqt, int64_t sab, int64_t sat, int64_t n_chunks, void* stream
) {
    if (n_chunks <= 0) return 0;
    kkt_solve_16_bf16_kernel<<<static_cast<unsigned int>((n_chunks + 3) / 4), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(qkv), static_cast<const __nv_bfloat16*>(a_in),
        static_cast<const __nv_bfloat16*>(b_in), static_cast<const float*>(A_log),
        static_cast<const float*>(dt_bias), static_cast<__nv_bfloat16*>(M_out),
        static_cast<float*>(gc_out), static_cast<float*>(beta_out),
        T, NT, sqb, sqt, sab, sat, n_chunks
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int kkt_solve_32_bf16_launch(
    const void* qkv, const void* a_in, const void* b_in, const void* A_log, const void* dt_bias,
    void* M_out, void* gc_out, void* beta_out,
    int T, int NT, int64_t sqb, int64_t sqt, int64_t sab, int64_t sat, int64_t n_chunks, void* stream
) {
    if (n_chunks <= 0) return 0;
    kkt_solve_32_bf16_kernel<<<static_cast<unsigned int>(n_chunks), 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(qkv), static_cast<const __nv_bfloat16*>(a_in),
        static_cast<const __nv_bfloat16*>(b_in), static_cast<const float*>(A_log),
        static_cast<const float*>(dt_bias), static_cast<__nv_bfloat16*>(M_out),
        static_cast<float*>(gc_out), static_cast<float*>(beta_out),
        T, NT, sqb, sqt, sab, sat, n_chunks
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int kkt_solve_64_bf16_launch(
    const void* qkv, const void* a_in, const void* b_in, const void* A_log, const void* dt_bias,
    void* M_out, void* gc_out, void* beta_out,
    int T, int NT, int64_t sqb, int64_t sqt, int64_t sab, int64_t sat, int64_t n_chunks, void* stream
) {
    if (n_chunks <= 0) return 0;
    kkt_solve_64_bf16_kernel<<<static_cast<unsigned int>(n_chunks), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(qkv), static_cast<const __nv_bfloat16*>(a_in),
        static_cast<const __nv_bfloat16*>(b_in), static_cast<const float*>(A_log),
        static_cast<const float*>(dt_bias), static_cast<__nv_bfloat16*>(M_out),
        static_cast<float*>(gc_out), static_cast<float*>(beta_out),
        T, NT, sqb, sqt, sab, sat, n_chunks
    );
    return static_cast<int>(cudaGetLastError());
}
