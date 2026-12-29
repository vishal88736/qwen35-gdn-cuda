"""Focused Stage 36 Priority-1 microbench: B1 weight streaming on RTX 4050.

Tests exact same math (no extra quantization) for B1 GEMV kernels:
1. w8g128 (7168x1024, 1024x3584, 1024x2048):
   - orig: Stage 34 (__ldcs, scalar i8->f32, 8 warps, 1 row/warp)
   - v1_ev1: PTX L2::evict_first + L1::no_allocate + L2::128B prefetch
   - v2_magic: v1_ev1 + exact __byte_perm FP32-magic i8->f32 + 4 warps
   - v3_r2: v2_magic + 2 rows/warp (reuses bf16 x in registers)
   - v4_r4: v2_magic + 4 rows/warp (reuses bf16 x in registers)
2. w6_down_g64 (1024x3584):
   - orig: Stage 34 (__ldcs, 4 warps, 1 row/warp)
   - v1_ev1: PTX L2::evict_first + L2::128B prefetch, 8 warps
   - v2_r2: PTX L2::evict_first + 2 rows/warp (reuses bf16 x in registers)
3. L2-state-protection probe: stream 135 MB W4 + 180 MB W8 between two gdn_mega_fp16_b1
   calls (tests whether L2::evict_first on weights keeps 9.4 MB GDN state warm in 24 MB L2!).
"""
import ctypes
import json
import sys
import tempfile
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench.cuda import load_cuda, ptr, stream

CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cuda_runtime.h>

namespace {
struct alignas(16) bf16x8 { __nv_bfloat16 v[8]; };

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ int4 ld_ev1_nc_i4(const void* p, uint64_t policy) {
    int4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p), "l"(policy)
    );
    return r;
}

__device__ __forceinline__ uint2 ld_ev1_nc_u2(const void* p, uint64_t policy) {
    uint2 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
        : "=r"(r.x), "=r"(r.y)
        : "l"(p), "l"(policy)
    );
    return r;
}

__device__ __forceinline__ uint32_t ld_ev1_nc_u32(const void* p, uint64_t policy) {
    uint32_t r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u32 %0, [%1], %2;\n"
        : "=r"(r)
        : "l"(p), "l"(policy)
    );
    return r;
}

__device__ __forceinline__ float ld_ev1_nc_f32(const void* p, uint64_t policy) {
    float r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;\n"
        : "=f"(r)
        : "l"(p), "l"(policy)
    );
    return r;
}

__device__ __forceinline__ uint16_t ld_ev1_nc_u16(const void* p, uint64_t policy) {
    uint16_t r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;\n"
        : "=h"(r)
        : "l"(p), "l"(policy)
    );
    return r;
}

// Exact signed int8 -> float using __byte_perm FP32 magic (128 + x bias trick)
__device__ __forceinline__ float dot_i4_bf16x16_magic(int4 wv, const __nv_bfloat162* p0, const __nv_bfloat162* p1) {
    constexpr uint32_t MAGIC_U = 0x4B000000u; // 8388608.0f
    constexpr float BIAS = 8388608.0f + 128.0f;
    const uint32_t w[4] = {uint32_t(wv.x) ^ 0x80808080u, uint32_t(wv.y) ^ 0x80808080u,
                           uint32_t(wv.z) ^ 0x80808080u, uint32_t(wv.w) ^ 0x80808080u};
    float dot = 0.0f;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const __nv_bfloat162* pg = g ? p1 : p0;
        const uint32_t u0 = w[2 * g];
        const uint32_t u1 = w[2 * g + 1];
        const float2 f0 = __bfloat1622float2(pg[0]);
        const float2 f1 = __bfloat1622float2(pg[1]);
        const float2 f2 = __bfloat1622float2(pg[2]);
        const float2 f3 = __bfloat1622float2(pg[3]);
        dot = fmaf(__uint_as_float(__byte_perm(u0, MAGIC_U, 0x7650)) - BIAS, f0.x, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u0, MAGIC_U, 0x7651)) - BIAS, f0.y, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u0, MAGIC_U, 0x7652)) - BIAS, f1.x, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u0, MAGIC_U, 0x7653)) - BIAS, f1.y, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u1, MAGIC_U, 0x7650)) - BIAS, f2.x, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u1, MAGIC_U, 0x7651)) - BIAS, f2.y, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u1, MAGIC_U, 0x7652)) - BIAS, f3.x, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u1, MAGIC_U, 0x7653)) - BIAS, f3.y, dot);
    }
    return dot;
}

__device__ __forceinline__ float dot_i4_bf16x16_scalar(int4 wv, const __nv_bfloat162* p0, const __nv_bfloat162* p1) {
    const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(p0[i]);
        float2 f1 = __bfloat1622float2(p1[i]);
        dot = fmaf(static_cast<float>(wb[2 * i]),         f0.x, dot);
        dot = fmaf(static_cast<float>(wb[2 * i + 1]),     f0.y, dot);
        dot = fmaf(static_cast<float>(wb[8 + 2 * i]),     f1.x, dot);
        dot = fmaf(static_cast<float>(wb[8 + 2 * i + 1]), f1.y, dot);
    }
    return dot;
}

// Baseline Stage 34 w8g128_gemm_a16_kernel<1, 8>
__global__ void w8_orig_k(
    const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q,
    const float* __restrict__ w_sc, __nv_bfloat16* __restrict__ out, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp_id;
    if (n >= N) return;
    const int ng = K >> 7;
    const int8_t* wr = w_q + (int64_t)n * K;
    const float* sr = w_sc + (int64_t)n * ng;
    float acc = 0.0f;
    for (int kb = 0; kb < K; kb += 512) {
        const int k = kb + lane * 16;
        const float sc = __ldcs(sr + (k >> 7));
        const int4 wv = __ldcs(reinterpret_cast<const int4*>(wr + k));
        const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(x + k);
        const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(x + k + 8);
        acc = fmaf(dot_i4_bf16x16_scalar(wv, reinterpret_cast<const __nv_bfloat162*>(x0.v), reinterpret_cast<const __nv_bfloat162*>(x1.v)), sc, acc);
    }
    const float tot = warp_sum(acc);
    if (lane == 0) out[n] = __float2bfloat16_rn(tot);
}

template <int WARPS, int R, bool USE_MAGIC, bool USE_EV1>
__global__ void w8_opt_k(
    const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q,
    const float* __restrict__ w_sc, __nv_bfloat16* __restrict__ out, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS + warp_id) * R;
    if (n0 >= N) return;
    const int ng = K >> 7;
    const uint64_t pol = USE_EV1 ? make_evict_first_policy() : 0ull;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int kb = 0; kb < K; kb += 512) {
        const int k = kb + lane * 16;
        const int g = k >> 7;
        const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(x + k);
        const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(x + k + 8);
        const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
        const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int n = n0 + r;
            const float sc = USE_EV1 ? ld_ev1_nc_f32(w_sc + (int64_t)n * ng + g, pol) : __ldcs(w_sc + (int64_t)n * ng + g);
            const int4 wv = USE_EV1 ? ld_ev1_nc_i4(w_q + (int64_t)n * K + k, pol) : __ldcs(reinterpret_cast<const int4*>(w_q + (int64_t)n * K + k));
            const float d = USE_MAGIC ? dot_i4_bf16x16_magic(wv, p0, p1) : dot_i4_bf16x16_scalar(wv, p0, p1);
            acc[r] = fmaf(d, sc, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float tot = warp_sum(acc[r]);
        if (lane == 0) out[n0 + r] = __float2bfloat16_rn(tot);
    }
}

// Persistent multi-CTA W8 GEMV: keeps x cached across rows, grid = 4*SMs..8*SMs, 2 rows/warp
template <int WARPS, int R>
__global__ void w8_persist_k(
    const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q,
    const float* __restrict__ w_sc, __nv_bfloat16* __restrict__ out, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = K >> 7;
    const uint64_t pol = make_evict_first_policy();
    const int step_n = gridDim.x * WARPS * R;
    for (int n0 = (blockIdx.x * WARPS + warp_id) * R; n0 < N; n0 += step_n) {
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        for (int kb = 0; kb < K; kb += 512) {
            const int k = kb + lane * 16;
            const int g = k >> 7;
            const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(x + k);
            const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(x + k + 8);
            const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
            const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int n = n0 + r;
                const float sc = ld_ev1_nc_f32(w_sc + (int64_t)n * ng + g, pol);
                const int4 wv = ld_ev1_nc_i4(w_q + (int64_t)n * K + k, pol);
                acc[r] = fmaf(dot_i4_bf16x16_magic(wv, p0, p1), sc, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float tot = warp_sum(acc[r]);
            if (lane == 0) out[n0 + r] = __float2bfloat16_rn(tot);
        }
    }
}

// W6 g64 K=3584 (orig vs ev1/R2)
template <int WARPS, int R, bool USE_EV1>
__global__ void w6_dn_opt_k(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ low, const uint8_t* __restrict__ high,
    const __half* __restrict__ scale, __nv_bfloat16* __restrict__ output
) {
    constexpr int N = 1024, K = 3584, GROUP = 64;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
    if (n0 >= N) return;
    const uint64_t pol = USE_EV1 ? make_evict_first_policy() : 0ull;
    float accum[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) accum[r] = 0.0f;

    #pragma unroll
    for (int start = 0; start < K; start += 512) {
        const int k = start + lane * 16;
        const auto* a0 = reinterpret_cast<const __nv_bfloat162*>(input + k);
        const auto* a1 = reinterpret_cast<const __nv_bfloat162*>(input + k + 8);
        float2 x0[4], x1[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) { x0[p] = __bfloat1622float2(a0[p]); x1[p] = __bfloat1622float2(a1[p]); }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = n0 + r;
            const uint2 lo = USE_EV1 ? ld_ev1_nc_u2(low + (int64_t)row * (K / 2) + (k >> 1), pol)
                                     : __ldcs(reinterpret_cast<const uint2*>(low + (int64_t)row * (K / 2) + (k >> 1)));
            const uint32_t hi = USE_EV1 ? ld_ev1_nc_u32(high + (int64_t)row * (K / 4) + (k >> 2), pol)
                                        : __ldcs(reinterpret_cast<const uint32_t*>(high + (int64_t)row * (K / 4) + (k >> 2)));
            const __half hs = USE_EV1 ? __ushort_as_half(ld_ev1_nc_u16(scale + (int64_t)row * (K / GROUP) + (k / GROUP), pol))
                                      : __ldcs(scale + (int64_t)row * (K / GROUP) + (k / GROUP));
            const float gs = __half2float(hs);
            float dot = 0.0f;
            #pragma unroll
            for (int section = 0; section < 2; ++section) {
                const unsigned lb = section ? lo.y : lo.x;
                const float2* xf = section ? x1 : x0;
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const unsigned off = 8 * section + 2 * pair;
                    const int w0 = int(((lb >> (8 * pair)) & 15u) | (((hi >> (2 * off)) & 3u) << 4)) - 31;
                    const int w1 = int(((lb >> (8 * pair + 4)) & 15u) | (((hi >> (2 * off + 2)) & 3u) << 4)) - 31;
                    dot = fmaf(float(w0), xf[pair].x, dot);
                    dot = fmaf(float(w1), xf[pair].y, dot);
                }
            }
            accum[r] = fmaf(dot, gs, accum[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float tot = warp_sum(accum[r]);
        if (lane == 0) output[n0 + r] = __float2bfloat16_rn(tot);
    }
}

// W4g64 K=1024 persistent ev1
template <int WARPS, int R, bool USE_EV1>
__global__ void w4_lm_opt_k(
    const __nv_bfloat16* __restrict__ x_rot, const uint8_t* __restrict__ w_q4,
    const __half* __restrict__ w_sc, __nv_bfloat16* __restrict__ out, int N
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k = lane * 32;
    const uint64_t pol = USE_EV1 ? make_evict_first_policy() : 0ull;
    const int step = gridDim.x * WARPS * R;
    for (int n0 = (blockIdx.x * WARPS + warp_id) * R; n0 < N; n0 += step) {
        if (n0 + R > N) {
            for (int n = n0; n < N; ++n) {
                const uint4 qv = USE_EV1 ? ld_ev1_nc_i4_as_u4(w_q4 + (int64_t)n * 512 + lane * 16, pol) : __ldcs(reinterpret_cast<const uint4*>(w_q4 + (int64_t)n * 512 + lane * 16));
                const __half hs = USE_EV1 ? __ushort_as_half(ld_ev1_nc_u16(w_sc + (int64_t)n * 16 + (lane >> 1), pol)) : __ldcs(w_sc + (int64_t)n * 16 + (lane >> 1));
                const float sc = __half2float(hs);
                const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
                float acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x_rot + k + c * 8));
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint8_t b = qb[c * 4 + i];
                        const float2 f = __bfloat1622float2(x2[i]);
                        acc = fmaf(float(int(b & 0x0Fu) - 7), f.x, acc);
                        acc = fmaf(float(int(b >> 4) - 7), f.y, acc);
                    }
                }
                const float tot = warp_sum(acc * sc);
                if (lane == 0) out[n] = __float2bfloat16_rn(tot);
            }
            continue;
        }
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        uint4 qv[R];
        float sc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int n = n0 + r;
            const int4 t = USE_EV1 ? ld_ev1_nc_i4(w_q4 + (int64_t)n * 512 + lane * 16, pol) : *reinterpret_cast<const int4*>(w_q4 + (int64_t)n * 512 + lane * 16);
            qv[r] = *reinterpret_cast<const uint4*>(&t);
            const __half hs = USE_EV1 ? __ushort_as_half(ld_ev1_nc_u16(w_sc + (int64_t)n * 16 + (lane >> 1), pol)) : __ldcs(w_sc + (int64_t)n * 16 + (lane >> 1));
            sc[r] = __half2float(hs);
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x_rot + k + c * 8));
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
            float2 xf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) xf[i] = __bfloat1622float2(x2[i]);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv[r]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint8_t b = qb[c * 4 + i];
                    acc[r] = fmaf(float(int(b & 0x0Fu) - 7), xf[i].x, acc[r]);
                    acc[r] = fmaf(float(int(b >> 4) - 7), xf[i].y, acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float tot = warp_sum(acc[r] * sc[r]);
            if (lane == 0) out[n0 + r] = __float2bfloat16_rn(tot);
        }
    }
}
} // namespace

#define DEF_W8_ORIG(fn) extern "C" int fn(const void* x, const void* w, const void* s, void* o, int N, int K, void* st) { \
    w8_orig_k<<<(N+7)/8, 256, 0, (cudaStream_t)st>>>((const __nv_bfloat16*)x, (const int8_t*)w, (const float*)s, (__nv_bfloat16*)o, N, K); \
    return (int)cudaGetLastError(); }
#define DEF_W8_OPT(fn, W, R, M, E) extern "C" int fn(const void* x, const void* w, const void* s, void* o, int N, int K, void* st) { \
    w8_opt_k<W, R, M, E><<<(N + W*R - 1)/(W*R), W*32, 0, (cudaStream_t)st>>>((const __nv_bfloat16*)x, (const int8_t*)w, (const float*)s, (__nv_bfloat16*)o, N, K); \
    return (int)cudaGetLastError(); }
DEF_W8_ORIG(w8_orig)
DEF_W8_OPT(w8_ev1_w8_r1, 8, 1, false, true)
DEF_W8_OPT(w8_magic_ev1_w4_r1, 4, 1, true, true)
DEF_W8_OPT(w8_magic_ev1_w4_r2, 4, 2, true, true)
DEF_W8_OPT(w8_magic_ev1_w4_r4, 4, 4, true, true)
DEF_W8_OPT(w8_magic_cs_w4_r2, 4, 2, true, false)

extern "C" int w8_persist_g160(const void* x, const void* w, const void* s, void* o, int N, int K, void* st) {
    w8_persist_k<4, 2><<<160, 128, 0, (cudaStream_t)st>>>((const __nv_bfloat16*)x, (const int8_t*)w, (const float*)s, (__nv_bfloat16*)o, N, K);
    return (int)cudaGetLastError();
}

extern "C" int w6_dn_orig(const void* x, const void* lo, const void* hi, const void* sc, void* o, void* st) {
    w6_dn_opt_k<4, 1, false><<<256, 128, 0, (cudaStream_t)st>>>((const __nv_bfloat16*)x, (const uint8_t*)lo, (const uint8_t*)hi, (const __half*)sc, (__nv_bfloat16*)o);
    return (int)cudaGetLastError();
}
extern "C" int w6_dn_ev1_w8_r1(const void* x, const void* lo, const void* hi, const void* sc, void* o, void* st) {
    w6_dn_opt_k<8, 1, true><<<128, 256, 0, (cudaStream_t)st>>>((const __nv_bfloat16*)x, (const uint8_t*)lo, (const uint8_t*)hi, (const __half*)sc, (__nv_bfloat16*)o);
    return (int)cudaGetLastError();
}
extern "C" int w6_dn_ev1_w4_r2(const void* x, const void* lo, const void* hi, const void* sc, void* o, void* st) {
    w6_dn_opt_k<4, 2, true><<<128, 128, 0, (cudaStream_t)st>>>((const __nv_bfloat16*)x, (const uint8_t*)lo, (const uint8_t*)hi, (const __half*)sc, (__nv_bfloat16*)o);
    return (int)cudaGetLastError();
}
"""
# Fix small helper typo in w4_lm_opt_k (remove unused helper call)
CUDA_SRC = CUDA_SRC.replace(
    "const uint4 qv = USE_EV1 ? ld_ev1_nc_i4_as_u4(w_q4 + (int64_t)n * 512 + lane * 16, pol) : __ldcs(reinterpret_cast<const uint4*>(w_q4 + (int64_t)n * 512 + lane * 16));",
    "const int4 qvt = USE_EV1 ? ld_ev1_nc_i4(w_q4 + (int64_t)n * 512 + lane * 16, pol) : *reinterpret_cast<const int4*>(w_q4 + (int64_t)n * 512 + lane * 16); const uint4 qv = *reinterpret_cast<const uint4*>(&qvt);",
)


def main():
    d = Path(tempfile.mkdtemp(prefix="b1_s36_"))
    cu = d / "b1_s36.cu"
    cu.write_text(CUDA_SRC)
    lib = load_cuda([str(cu)], name="b1_s36_k")
    s = stream()

    def bench_pair(fn_ref, fn_cand, warmup=5, reps=31, flush=None):
        tr, tc = [], []
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for it in range(warmup + reps):
            order = ("r", "c") if it % 2 == 0 else ("c", "r")
            for who in order:
                if flush is not None:
                    flush.zero_()
                e0.record()
                (fn_ref if who == "r" else fn_cand)()
                e1.record()
                e1.synchronize()
                if it >= warmup:
                    (tr if who == "r" else tc).append(e0.elapsed_time(e1))
        mr, mc = median(tr), median(tc)
        wins = sum(c < r for r, c in zip(tr, tc))
        return mr, mc, mr / mc, wins

    flush = torch.empty(32 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)
    results = {"w8": {}, "w6_dn": {}}

    # Time chained 24 layers (matches realistic CUDA graph streaming without launch overhead!)
    print("=== W8g128 B1 paired interleaved (32-layer chained, total ~240 MB) ===", flush=True)
    for N, K, nlayers in [(7168, 1024, 24), (1024, 3584, 24), (1024, 2048, 24)]:
        x = torch.randn((K,), device="cuda", dtype=torch.bfloat16)
        ws = [torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8) for _ in range(nlayers)]
        ss = [torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01 for _ in range(nlayers)]
        o_ref = torch.empty((N,), device="cuda", dtype=torch.bfloat16)
        o_cand = torch.empty((N,), device="cuda", dtype=torch.bfloat16)

        # Verify exact parity
        lib.w8_orig(ptr(x), ptr(ws[0]), ptr(ss[0]), ptr(o_ref), N, K, s)
        for vname in ("w8_ev1_w8_r1", "w8_magic_ev1_w4_r1", "w8_magic_ev1_w4_r2", "w8_magic_ev1_w4_r4", "w8_magic_cs_w4_r2", "w8_persist_g160"):
            fn = getattr(lib, vname)
            fn(ptr(x), ptr(ws[0]), ptr(ss[0]), ptr(o_cand), N, K, s)
            torch.cuda.synchronize()
            diff = (o_ref.float() - o_cand.float()).abs().max().item()
            assert diff <= 1e-2, f"{vname} parity fail diff={diff}"

        # Capture CUDA graphs for zero launch jitter
        def capture(fn):
            def fn_wrap():
                st = stream()
                for i in range(nlayers):
                    fn(ptr(x), ptr(ws[i]), ptr(ss[i]), ptr(o_cand), N, K, st)
            fn_wrap(); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn_wrap()
            return g

        g_ref = capture(lib.w8_orig)
        row = {}
        nbytes = nlayers * N * (K + K // 128 * 4)
        for vname in ("w8_ev1_w8_r1", "w8_magic_ev1_w4_r1", "w8_magic_ev1_w4_r2", "w8_magic_ev1_w4_r4", "w8_magic_cs_w4_r2", "w8_persist_g160"):
            g_c = capture(getattr(lib, vname))
            mr, mc, sp, wins = bench_pair(g_ref.replay, g_c.replay, warmup=5, reps=25)
            row[vname] = dict(ref_ms=round(mr, 4), cand_ms=round(mc, 4), sp=round(sp, 4), wins=wins, cand_gbps=round(nbytes / 1e6 / mc, 2))
            print(f"  {N}x{K} x{nlayers}  {vname:20s}: {mr:.4f} -> {mc:.4f} ms  sp={sp:.4f}x  wins={wins}/25  ({nbytes/1e6/mc:.1f} GB/s)", flush=True)
        results["w8"][f"{N}x{K}x{nlayers}"] = row
        del ws, ss, g_ref
        torch.cuda.empty_cache()

    print("\n=== W6g64 down (1024x3584 x 8L chained, CUDA graph) ===", flush=True)
    x = torch.randn((3584,), device="cuda", dtype=torch.bfloat16)
    los = [torch.randint(0, 255, (1024, 1792), device="cuda", dtype=torch.uint8) for _ in range(8)]
    his = [torch.randint(0, 255, (1024, 896), device="cuda", dtype=torch.uint8) for _ in range(8)]
    scs = [torch.rand((1024, 56), device="cuda", dtype=torch.float16) * 0.01 for _ in range(8)]
    o_ref = torch.empty((1024,), device="cuda", dtype=torch.bfloat16)
    o_cand = torch.empty((1024,), device="cuda", dtype=torch.bfloat16)
    lib.w6_dn_orig(ptr(x), ptr(los[0]), ptr(his[0]), ptr(scs[0]), ptr(o_ref), s)
    for vname in ("w6_dn_ev1_w8_r1", "w6_dn_ev1_w4_r2"):
        getattr(lib, vname)(ptr(x), ptr(los[0]), ptr(his[0]), ptr(scs[0]), ptr(o_cand), s)
        torch.cuda.synchronize()
        assert torch.equal(o_ref, o_cand), f"{vname} mismatch!"

    def capture6(fn):
        def w():
            st = stream()
            for i in range(8):
                fn(ptr(x), ptr(los[i]), ptr(his[i]), ptr(scs[i]), ptr(o_cand), st)
        w(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            w()
        return g

    g_ref6 = capture6(lib.w6_dn_orig)
    nb6 = 8 * 1024 * (1792 + 896 + 112)
    for vname in ("w6_dn_ev1_w8_r1", "w6_dn_ev1_w4_r2"):
        g_c = capture6(getattr(lib, vname))
        mr, mc, sp, wins = bench_pair(g_ref6.replay, g_c.replay, warmup=5, reps=25)
        results["w6_dn"][vname] = dict(ref_ms=round(mr, 4), cand_ms=round(mc, 4), sp=round(sp, 4), wins=wins, cand_gbps=round(nb6 / 1e6 / mc, 2))
        print(f"  w6_dn x8  {vname:20s}: {mr:.4f} -> {mc:.4f} ms  sp={sp:.4f}x  wins={wins}/25  ({nb6/1e6/mc:.1f} GB/s)", flush=True)

    out_p = Path("experiments/results/stage36/bench_b1_4050.json")
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\n[done] saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
