#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

struct alignas(16) bf16x8 {
    __nv_bfloat16 v[8];
};

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Fast exact in-place FWHT-128 (with 1/sqrt(128)) across 16 consecutive lanes (8 elems/lane).
__device__ __forceinline__ void fwht_128_halfwarp(float v[8]) {
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    #pragma unroll
    for (int stride = 1; stride < 8; stride <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & stride) == 0) {
                const float a = v[i], b = v[i + stride];
                v[i] = a + b;
                v[i + stride] = a - b;
            }
        }
    }
    const int glane = threadIdx.x & 15;
    #pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) {
        const bool upper = (glane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = upper ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= INV_SQRT_128;
}

// Single-row (B=1) packed W6 (4+2 split, +31 bias, fp16 scale per GROUP in {64, 128}).
// One warp per output row. Each iteration reads 16 packed weights per lane -> 512 cols/iter.
template <int K, int GROUP>
__device__ __forceinline__ float w6_dot_row_b1(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ low_row,
    const uint8_t* __restrict__ high_row,
    const __half* __restrict__ scale_row,
    int lane
) {
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    static_assert(GROUP == 64 || GROUP == 128, "GROUP must be 64 or 128");
    float accum = 0.0f;
    #pragma unroll
    for (int start = 0; start < K; start += 512) {
        const int k = start + lane * 16;
        const uint2 lo = __ldcs(reinterpret_cast<const uint2*>(low_row + (k >> 1)));
        const uint32_t hi = __ldcs(reinterpret_cast<const uint32_t*>(high_row + (k >> 2)));
        const float group_scale = __half2float(__ldcs(scale_row + (k / GROUP)));
        float dot = 0.0f;
        #pragma unroll
        for (int section = 0; section < 2; ++section) {
            const unsigned lo_bits = (section == 0) ? lo.x : lo.y;
            const auto* a = reinterpret_cast<const __nv_bfloat162*>(input + k + 8 * section);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned offset = 8 * section + 2 * pair;
                const int w0 = int(((lo_bits >> (8 * pair)) & 15u) | (((hi >> (2 * offset)) & 3u) << 4)) - 31;
                const int w1 = int(((lo_bits >> (8 * pair + 4)) & 15u) | (((hi >> (2 * offset + 2)) & 3u) << 4)) - 31;
                const float2 x = __bfloat1622float2(a[pair]);
                dot = fmaf(float(w0), x.x, dot);
                dot = fmaf(float(w1), x.y, dot);
            }
        }
        accum = fmaf(dot, group_scale, accum);
    }
    return warp_sum(accum);
}

// Single-row (B=1) W8g128 dot product (exact parity with w8g128_gemm_a16_kernel<1, 4>).
template <int K>
__device__ __forceinline__ float w8_dot_row_b1(
    const __nv_bfloat16* __restrict__ input,
    const int8_t* __restrict__ w_row,
    const float* __restrict__ sc_row,
    int lane
) {
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    float accum = 0.0f;
    #pragma unroll
    for (int start = 0; start < K; start += 512) {
        const int k = start + lane * 16;
        const float sc = __ldcs(sc_row + (k >> 7));
        const int4 wv = __ldcs(reinterpret_cast<const int4*>(w_row + k));
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(input + k);
        const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(input + k + 8);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(p0[i]);
            const float2 f1 = __bfloat1622float2(p1[i]);
            dot = fmaf(float(wb[2 * i]),         f0.x, dot);
            dot = fmaf(float(wb[2 * i + 1]),     f0.y, dot);
            dot = fmaf(float(wb[8 + 2 * i]),     f1.x, dot);
            dot = fmaf(float(wb[8 + 2 * i + 1]), f1.y, dot);
        }
        accum = fmaf(dot, sc, accum);
    }
    return warp_sum(accum);
}

template <int N, int K, int GROUP, int WARPS = 4>
__global__ void w6_gemv_b1_kernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ low,
    const uint8_t* __restrict__ high,
    const __half* __restrict__ scale,
    __nv_bfloat16* __restrict__ output
) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (row >= N) return;
    const float tot = w6_dot_row_b1<K, GROUP>(
        input,
        low + (int64_t)row * (K / 2),
        high + (int64_t)row * (K / 4),
        scale + (int64_t)row * (K / GROUP),
        lane
    );
    if (lane == 0) output[row] = __float2bfloat16_rn(tot);
}

// Fused gate + up + SwiGLU + FWHT-128 for B=1 MLP (K=1024, N=3584 -> 28 groups of 128).
// MODE 0: both W8; MODE 1: gate W8 + up W6; MODE 2: gate W6 + up W8; MODE 3: both W6
template <int MODE, int GROUP = 128>
__global__ void fused_gu_swiglu_h128_b1_v2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ wg_q, const float* __restrict__ wg_sc,
    const int8_t* __restrict__ wu_q, const float* __restrict__ wu_sc,
    const uint8_t* __restrict__ g_lo, const uint8_t* __restrict__ g_hi, const __half* __restrict__ g_sc,
    const uint8_t* __restrict__ u_lo, const uint8_t* __restrict__ u_hi, const __half* __restrict__ u_sc,
    __nv_bfloat16* __restrict__ out
) {
    constexpr int K = 1024;
    const int grp = blockIdx.x;          // 0..27
    const int tid = threadIdx.x;         // 0..255 (8 warps)
    const int warp_id = tid >> 5;        // 0..7
    const int lane = tid & 31;           // 0..31

    __shared__ alignas(16) __nv_bfloat16 sx[K];
    __shared__ float s_val[128];

    if (tid < 128) {
        *reinterpret_cast<bf16x8*>(sx + tid * 8) = *reinterpret_cast<const bf16x8*>(x + tid * 8);
    }
    __syncthreads();

    #pragma unroll 1
    for (int sub = 0; sub < 16; ++sub) {
        const int local_col = warp_id * 16 + sub;
        const int n = grp * 128 + local_col;
        float g, u;
        if constexpr (MODE == 0 || MODE == 1) {
            g = w8_dot_row_b1<K>(sx, wg_q + (int64_t)n * K, wg_sc + (int64_t)n * (K / 128), lane);
        } else {
            g = w6_dot_row_b1<K, GROUP>(sx, g_lo + (int64_t)n * (K / 2), g_hi + (int64_t)n * (K / 4), g_sc + (int64_t)n * (K / GROUP), lane);
        }
        if constexpr (MODE == 0 || MODE == 2) {
            u = w8_dot_row_b1<K>(sx, wu_q + (int64_t)n * K, wu_sc + (int64_t)n * (K / 128), lane);
        } else {
            u = w6_dot_row_b1<K, GROUP>(sx, u_lo + (int64_t)n * (K / 2), u_hi + (int64_t)n * (K / 4), u_sc + (int64_t)n * (K / GROUP), lane);
        }
        if (lane == 0) {
            const float gf = __bfloat162float(__float2bfloat16_rn(g));
            const float uf = __bfloat162float(__float2bfloat16_rn(u));
            s_val[local_col] = silu_f(gf) * uf;
        }
    }
    __syncthreads();

    if (tid < 16) {
        float vals[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = s_val[tid * 8 + i];
        fwht_128_halfwarp(vals);
        bf16x8 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = __floats2bfloat162_rn(vals[2 * i], vals[2 * i + 1]);
        *reinterpret_cast<bf16x8*>(out + grp * 128 + tid * 8) = ov;
    }
}

} // namespace

extern "C" int w6_down_g128_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {
    w6_gemv_b1_kernel<1024, 3584, 128, 4><<<256, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
        static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w6_down_g64_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {
    w6_gemv_b1_kernel<1024, 3584, 64, 4><<<256, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
        static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w6_up_g128_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {
    w6_gemv_b1_kernel<3584, 1024, 128, 4><<<896, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
        static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w6_up_g64_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {
    w6_gemv_b1_kernel<3584, 1024, 64, 4><<<896, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
        static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w6_out_g128_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {
    w6_gemv_b1_kernel<1024, 2048, 128, 4><<<256, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
        static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w6_out_g64_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {
    w6_gemv_b1_kernel<1024, 2048, 64, 4><<<256, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
        static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w6_gu_g128_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {
    w6_gemv_b1_kernel<7168, 1024, 128, 4><<<1792, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
        static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fused_gu_swiglu_h128_b1_w8_launch(
    const void* x, const void* wg_q, const void* wg_sc, const void* wu_q, const void* wu_sc,
    void* out, void* stream
) {
    fused_gu_swiglu_h128_b1_v2_kernel<0, 128><<<28, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const int8_t*>(wg_q), static_cast<const float*>(wg_sc),
        static_cast<const int8_t*>(wu_q), static_cast<const float*>(wu_sc),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fused_gu_swiglu_h128_b1_w6u_g128_launch(
    const void* x, const void* wg_q, const void* wg_sc,
    const void* u_lo, const void* u_hi, const void* u_sc,
    void* out, void* stream
) {
    fused_gu_swiglu_h128_b1_v2_kernel<1, 128><<<28, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const int8_t*>(wg_q), static_cast<const float*>(wg_sc),
        nullptr, nullptr,
        nullptr, nullptr, nullptr,
        static_cast<const uint8_t*>(u_lo), static_cast<const uint8_t*>(u_hi), static_cast<const __half*>(u_sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fused_gu_swiglu_h128_b1_w6both_g128_launch(
    const void* x,
    const void* g_lo, const void* g_hi, const void* g_sc,
    const void* u_lo, const void* u_hi, const void* u_sc,
    void* out, void* stream
) {
    fused_gu_swiglu_h128_b1_v2_kernel<3, 128><<<28, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        nullptr, nullptr, nullptr, nullptr,
        static_cast<const uint8_t*>(g_lo), static_cast<const uint8_t*>(g_hi), static_cast<const __half*>(g_sc),
        static_cast<const uint8_t*>(u_lo), static_cast<const uint8_t*>(u_hi), static_cast<const __half*>(u_sc),
        static_cast<__nv_bfloat16*>(out));
    return static_cast<int>(cudaGetLastError());
}
