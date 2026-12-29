#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

namespace {

struct alignas(16) bf16x8 { __nv_bfloat16 v[8]; };

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void store_i8x8(int8_t* dst, const float vals[8], float inv_sc) {
    int8_t q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = rintf(vals[i] * inv_sc);
        x = fminf(fmaxf(x, -127.0f), 127.0f);
        q[i] = static_cast<int8_t>(x);
    }
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(q);
}

__device__ __forceinline__ void fwht_128_halfwarp(float v[8]) {
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    const int lane = threadIdx.x & 31;
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= INV_SQRT_128;
}

// Single-quant RMSNorm(1024) -> optional H_128 BF16 (for GDN w_ba) + exact H_1024 per-row INT8!
// Grid: (N,), Block: 128 threads (4 warps).
__global__ void rmsnorm_1024_q8_h1024_row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w_p1,
    int8_t* __restrict__ out_q_row,
    float* __restrict__ out_sc_row,
    __nv_bfloat16* __restrict__ out_bf_h128,
    float eps,
    int rotate
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sw[4];
    __shared__ float s_buf[1024];

    const bf16x8 xv = *reinterpret_cast<const bf16x8*>(x + row * 1024 + col);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv.v);
    float xf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xp[i]);
        xf[2 * i] = f.x;
        xf[2 * i + 1] = f.y;
        ss = fmaf(f.x, f.x, ss);
        ss = fmaf(f.y, f.y, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) sw[warp_id] = ss;
    __syncthreads();

    const float inv_rms = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 1024.0f) + eps);
    const float4 w0 = *reinterpret_cast<const float4*>(w_p1 + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w_p1 + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    float nf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) nf[i] = xf[i] * inv_rms * wf[i];
    if (rotate) fwht_128_halfwarp(nf);

    if (out_bf_h128 != nullptr) {
        bf16x8 yv;
        auto* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) yp[i] = __floats2bfloat162_rn(nf[2 * i], nf[2 * i + 1]);
        *reinterpret_cast<bf16x8*>(out_bf_h128 + row * 1024 + col) = yv;
    }

    if (rotate) {
        // Apply H_8 across the 8 groups of 128 -> exact normalized H_1024 = H_8 (x) H_128!
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_buf[col + i] = nf[i];
        __syncthreads();
        float v[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) v[g] = s_buf[g * 128 + tid];
        float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
        float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        constexpr float INV_SQRT_8 = 0.35355339059327373f;
        s_buf[0 * 128 + tid] = (b0 + b4) * INV_SQRT_8;
        s_buf[1 * 128 + tid] = (b1 + b5) * INV_SQRT_8;
        s_buf[2 * 128 + tid] = (b2 + b6) * INV_SQRT_8;
        s_buf[3 * 128 + tid] = (b3 + b7) * INV_SQRT_8;
        s_buf[4 * 128 + tid] = (b0 - b4) * INV_SQRT_8;
        s_buf[5 * 128 + tid] = (b1 - b5) * INV_SQRT_8;
        s_buf[6 * 128 + tid] = (b2 - b6) * INV_SQRT_8;
        s_buf[7 * 128 + tid] = (b3 - b7) * INV_SQRT_8;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) nf[i] = s_buf[col + i];
    }

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(nf[i]));
    amax = warp_max(amax);
    if (lane == 0) sw[warp_id] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
    amax = fmaxf(amax, 1e-12f);
    store_i8x8(out_q_row + row * 1024 + col, nf, 127.0f / amax);
    if (tid == 0) out_sc_row[row] = amax * (1.0f / 127.0f);
}

// Convert [N, 2048] H_128 INT8 g128 -> [N, 2048] H_2048 per-row INT8 (H_16 across 16 groups of 128).
// Grid: (N,), Block: 256 threads (8 warps, 8 elems/thread).
__global__ void h128_q8_to_h2048_i8r_kernel(
    const int8_t* __restrict__ in_q,
    const float* __restrict__ in_sc,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_sc
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const int grp = tid >> 4; // 0..15
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_buf[2048];
    __shared__ float sw[8];

    const uint2 qv = *reinterpret_cast<const uint2*>(in_q + row * 2048 + col);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
    const float sc_in = in_sc[row * 16 + grp];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_buf[col + i] = static_cast<float>(qb[i]) * sc_in;
    __syncthreads();

    if (tid < 128) {
        float v[16];
        #pragma unroll
        for (int g = 0; g < 16; ++g) v[g] = s_buf[g * 128 + tid];
        #pragma unroll
        for (int stride = 1; stride < 16; stride <<= 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if ((i & stride) == 0) {
                    const float a = v[i], b = v[i + stride];
                    v[i] = a + b;
                    v[i + stride] = a - b;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < 16; ++g) s_buf[g * 128 + tid] = v[g] * 0.25f;
    }
    __syncthreads();

    float nf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nf[i] = s_buf[col + i];
        amax = fmaxf(amax, fabsf(nf[i]));
    }
    amax = warp_max(amax);
    if (lane == 0) sw[warp_id] = amax;
    __syncthreads();
    if (warp_id == 0) {
        float m = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) sw[0] = fmaxf(m, 1e-12f);
    }
    __syncthreads();
    const float gmax = sw[0];
    store_i8x8(out_q + row * 2048 + col, nf, 127.0f / gmax);
    if (tid == 0) out_sc[row] = gmax * (1.0f / 127.0f);
}

// Convert [N, 3584] H_128 INT8 g128 -> [N, 3584] H_128 per-row INT8 (no cross-group transform).
// Grid: (N,), Block: 224 threads (7 warps x 2 elems? Use 448 = 14 warps x 8 elems = 3584 exact!).
__global__ void h128_q8_to_row_i8_3584_kernel(
    const int8_t* __restrict__ in_q,
    const float* __restrict__ in_sc,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_sc
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x; // 0..447
    const int col = tid * 8;
    const int grp = tid >> 4;    // 0..27 exact
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sw[14];

    const uint2 qv = *reinterpret_cast<const uint2*>(in_q + row * 3584 + col);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
    const float sc_in = in_sc[row * 28 + grp];
    float nf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nf[i] = static_cast<float>(qb[i]) * sc_in;
        amax = fmaxf(amax, fabsf(nf[i]));
    }
    amax = warp_max(amax);
    if (lane == 0) sw[warp_id] = amax;
    __syncthreads();
    if (warp_id == 0) {
        float m = (lane < 14) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) sw[0] = fmaxf(m, 1e-12f);
    }
    __syncthreads();
    const float gmax = sw[0];
    store_i8x8(out_q + row * 3584 + col, nf, 127.0f / gmax);
    if (tid == 0) out_sc[row] = gmax * (1.0f / 127.0f);
}

} // namespace

extern "C" int rmsnorm_1024_q8_h1024_row_launch(
    const void* x, const void* w_p1, void* out_q_row, void* out_sc_row, void* out_bf_h128,
    int64_t N, float eps, int rotate, void* stream
) {
    if (N <= 0) return 0;
    rmsnorm_1024_q8_h1024_row_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<int8_t*>(out_q_row),
        reinterpret_cast<float*>(out_sc_row),
        reinterpret_cast<__nv_bfloat16*>(out_bf_h128),
        eps, rotate
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int h128_q8_to_h2048_i8r_launch(
    const void* in_q, const void* in_sc, void* out_q, void* out_sc, int64_t N, void* stream
) {
    if (N <= 0) return 0;
    h128_q8_to_h2048_i8r_kernel<<<static_cast<unsigned int>(N), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int8_t*>(in_q),
        reinterpret_cast<const float*>(in_sc),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc)
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int h128_q8_to_row_i8_3584_launch(
    const void* in_q, const void* in_sc, void* out_q, void* out_sc, int64_t N, void* stream
) {
    if (N <= 0) return 0;
    h128_q8_to_row_i8_3584_kernel<<<static_cast<unsigned int>(N), 448, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int8_t*>(in_q),
        reinterpret_cast<const float*>(in_sc),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc)
    );
    return static_cast<int>(cudaGetLastError());
}
