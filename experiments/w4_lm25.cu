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

// Packed W4g64 LM head (and arbitrary K=1024 projection) GEMV for B <= 2.
// Signed range [-7, +8] stored as u = w + 7 in 4-bit nibbles (lo = even, hi = odd).
// Half scale per 64 weights -> 16 scales per row -> lane >> 1.
// Uses __ldcs streaming hint on weight & scale rows so 135 MB LM head doesn't thrash L2.
template <int BM, int WARPS = 4>
__global__ void w4g64_k1024_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_rot,  // [B, 1024]
    const uint8_t* __restrict__ w_q4,         // [N, 512]
    const __half* __restrict__ w_sc,          // [N, 16]
    __nv_bfloat16* __restrict__ out,          // [B, N]
    int B,
    int N
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS + warp_id;
    if (n >= N) return;

    const int b0 = blockIdx.y * BM;
    const int valid_b = (b0 + BM <= B) ? BM : (B - b0);
    const int k = lane * 32;

    const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(w_q4 + (int64_t)n * 512 + lane * 16));
    const float sc = __half2float(__ldcs(w_sc + (int64_t)n * 16 + (lane >> 1)));
    const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t b = qb[c * 4 + i];
            wf[2 * i]     = float(int(b & 0x0Fu) - 7);
            wf[2 * i + 1] = float(int(b >> 4) - 7);
        }
        if (valid_b == BM) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(x2[i]);
                    dot = fmaf(wf[2 * i],     f.x, dot);
                    dot = fmaf(wf[2 * i + 1], f.y, dot);
                }
                acc[m] += dot;
            }
        } else {
            for (int m = 0; m < valid_b; ++m) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(x2[i]);
                    dot = fmaf(wf[2 * i],     f.x, dot);
                    dot = fmaf(wf[2 * i + 1], f.y, dot);
                }
                acc[m] += dot;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < valid_b) {
            const float tot = warp_sum(acc[m] * sc);
            if (lane == 0) out[(int64_t)(b0 + m) * N + n] = __float2bfloat16_rn(tot);
        }
    }
}

} // namespace

extern "C" int w4g64_lm_gemv_launch(
    const void* x_rot, const void* w_q4, const void* w_sc, void* out,
    int B, int N, void* stream
) {
    if (B <= 0 || N <= 0) return 0;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B == 1) {
        w4g64_k1024_gemv_kernel<1, 4><<<dim3((N + 3) / 4, 1), 128, 0, s>>>(
            (const __nv_bfloat16*)x_rot, (const uint8_t*)w_q4, (const __half*)w_sc, (__nv_bfloat16*)out, B, N);
    } else {
        w4g64_k1024_gemv_kernel<2, 4><<<dim3((N + 3) / 4, (B + 1) / 2), 128, 0, s>>>(
            (const __nv_bfloat16*)x_rot, (const uint8_t*)w_q4, (const __half*)w_sc, (__nv_bfloat16*)out, B, N);
    }
    return static_cast<int>(cudaGetLastError());
}
