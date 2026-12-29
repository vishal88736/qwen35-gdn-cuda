#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 shfl_xor4(float4 v, int mask) {
    v.x = __shfl_xor_sync(0xffffffffu, v.x, mask);
    v.y = __shfl_xor_sync(0xffffffffu, v.y, mask);
    v.z = __shfl_xor_sync(0xffffffffu, v.z, mask);
    v.w = __shfl_xor_sync(0xffffffffu, v.w, mask);
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Warps own disjoint value columns for large batches. Small batches
// benefit from contiguous 128-byte accesses across eight float4 lanes.
template<bool Independent>
__device__ __forceinline__ float4 reduce_rows(float4 x, float4 (*scratch)[8]) {
    if constexpr (Independent) {
        // Preserve the original pairings of the sixteen key row groups.
        x = add4(x, shfl_xor4(x, 4));
        x = add4(x, shfl_xor4(x, 2));
        x = add4(x, shfl_xor4(x, 8));
        return add4(x, shfl_xor4(x, 16));
    } else {
        const int v = threadIdx.x & 7;
        x = add4(x, shfl_xor4(x, 16));
        x = add4(x, shfl_xor4(x, 8));
        if ((threadIdx.x & 31) < 8) scratch[threadIdx.x >> 5][v] = x;
        __syncthreads();
        return add4(add4(scratch[0][v], scratch[1][v]),
                    add4(scratch[2][v], scratch[3][v]));
    }
}

template<bool Independent>
__global__ void gdn_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [B, 6144]
    const __nv_bfloat16* __restrict__ a_in,    // [B, 16]
    const __nv_bfloat16* __restrict__ b_in,    // [B, 16]
    const float* __restrict__ A_log,           // [16]
    const float* __restrict__ dt_bias,         // [16]
    float* __restrict__ state,                 // [B, 16, 128, 128] in-place
    __nv_bfloat16* __restrict__ out            // [B, 16, 128]
) {
    constexpr int H = 16;
    constexpr int D = 128;
    constexpr int C = 3 * H * D;               // 6144
    constexpr float INV_SQRT_D = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float L2_EPS = 1e-6f;

    const int v_tile = blockIdx.x & 3;         // 0..3 -> 32 cols each
    const int64_t bh = blockIdx.x >> 2;        // b * 16 + h
    const int64_t b = bh >> 4;
    const int h = static_cast<int>(bh & 15);

    const int tid = threadIdx.x;               // 0..127
    const int warp_id = tid >> 5;              // 0..3
    const int lane = tid & 31;                 // 0..31

    __shared__ float s_q[D];
    __shared__ float s_k[D];
    __shared__ float s_q_ws[4];
    __shared__ float s_k_ws[4];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float4 s_red[4][8];

    // 1. Load q and k (1 element per thread) and L2-normalize across D=128
    const int64_t q_base = b * C + h * D;
    const int64_t k_base = q_base + H * D;
    const int64_t v_base_all = q_base + 2 * H * D;

    const float q_raw = __bfloat162float(qkv[q_base + tid]);
    const float k_raw = __bfloat162float(qkv[k_base + tid]);

    const float q_w = warp_sum(q_raw * q_raw);
    const float k_w = warp_sum(k_raw * k_raw);
    if (lane == 0) {
        s_q_ws[warp_id] = q_w;
        s_k_ws[warp_id] = k_w;
    }
    if (tid == 0) {
        const float a_f = __bfloat162float(a_in[bh]);
        const float b_f = __bfloat162float(b_in[bh]);
        const float x_sp = a_f + dt_bias[h];
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        const float g = -expf(A_log[h]) * sp;
        s_decay = expf(g);
        s_beta = 1.0f / (1.0f + expf(-b_f));
    }
    __syncthreads();

    const float q_ss = s_q_ws[0] + s_q_ws[1] + s_q_ws[2] + s_q_ws[3];
    const float k_ss = s_k_ws[0] + s_k_ws[1] + s_k_ws[2] + s_k_ws[3];
    s_q[tid] = q_raw * rsqrtf(q_ss + L2_EPS) * INV_SQRT_D;
    s_k[tid] = k_raw * rsqrtf(k_ss + L2_EPS);
    __syncthreads();

    const float decay = s_decay;
    const float beta = s_beta;

    const int vx = Independent ? warp_id * 2 + (lane & 1) : (lane & 7);
    const int ky = Independent ? lane >> 1 : tid >> 3;
    const int v_col = v_tile * 32 + vx * 4;

    float* S_head = state + bh * (D * D);
    float4 rS[8];
    float4 kv_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Pass 1: single coalesced HBM read of S, apply decay, accumulate S^T k
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int k_idx = ky + r * 16;
        float4 s = *reinterpret_cast<const float4*>(S_head + k_idx * D + v_col);
        s.x *= decay;
        s.y *= decay;
        s.z *= decay;
        s.w *= decay;
        rS[r] = s;

        const float kk = s_k[k_idx];
        kv_part.x = fmaf(s.x, kk, kv_part.x);
        kv_part.y = fmaf(s.y, kk, kv_part.y);
        kv_part.z = fmaf(s.z, kk, kv_part.z);
        kv_part.w = fmaf(s.w, kk, kv_part.w);
    }

    const float4 kv_tot = reduce_rows<Independent>(kv_part, s_red);

    // Load 4 bf16 values of v via single 64-bit load (uint2)
    const uint2 v_packed = *reinterpret_cast<const uint2*>(qkv + v_base_all + v_col);
    const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_packed.x));
    const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_packed.y));

    const float4 delta = make_float4(
        (v01.x - kv_tot.x) * beta,
        (v01.y - kv_tot.y) * beta,
        (v23.x - kv_tot.z) * beta,
        (v23.y - kv_tot.w) * beta
    );

    // Pass 2: update S in registers, single coalesced HBM write, accumulate o = S^T q
    float4 o_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int k_idx = ky + r * 16;
        const float kk = s_k[k_idx];
        const float qq = s_q[k_idx];

        float4 s = rS[r];
        s.x = fmaf(kk, delta.x, s.x);
        s.y = fmaf(kk, delta.y, s.y);
        s.z = fmaf(kk, delta.z, s.z);
        s.w = fmaf(kk, delta.w, s.w);

        *reinterpret_cast<float4*>(S_head + k_idx * D + v_col) = s;

        o_part.x = fmaf(s.x, qq, o_part.x);
        o_part.y = fmaf(s.y, qq, o_part.y);
        o_part.z = fmaf(s.z, qq, o_part.z);
        o_part.w = fmaf(s.w, qq, o_part.w);
    }

    if constexpr (!Independent) __syncthreads(); // scratch is reused
    const float4 o_tot = reduce_rows<Independent>(o_part, s_red);
    if (Independent ? lane < 2 : tid < 8) {
        uint2 o_packed;
        const __nv_bfloat162 o01 = __floats2bfloat162_rn(o_tot.x, o_tot.y);
        const __nv_bfloat162 o23 = __floats2bfloat162_rn(o_tot.z, o_tot.w);
        o_packed.x = *reinterpret_cast<const unsigned int*>(&o01);
        o_packed.y = *reinterpret_cast<const unsigned int*>(&o23);
        *reinterpret_cast<uint2*>(out + bh * D + v_col) = o_packed;
    }
}

} // namespace

extern "C" int gdn_decode_launch(
    const void* qkv,
    const void* a_in,
    const void* b_in,
    const void* A_log,
    const void* dt_bias,
    void* state,
    void* out,
    int B,
    void* stream
) {
    if (B <= 0) return 0;
    dim3 grid(B * 16 * 4);
    dim3 block(128);
    auto kernel = B >= 64 ? gdn_decode_kernel<true> : gdn_decode_kernel<false>;
    kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const __nv_bfloat16*>(a_in),
        reinterpret_cast<const __nv_bfloat16*>(b_in),
        reinterpret_cast<const float*>(A_log),
        reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<float*>(state),
        reinterpret_cast<__nv_bfloat16*>(out)
    );
    return static_cast<int>(cudaGetLastError());
}
