#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

namespace {

struct alignas(8) bf16x4 {
    __nv_bfloat16 v[4];
};

struct alignas(16) bf16x8 {
    __nv_bfloat16 v[8];
};

__device__ __forceinline__ bf16x4 zero_bf16x4() {
    bf16x4 z;
    *reinterpret_cast<uint2*>(&z) = make_uint2(0u, 0u);
    return z;
}

__device__ __forceinline__ float4 bf16x4_to_float4(const bf16x4& a) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(a.v);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ bf16x4 float4_to_bf16x4(float4 f) {
    bf16x4 out;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(out.v);
    p[0] = __floats2bfloat162_rn(f.x, f.y);
    p[1] = __floats2bfloat162_rn(f.z, f.w);
    return out;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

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

// ============================================================================
// Stage 5A: Zero-Overhead Register FWHT-128 (Normalized H_128, 1/sqrt(128))
//   fwht_128_warp:     32 lanes x 4 contiguous floats = 128 elems
//   fwht_128_halfwarp: 16 lanes x 8 contiguous floats = 128 elems
// Zero shared memory, zero HBM traffic. Must be called by all 32 warp lanes.
// ============================================================================
__device__ __forceinline__ void fwht_128_warp(float& v0, float& v1, float& v2, float& v3) {
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    const int lane = threadIdx.x & 31;
    // Stride 1 (in-thread)
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    // Stride 2 (in-thread)
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    // Strides 4, 8, 16, 32, 64 (warp butterfly masks 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= INV_SQRT_128;
    v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128;
    v3 *= INV_SQRT_128;
}

__device__ __forceinline__ void fwht_128_halfwarp(float v[8]) {
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    const int lane = threadIdx.x & 31;
    // Stride 1
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];
    // Stride 2
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    // Stride 4
    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
    // Strides 8, 16, 32, 64 (masks 1, 2, 4, 8 stay strictly inside each 16-lane half-warp)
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
    for (int i = 0; i < 8; ++i) {
        v[i] *= INV_SQRT_128;
    }
}

// ============================================================================
// 1. embed_gather_1024: ids [B] int64, embed [V, 1024] bf16 -> out [B, 1024] bf16
//    Allocation-free gather for CUDA Graph decode.
// ============================================================================
__global__ void embed_gather_1024_kernel(
    const int64_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ out
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 128 threads x 8 bf16 = 1024
    const int64_t tok = ids[b];
    const bf16x8 v = *reinterpret_cast<const bf16x8*>(embed + tok * 1024 + tid * 8);
    *reinterpret_cast<bf16x8*>(out + (int64_t)b * 1024 + tid * 8) = v;
}

// ============================================================================
// 2. rmsnorm_1024: x [N, 1024] bf16, w_p1 [1024] fp32 -> out [N, 1024] bf16
//    w_p1 is precomputed (1.0f + w.float()).
// ============================================================================
__global__ void rmsnorm_1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w_p1,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int rotate
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x; // 128 threads = 4 warps, 8 bf16/thread
    const int col = tid * 8;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sw[4];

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

    const float total_ss = sw[0] + sw[1] + sw[2] + sw[3];
    const float inv_rms = rsqrtf(total_ss * (1.0f / 1024.0f) + eps);

    const float4 w0 = *reinterpret_cast<const float4*>(w_p1 + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w_p1 + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    float nf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nf[i] = xf[i] * inv_rms * wf[i];
    }
    if (rotate) {
        fwht_128_halfwarp(nf);
    }

    bf16x8 yv;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yp[i] = __floats2bfloat162_rn(nf[2 * i], nf[2 * i + 1]);
    }
    *reinterpret_cast<bf16x8*>(out + row * 1024 + col) = yv;
}

// ============================================================================
// 3. add_rmsnorm_1024: h += res (in-place bf16), norm_out = rmsnorm_zc(h, w_p1)
//    Rounds h+res to bf16 before computing RMS to match gdnbench/model.py.
// ============================================================================
__global__ void add_rmsnorm_1024_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ w_p1,
    __nv_bfloat16* __restrict__ norm_out,
    float eps,
    int rotate
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x; // 128 threads = 4 warps, 8 bf16/thread
    const int col = tid * 8;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sw[4];

    const int64_t off = row * 1024 + col;
    const bf16x8 hv = *reinterpret_cast<const bf16x8*>(h + off);
    const bf16x8 rv = *reinterpret_cast<const bf16x8*>(res + off);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(hv.v);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(rv.v);

    bf16x8 hnew;
    __nv_bfloat162* hnp = reinterpret_cast<__nv_bfloat162*>(hnew.v);

    float xf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fh = __bfloat1622float2(hp[i]);
        float2 fr = __bfloat1622float2(rp[i]);
        __nv_bfloat162 sum_bf = __floats2bfloat162_rn(fh.x + fr.x, fh.y + fr.y);
        hnp[i] = sum_bf;
        float2 fx = __bfloat1622float2(sum_bf);
        xf[2 * i] = fx.x;
        xf[2 * i + 1] = fx.y;
        ss = fmaf(fx.x, fx.x, ss);
        ss = fmaf(fx.y, fx.y, ss);
    }

    *reinterpret_cast<bf16x8*>(h + off) = hnew;

    ss = warp_sum(ss);
    if (lane == 0) sw[warp_id] = ss;
    __syncthreads();

    const float total_ss = sw[0] + sw[1] + sw[2] + sw[3];
    const float inv_rms = rsqrtf(total_ss * (1.0f / 1024.0f) + eps);

    const float4 w0 = *reinterpret_cast<const float4*>(w_p1 + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w_p1 + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    float nf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nf[i] = xf[i] * inv_rms * wf[i];
    }
    if (rotate) {
        fwht_128_halfwarp(nf);
    }

    bf16x8 yv;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yp[i] = __floats2bfloat162_rn(nf[2 * i], nf[2 * i + 1]);
    }
    *reinterpret_cast<bf16x8*>(norm_out + off) = yv;
}

// ============================================================================
// 4. swiglu_packed: gu [N, 7168] bf16 -> out [N, 3584] bf16 (+ FWHT-128!)
//    3584 = 28 exact 128-dim groups; grid(N, 7), block(64) = 4 groups/block.
// ============================================================================
__global__ void swiglu_packed_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out
) {
    const int64_t row = blockIdx.x;
    const int grp_local = threadIdx.x >> 4; // 0..3
    const int glane = threadIdx.x & 15;     // 0..15
    const int grp = blockIdx.y * 4 + grp_local; // 0..27 exact
    const int col = grp * 128 + glane * 8;

    const int64_t g_off = row * 7168 + col;
    const bf16x8 gv = *reinterpret_cast<const bf16x8*>(gu + g_off);
    const bf16x8 uv = *reinterpret_cast<const bf16x8*>(gu + g_off + 3584);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv.v);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(uv.v);

    float vals[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg = __bfloat1622float2(gp[i]);
        float2 fu = __bfloat1622float2(up[i]);
        vals[2 * i]     = silu_f(fg.x) * fu.x;
        vals[2 * i + 1] = silu_f(fg.y) * fu.y;
    }
    fwht_128_halfwarp(vals);

    bf16x8 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[i] = __floats2bfloat162_rn(vals[2 * i], vals[2 * i + 1]);
    }
    *reinterpret_cast<bf16x8*>(out + row * 3584 + col) = ov;
}

// ============================================================================
// 5. Strided GDN Prefill & Decode Kernels (zero-copy over packed [..., 8224])
// ============================================================================
template <int BT>
__global__ void conv1d_prefill_strided_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    __nv_bfloat16* __restrict__ conv_state,
    int T,
    int C,
    int x_row_stride
) {
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= C) return;
    const int t_start = blockIdx.y * BT;
    const int t_end = (t_start + BT < T) ? (t_start + BT) : T;
    const int b = blockIdx.z;

    const bf16x8 w_lo = *reinterpret_cast<const bf16x8*>(weight + (int64_t)c * 4);
    const bf16x8 w_hi = *reinterpret_cast<const bf16x8*>(weight + (int64_t)c * 4 + 8);
    float4 wt[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wt[j] = make_float4(
            __bfloat162float(w_lo.v[j]),
            __bfloat162float(w_lo.v[4 + j]),
            __bfloat162float(w_hi.v[j]),
            __bfloat162float(w_hi.v[4 + j])
        );
    }

    const __nv_bfloat16* x_b = x + (int64_t)b * T * x_row_stride + c;
    __nv_bfloat16*       y_b = y + (int64_t)b * T * C + c;

    float4 f0 = (t_start >= 3) ? bf16x4_to_float4(*reinterpret_cast<const bf16x4*>(x_b + (int64_t)(t_start - 3) * x_row_stride)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 f1 = (t_start >= 2) ? bf16x4_to_float4(*reinterpret_cast<const bf16x4*>(x_b + (int64_t)(t_start - 2) * x_row_stride)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 f2 = (t_start >= 1) ? bf16x4_to_float4(*reinterpret_cast<const bf16x4*>(x_b + (int64_t)(t_start - 1) * x_row_stride)) : make_float4(0.f, 0.f, 0.f, 0.f);

    for (int t = t_start; t < t_end; ++t) {
        float4 f3 = bf16x4_to_float4(*reinterpret_cast<const bf16x4*>(x_b + (int64_t)t * x_row_stride));
        float4 acc;
        acc.x = silu_f(fmaf(wt[3].x, f3.x, fmaf(wt[2].x, f2.x, fmaf(wt[1].x, f1.x, wt[0].x * f0.x))));
        acc.y = silu_f(fmaf(wt[3].y, f3.y, fmaf(wt[2].y, f2.y, fmaf(wt[1].y, f1.y, wt[0].y * f0.y))));
        acc.z = silu_f(fmaf(wt[3].z, f3.z, fmaf(wt[2].z, f2.z, fmaf(wt[1].z, f1.z, wt[0].z * f0.z))));
        acc.w = silu_f(fmaf(wt[3].w, f3.w, fmaf(wt[2].w, f2.w, fmaf(wt[1].w, f1.w, wt[0].w * f0.w))));
        *reinterpret_cast<bf16x4*>(y_b + (int64_t)t * C) = float4_to_bf16x4(acc);

        f0 = f1; f1 = f2; f2 = f3;
    }

    if (t_end == T) {
        bf16x4 s0 = (T >= 4) ? *reinterpret_cast<const bf16x4*>(x_b + (int64_t)(T - 4) * x_row_stride) : zero_bf16x4();
        bf16x4 s1 = (T >= 3) ? *reinterpret_cast<const bf16x4*>(x_b + (int64_t)(T - 3) * x_row_stride) : zero_bf16x4();
        bf16x4 s2 = (T >= 2) ? *reinterpret_cast<const bf16x4*>(x_b + (int64_t)(T - 2) * x_row_stride) : zero_bf16x4();
        bf16x4 s3 = (T >= 1) ? *reinterpret_cast<const bf16x4*>(x_b + (int64_t)(T - 1) * x_row_stride) : zero_bf16x4();

        __nv_bfloat16* st_b = conv_state + ((int64_t)b * C + c) * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            bf16x4 row;
            row.v[0] = s0.v[k];
            row.v[1] = s1.v[k];
            row.v[2] = s2.v[k];
            row.v[3] = s3.v[k];
            *reinterpret_cast<bf16x4*>(st_b + k * 4) = row;
        }
    }
}

__global__ void extract_ba_prefill_kernel(
    const __nv_bfloat16* __restrict__ packed, // [N, 8224]
    __nv_bfloat16* __restrict__ b_out,        // [N, 16]
    __nv_bfloat16* __restrict__ a_out,        // [N, 16]
    int64_t N,
    int row_stride,
    int b_off,
    int a_off
) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* src = packed + row * row_stride;
    const bf16x8 bv0 = *reinterpret_cast<const bf16x8*>(src + b_off);
    const bf16x8 bv1 = *reinterpret_cast<const bf16x8*>(src + b_off + 8);
    const bf16x8 av0 = *reinterpret_cast<const bf16x8*>(src + a_off);
    const bf16x8 av1 = *reinterpret_cast<const bf16x8*>(src + a_off + 8);
    *reinterpret_cast<bf16x8*>(b_out + row * 16)     = bv0;
    *reinterpret_cast<bf16x8*>(b_out + row * 16 + 8) = bv1;
    *reinterpret_cast<bf16x8*>(a_out + row * 16)     = av0;
    *reinterpret_cast<bf16x8*>(a_out + row * 16 + 8) = av1;
}

__global__ void conv1d_decode_strided_kernel(
    const __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int C,
    int x_row_stride
) {
    const int b = blockIdx.y;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (c >= C) return;

    const int64_t bc = (int64_t)b * C + c;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(packed + (int64_t)b * x_row_stride + c);
    bf16x8 st = *reinterpret_cast<const bf16x8*>(conv_state + bc * 4);
    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(weight + (int64_t)c * 4);

    st.v[0] = st.v[1]; st.v[1] = st.v[2]; st.v[2] = st.v[3]; st.v[3] = __low2bfloat16(x2);
    st.v[4] = st.v[5]; st.v[5] = st.v[6]; st.v[6] = st.v[7]; st.v[7] = __high2bfloat16(x2);
    *reinterpret_cast<bf16x8*>(conv_state + bc * 4) = st;

    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(st.v);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wt.v);

    float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);
    float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
    float acc0 = fmaf(s23.y, w23.y, fmaf(s23.x, w23.x, fmaf(s01.y, w01.y, s01.x * w01.x)));

    float2 s45 = __bfloat1622float2(sp[2]), s67 = __bfloat1622float2(sp[3]);
    float2 w45 = __bfloat1622float2(wp[2]), w67 = __bfloat1622float2(wp[3]);
    float acc1 = fmaf(s67.y, w67.y, fmaf(s67.x, w67.x, fmaf(s45.y, w45.y, s45.x * w45.x)));

    *reinterpret_cast<__nv_bfloat162*>(y + bc) = __floats2bfloat162_rn(silu_f(acc0), silu_f(acc1));
}

__global__ void gated_rmsnorm_strided_kernel(
    const __nv_bfloat16* __restrict__ x,      // [N, 128] contiguous (N = B*T*16)
    const __nv_bfloat16* __restrict__ packed, // [B*T, z_row_stride]
    const float* __restrict__ w,              // [128] fp32 (NOT 1 + w)
    __nv_bfloat16* __restrict__ y,            // [N, 128] contiguous
    int64_t N,
    int z_row_stride,
    int z_off,
    float eps
) {
    const int lane_in_row = threadIdx.x & 15;
    const int row_in_blk  = threadIdx.x >> 4;
    const int64_t row = (int64_t)blockIdx.x * 8 + row_in_blk;
    const int col = lane_in_row * 8;
    const bool valid = (row < N);

    float xf[8], zf[8];
    float ss = 0.0f;

    if (valid) {
        const int64_t tok = row >> 4;
        const int h = static_cast<int>(row & 15);
        const bf16x8 xv = *reinterpret_cast<const bf16x8*>(x + row * 128 + col);
        const bf16x8 zv = *reinterpret_cast<const bf16x8*>(packed + tok * z_row_stride + z_off + h * 128 + col);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv.v);
        const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(zv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx = __bfloat1622float2(xp[i]);
            float2 fz = __bfloat1622float2(zp[i]);
            xf[2 * i]     = fx.x;
            xf[2 * i + 1] = fx.y;
            zf[2 * i]     = fz.x;
            zf[2 * i + 1] = fz.y;
            ss = fmaf(fx.x, fx.x, ss);
            ss = fmaf(fx.y, fx.y, ss);
        }
    }

    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);

    float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (valid) {
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float4 w0 = *reinterpret_cast<const float4*>(w + col);
        const float4 w1 = *reinterpret_cast<const float4*>(w + col + 4);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = xf[i] * inv_rms * wf[i] * silu_f(zf[i]);
        }
    }
    fwht_128_halfwarp(vals);
    if (!valid) return;

    bf16x8 yv;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yp[i] = __floats2bfloat162_rn(vals[2 * i], vals[2 * i + 1]);
    }
    *reinterpret_cast<bf16x8*>(y + row * 128 + col) = yv;
}

// ============================================================================
// 6. Full-Attention Prep (1 warp/head-token: QK-Norm + partial NeoX RoPE + KV write)
//    Lane l in 0..31 handles 8 consecutive dims: col = l * 8.
//    For rotary_dim = 64 (lanes 0..7): lane ^ 4 swaps i <-> i+32 with zero smem!
// ============================================================================
__device__ __forceinline__ bf16x8 qknorm_rope_warp_256(
    const __nv_bfloat16* src,
    const float* norm_p1,
    const __nv_bfloat16* cos_row,
    const __nv_bfloat16* sin_row,
    float eps,
    int lane
) {
    const int col = lane * 8;
    const bf16x8 xv = *reinterpret_cast<const bf16x8*>(src + col);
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
    const float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);

    const float4 w0 = *reinterpret_cast<const float4*>(norm_p1 + col);
    const float4 w1 = *reinterpret_cast<const float4*>(norm_p1 + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    // Match model.py: rmsnorm_zc rounds to bf16 before NeoX RoPE.
    float nf[8];
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        __nv_bfloat162 nb = __floats2bfloat162_rn(xf[i] * inv_rms * wf[i], xf[i + 1] * inv_rms * wf[i + 1]);
        float2 f2 = __bfloat1622float2(nb);
        nf[i] = f2.x;
        nf[i + 1] = f2.y;
    }

    // All 32 lanes must execute shfl_xor_sync unconditionally.
    float pair[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        pair[i] = __shfl_xor_sync(0xffffffffu, nf[i], 4);
    }

    bf16x8 out;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out.v);
    if (lane < 8) {
        const bf16x8 cv = *reinterpret_cast<const bf16x8*>(cos_row + col);
        const bf16x8 sv = *reinterpret_cast<const bf16x8*>(sin_row + col);
        const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(cv.v);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(sv.v);
        // rotate_half([x0, x1]) = [-x1, x0]; lanes 0..3 get -pair, lanes 4..7 get +pair
        const float sign = (lane < 4) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 c2 = __bfloat1622float2(cp[i]);
            float2 s2 = __bfloat1622float2(sp[i]);
            float r0 = fmaf(nf[2 * i], c2.x, sign * pair[2 * i] * s2.x);
            float r1 = fmaf(nf[2 * i + 1], c2.y, sign * pair[2 * i + 1] * s2.y);
            op[i] = __floats2bfloat162_rn(r0, r1);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op[i] = __floats2bfloat162_rn(nf[2 * i], nf[2 * i + 1]);
        }
    }
    return out;
}

__global__ void attn_decode_merge_gated_kernel(
    const float* __restrict__ partial_o,       // [B, 8, num_splits, 256]
    const float* __restrict__ partial_lse,     // [B, 8, num_splits]
    const __nv_bfloat16* __restrict__ qkv,     // [B, 5120]
    __nv_bfloat16* __restrict__ out,           // [B, 2048]
    int num_splits
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y; // 0..7
    const int lane = threadIdx.x; // 32 threads
    const int col = lane * 8;

    const int64_t base_lse = ((int64_t)b * 8 + h) * num_splits;
    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, partial_lse[base_lse + s]);
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float denom = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float lse_s = partial_lse[base_lse + s];
        if (lse_s == -INFINITY) continue;
        const float w = exp2f(lse_s - m_max);
        denom += w;
        const float* po = partial_o + (base_lse + s) * 256 + col;
        const float4 p0 = *reinterpret_cast<const float4*>(po);
        const float4 p1 = *reinterpret_cast<const float4*>(po + 4);
        acc[0] = fmaf(w, p0.x, acc[0]);
        acc[1] = fmaf(w, p0.y, acc[1]);
        acc[2] = fmaf(w, p0.z, acc[2]);
        acc[3] = fmaf(w, p0.w, acc[3]);
        acc[4] = fmaf(w, p1.x, acc[4]);
        acc[5] = fmaf(w, p1.y, acc[5]);
        acc[6] = fmaf(w, p1.z, acc[6]);
        acc[7] = fmaf(w, p1.w, acc[7]);
    }
    const float inv_d = 1.0f / denom;

    const bf16x8 gv = *reinterpret_cast<const bf16x8*>(qkv + (int64_t)b * 5120 + h * 512 + 256 + col);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv.v);

    float vals[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg = __bfloat1622float2(gp[i]);
        vals[2 * i]     = acc[2 * i]     * inv_d * sigmoid_f(fg.x);
        vals[2 * i + 1] = acc[2 * i + 1] * inv_d * sigmoid_f(fg.y);
    }
    fwht_128_halfwarp(vals);

    bf16x8 res;
    __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(res.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        rp[i] = __floats2bfloat162_rn(vals[2 * i], vals[2 * i + 1]);
    }
    *reinterpret_cast<bf16x8*>(out + (int64_t)b * 2048 + h * 256 + col) = res;
}

__global__ void inc_pos_kernel(int32_t* __restrict__ pos_buf) {
    pos_buf[0] += 1;
}

} // namespace

// ============================================================================
// C Entrypoints
// ============================================================================
extern "C" int embed_gather_1024_launch(
    const void* ids, const void* embed, void* out, int B, void* stream
) {
    if (B <= 0) return 0;
    embed_gather_1024_kernel<<<B, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int64_t*>(ids),
        reinterpret_cast<const __nv_bfloat16*>(embed),
        reinterpret_cast<__nv_bfloat16*>(out)
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int rmsnorm_1024_launch(
    const void* x, const void* w_p1, void* out, int64_t N, float eps, int rotate, void* stream
) {
    if (N <= 0) return 0;
    rmsnorm_1024_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<__nv_bfloat16*>(out),
        eps, rotate
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int add_rmsnorm_1024_launch(
    void* h, const void* res, const void* w_p1, void* norm_out, int64_t N, float eps, int rotate, void* stream
) {
    if (N <= 0) return 0;
    add_rmsnorm_1024_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(h),
        reinterpret_cast<const __nv_bfloat16*>(res),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<__nv_bfloat16*>(norm_out),
        eps, rotate
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int swiglu_packed_launch(
    const void* gu, void* out, int64_t N, void* stream
) {
    if (N <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(N), 7);
    swiglu_packed_kernel<<<grid, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu),
        reinterpret_cast<__nv_bfloat16*>(out)
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int conv1d_prefill_strided_launch(
    const void* x, const void* weight, void* y, void* conv_state,
    int B, int T, int C, int x_row_stride, void* stream
) {
    if (B <= 0 || T <= 0 || C <= 0) return 0;
    constexpr int BT = 64;
    const int quads = C / 4;
    dim3 block(128);
    dim3 grid((quads + 127) / 128, (T + BT - 1) / BT, B);
    conv1d_prefill_strided_kernel<BT><<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(y),
        reinterpret_cast<__nv_bfloat16*>(conv_state),
        T, C, x_row_stride
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int extract_ba_prefill_launch(
    const void* packed, void* b_out, void* a_out,
    int64_t N, int row_stride, int b_off, int a_off, void* stream
) {
    if (N <= 0) return 0;
    dim3 grid(static_cast<unsigned int>((N + 127) / 128));
    extract_ba_prefill_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed),
        reinterpret_cast<__nv_bfloat16*>(b_out),
        reinterpret_cast<__nv_bfloat16*>(a_out),
        N, row_stride, b_off, a_off
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int conv1d_decode_strided_launch(
    const void* packed, void* conv_state, const void* weight, void* y,
    int B, int C, int x_row_stride, void* stream
) {
    if (B <= 0 || C <= 0) return 0;
    const int threads = (B <= 4) ? 64 : 128;
    const int pairs = C / 2;
    dim3 grid((pairs + threads - 1) / threads, B);
    conv1d_decode_strided_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed),
        reinterpret_cast<__nv_bfloat16*>(conv_state),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(y),
        C, x_row_stride
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int gated_rmsnorm_strided_launch(
    const void* x, const void* packed, const void* w, void* y,
    int64_t N, int z_row_stride, int z_off, float eps, void* stream
) {
    if (N <= 0) return 0;
    dim3 grid(static_cast<unsigned int>((N + 7) / 8));
    gated_rmsnorm_strided_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(packed),
        reinterpret_cast<const float*>(w),
        reinterpret_cast<__nv_bfloat16*>(y),
        N, z_row_stride, z_off, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inc_pos_launch(void* pos_buf, void* stream) {
    inc_pos_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<int32_t*>(pos_buf)
    );
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Stage 4B: Quantization-fused norms/activations, FP16 SSM state, W8g128 GEMV
// ============================================================================
namespace {

__device__ __forceinline__ float halfwarp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ int8_t f32_to_i8_sat(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ char4 pack_i8x4(float v0, float v1, float v2, float v3, float inv_sc) {
    char4 c;
    c.x = f32_to_i8_sat(v0 * inv_sc);
    c.y = f32_to_i8_sat(v1 * inv_sc);
    c.z = f32_to_i8_sat(v2 * inv_sc);
    c.w = f32_to_i8_sat(v3 * inv_sc);
    return c;
}

__device__ __forceinline__ void store_i8x8(int8_t* dst, const float vals[8], float inv_sc) {
    uint2 out;
    char4 c0 = pack_i8x4(vals[0], vals[1], vals[2], vals[3], inv_sc);
    char4 c1 = pack_i8x4(vals[4], vals[5], vals[6], vals[7], inv_sc);
    out.x = *reinterpret_cast<const unsigned int*>(&c0);
    out.y = *reinterpret_cast<const unsigned int*>(&c1);
    *reinterpret_cast<uint2*>(dst) = out;
}

// 16 lanes (half-warp) x 8 elems = 128 elements = 1 group-128 INT8 block.
__global__ void rmsnorm_1024_q8_g128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w_p1,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_sc,
    __nv_bfloat16* __restrict__ out_bf, // optional (may be nullptr)
    float eps,
    int rotate
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x; // 128 threads = 8 groups of 128
    const int col = tid * 8;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp = tid >> 4;    // 0..7
    const int glane = tid & 15;  // 0..15

    __shared__ float sw[4];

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
    for (int i = 0; i < 8; ++i) {
        nf[i] = xf[i] * inv_rms * wf[i];
    }
    if (rotate) {
        fwht_128_halfwarp(nf);
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(nf[i]));
    }
    if (out_bf != nullptr) {
        bf16x8 bv;
        __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(bv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) bp[i] = __floats2bfloat162_rn(nf[2 * i], nf[2 * i + 1]);
        *reinterpret_cast<bf16x8*>(out_bf + row * 1024 + col) = bv;
    }
    amax = halfwarp_max(amax);
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 127.0f / fmaxf(amax, 1e-12f);
    store_i8x8(out_q + row * 1024 + col, nf, inv_sc);
    if (glane == 0) out_sc[row * 8 + grp] = sc;
}

__global__ void add_rmsnorm_1024_q8_g128_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ w_p1,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_sc,
    __nv_bfloat16* __restrict__ out_bf, // optional (may be nullptr)
    float eps,
    int rotate
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp = tid >> 4;
    const int glane = tid & 15;

    __shared__ float sw[4];

    const int64_t off = row * 1024 + col;
    const bf16x8 hv = *reinterpret_cast<const bf16x8*>(h + off);
    const bf16x8 rv = *reinterpret_cast<const bf16x8*>(res + off);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(hv.v);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(rv.v);

    bf16x8 hnew;
    __nv_bfloat162* hnp = reinterpret_cast<__nv_bfloat162*>(hnew.v);
    float xf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fh = __bfloat1622float2(hp[i]);
        float2 fr = __bfloat1622float2(rp[i]);
        __nv_bfloat162 sum_bf = __floats2bfloat162_rn(fh.x + fr.x, fh.y + fr.y);
        hnp[i] = sum_bf;
        float2 fx = __bfloat1622float2(sum_bf);
        xf[2 * i] = fx.x;
        xf[2 * i + 1] = fx.y;
        ss = fmaf(fx.x, fx.x, ss);
        ss = fmaf(fx.y, fx.y, ss);
    }
    *reinterpret_cast<bf16x8*>(h + off) = hnew;

    ss = warp_sum(ss);
    if (lane == 0) sw[warp_id] = ss;
    __syncthreads();

    const float inv_rms = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 1024.0f) + eps);
    const float4 w0 = *reinterpret_cast<const float4*>(w_p1 + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w_p1 + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    float nf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nf[i] = xf[i] * inv_rms * wf[i];
    }
    if (rotate) {
        fwht_128_halfwarp(nf);
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(nf[i]));
    }
    if (out_bf != nullptr) {
        bf16x8 bv;
        __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(bv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) bp[i] = __floats2bfloat162_rn(nf[2 * i], nf[2 * i + 1]);
        *reinterpret_cast<bf16x8*>(out_bf + off) = bv;
    }
    amax = halfwarp_max(amax);
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 127.0f / fmaxf(amax, 1e-12f);
    store_i8x8(out_q + off, nf, inv_sc);
    if (glane == 0) out_sc[row * 8 + grp] = sc;
}

// Each half-warp (16 lanes x 8 elems = 128) is literally 1 head AND 1 group-128!
__global__ void gated_rmsnorm_strided_q8_g128_kernel(
    const __nv_bfloat16* __restrict__ x,      // [N, 128] (N = B*T*16)
    const __nv_bfloat16* __restrict__ packed, // [B*T, z_row_stride]
    const float* __restrict__ w,              // [128] fp32
    int8_t* __restrict__ out_q,               // [B*T, 2048]
    float* __restrict__ out_sc,               // [B*T, 16]
    int64_t N,
    int z_row_stride,
    int z_off,
    float eps
) {
    const int lane_in_row = threadIdx.x & 15;
    const int row_in_blk  = threadIdx.x >> 4;
    const int64_t row = (int64_t)blockIdx.x * 8 + row_in_blk;
    const int col = lane_in_row * 8;
    const bool valid = (row < N);

    float xf[8], zf[8];
    float ss = 0.0f;
    if (valid) {
        const int64_t tok = row >> 4;
        const int h = static_cast<int>(row & 15);
        const bf16x8 xv = *reinterpret_cast<const bf16x8*>(x + row * 128 + col);
        const bf16x8 zv = *reinterpret_cast<const bf16x8*>(packed + tok * z_row_stride + z_off + h * 128 + col);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv.v);
        const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(zv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx = __bfloat1622float2(xp[i]);
            float2 fz = __bfloat1622float2(zp[i]);
            xf[2 * i] = fx.x; xf[2 * i + 1] = fx.y;
            zf[2 * i] = fz.x; zf[2 * i + 1] = fz.y;
            ss = fmaf(fx.x, fx.x, ss);
            ss = fmaf(fx.y, fx.y, ss);
        }
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);

    float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (valid) {
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float4 w0 = *reinterpret_cast<const float4*>(w + col);
        const float4 w1 = *reinterpret_cast<const float4*>(w + col + 4);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = xf[i] * inv_rms * wf[i] * silu_f(zf[i]);
        }
    }
    fwht_128_halfwarp(vals);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vals[i]));
    amax = halfwarp_max(amax);
    if (!valid) return;
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 127.0f / fmaxf(amax, 1e-12f);
    store_i8x8(out_q + row * 128 + col, vals, inv_sc);
    if (lane_in_row == 0) out_sc[row] = sc;
}

// Each warp = 1 head (head_dim = 256) = 2 half-warp groups of 128.
__global__ void attn_gate_epilogue_q8_g128_kernel(
    const __nv_bfloat16* __restrict__ sdpa_out, // [B, 8, T, 256]
    const __nv_bfloat16* __restrict__ qkv,      // [B, T, 5120]
    int8_t* __restrict__ out_q,                 // [B*T, 2048]
    float* __restrict__ out_sc,                 // [B*T, 16]
    int T,
    int64_t total_ht
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int glane = lane & 15;
    const int sub_g = lane >> 4; // 0 or 1
    const int64_t ht = (int64_t)blockIdx.x * 4 + warp_id;
    const bool valid = (ht < total_ht);

    float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int64_t bt = 0;
    int h = 0;
    const int col = lane * 8;
    if (valid) {
        h = static_cast<int>(ht & 7);
        bt = ht >> 3;
        const int64_t b = bt / T;
        const int64_t t = bt - b * T;
        const bf16x8 ov = *reinterpret_cast<const bf16x8*>(sdpa_out + ((b * 8 + h) * T + t) * 256 + col);
        const bf16x8 gv = *reinterpret_cast<const bf16x8*>(qkv + bt * 5120 + h * 512 + 256 + col);
        const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(ov.v);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fo = __bfloat1622float2(op[i]);
            float2 fg = __bfloat1622float2(gp[i]);
            vals[2 * i]     = fo.x * sigmoid_f(fg.x);
            vals[2 * i + 1] = fo.y * sigmoid_f(fg.y);
        }
    }
    fwht_128_halfwarp(vals);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vals[i]));
    amax = halfwarp_max(amax);
    if (!valid) return;
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 127.0f / fmaxf(amax, 1e-12f);
    store_i8x8(out_q + bt * 2048 + h * 256 + col, vals, inv_sc);
    if (glane == 0) out_sc[bt * 16 + h * 2 + sub_g] = sc;
}

// GDN decode with FP16 SSM state (exact FP32 math in registers, 2x less HBM!).
__global__ void gdn_decode_strided_fp16_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [B, 6144]
    const __nv_bfloat16* __restrict__ packed,  // [B, 8192] or [B, 8224]
    const __nv_bfloat16* __restrict__ ba_buf,  // [B, 32] (b: 0..15, a: 16..31) or nullptr -> use packed
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ state,                // [B, 16, 128, 128] fp16 in-place
    __nv_bfloat16* __restrict__ out,           // [B, 16, 128] bf16
    int row_stride,
    int b_off,
    int a_off
) {
    constexpr int H = 16;
    constexpr int D = 128;
    constexpr int C = 3 * H * D;
    constexpr float INV_SQRT_D = 0.08838834764831845f;
    constexpr float L2_EPS = 1e-6f;

    const int v_tile = blockIdx.x & 3;
    const int64_t bh = blockIdx.x >> 2;
    const int64_t b = bh >> 4;
    const int h = static_cast<int>(bh & 15);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[D];
    __shared__ float s_k[D];
    __shared__ float s_q_ws[4];
    __shared__ float s_k_ws[4];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float4 s_red[4][8];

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
        const float b_f = (ba_buf != nullptr)
            ? __bfloat162float(ba_buf[b * 32 + h])
            : __bfloat162float(packed[b * row_stride + b_off + h]);
        const float a_f = (ba_buf != nullptr)
            ? __bfloat162float(ba_buf[b * 32 + 16 + h])
            : __bfloat162float(packed[b * row_stride + a_off + h]);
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

    const int vx = lane & 7;
    const int ky = tid >> 3;
    const int v_col = v_tile * 32 + vx * 4;

    __half* S_head = state + bh * (D * D);
    float4 rS[8];
    float4 kv_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int k_idx = ky + r * 16;
        const uint2 sp = *reinterpret_cast<const uint2*>(S_head + k_idx * D + v_col);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));
        float4 s = make_float4(f0.x * decay, f0.y * decay, f1.x * decay, f1.y * decay);
        rS[r] = s;

        const float kk = s_k[k_idx];
        kv_part.x = fmaf(s.x, kk, kv_part.x);
        kv_part.y = fmaf(s.y, kk, kv_part.y);
        kv_part.z = fmaf(s.z, kk, kv_part.z);
        kv_part.w = fmaf(s.w, kk, kv_part.w);
    }

    kv_part = add4(kv_part, shfl_xor4(kv_part, 16));
    kv_part = add4(kv_part, shfl_xor4(kv_part, 8));
    if (lane < 8) s_red[warp_id][vx] = kv_part;
    __syncthreads();

    float4 kv_tot = add4(add4(s_red[0][vx], s_red[1][vx]), add4(s_red[2][vx], s_red[3][vx]));
    const uint2 v_packed = *reinterpret_cast<const uint2*>(qkv + v_base_all + v_col);
    const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_packed.x));
    const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_packed.y));

    const float4 delta = make_float4(
        (v01.x - kv_tot.x) * beta,
        (v01.y - kv_tot.y) * beta,
        (v23.x - kv_tot.z) * beta,
        (v23.y - kv_tot.w) * beta
    );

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

        uint2 out_s;
        const __half2 h0 = __floats2half2_rn(s.x, s.y);
        const __half2 h1 = __floats2half2_rn(s.z, s.w);
        out_s.x = *reinterpret_cast<const unsigned int*>(&h0);
        out_s.y = *reinterpret_cast<const unsigned int*>(&h1);
        *reinterpret_cast<uint2*>(S_head + k_idx * D + v_col) = out_s;

        o_part.x = fmaf(s.x, qq, o_part.x);
        o_part.y = fmaf(s.y, qq, o_part.y);
        o_part.z = fmaf(s.z, qq, o_part.z);
        o_part.w = fmaf(s.w, qq, o_part.w);
    }

    o_part = add4(o_part, shfl_xor4(o_part, 16));
    o_part = add4(o_part, shfl_xor4(o_part, 8));
    __syncthreads();
    if (lane < 8) s_red[warp_id][vx] = o_part;
    __syncthreads();

    if (tid < 8) {
        const float4 o_tot = add4(add4(s_red[0][tid], s_red[1][tid]), add4(s_red[2][tid], s_red[3][tid]));
        uint2 o_packed;
        const __nv_bfloat162 o01 = __floats2bfloat162_rn(o_tot.x, o_tot.y);
        const __nv_bfloat162 o23 = __floats2bfloat162_rn(o_tot.z, o_tot.w);
        o_packed.x = *reinterpret_cast<const unsigned int*>(&o01);
        o_packed.y = *reinterpret_cast<const unsigned int*>(&o23);
        *reinterpret_cast<uint2*>(out + bh * D + v_tile * 32 + tid * 4) = o_packed;
    }
}

// Coalesced W8g128 A16 GEMV/GEMM for decode (1 warp = 1 output row, reads W ONCE per BM batch rows!).
// 32 lanes x 16 int8s = 512 K-elements/iter (exact multiple for K in {1024, 2048, 3584}).
// Every 8 lanes share 1 group-128 fp32 scale. Streaming __ldcs on weights prevents L2 thrashing.
template <int BM, int WARPS = 4>
__global__ void w8g128_gemm_a16_kernel(
    const __nv_bfloat16* __restrict__ x,  // [B, K]
    const int8_t* __restrict__ w_q,       // [N, K]
    const float* __restrict__ w_sc,       // [N, K/128]
    __nv_bfloat16* __restrict__ out,      // [B, N]
    int B,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS + warp_id;
    if (n >= N) return;

    const int b0 = blockIdx.y * BM;
    const int valid_b = (b0 + BM <= B) ? BM : (B - b0);
    const int n_groups = K >> 7; // K / 128

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const int8_t* w_row = w_q + (int64_t)n * K;
    const float* sc_row = w_sc + (int64_t)n * n_groups;

    for (int k_base = 0; k_base < K; k_base += 512) {
        const int k = k_base + lane * 16;
        const int g = k >> 7; // group index (same for 8 consecutive lanes)
        const float sc = __ldcs(sc_row + g);
        const int4 wv = __ldcs(reinterpret_cast<const int4*>(w_row + k));
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);

        if (valid_b == BM) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                const __nv_bfloat16* xp = x + (int64_t)(b0 + m) * K + k;
                const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(xp);
                const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(xp + 8);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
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
                acc[m] = fmaf(dot, sc, acc[m]);
            }
        } else {
            for (int m = 0; m < valid_b; ++m) {
                const __nv_bfloat16* xp = x + (int64_t)(b0 + m) * K + k;
                const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(xp);
                const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(xp + 8);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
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
                acc[m] = fmaf(dot, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < valid_b) {
            const float tot = warp_sum(acc[m]);
            if (lane == 0) out[(int64_t)(b0 + m) * N + n] = __float2bfloat16_rn(tot);
        }
    }
}

// Fused w_qkvz (W8g128 [8192, 1024]) + w_ba (exact BF16 [32, 1024]) for B <= 4 decode.
// Extra blocks (blockIdx.x >= gn_qkvz) compute w_ba with 1 row/warp on the same L2-hot x,
// eliminating 18 launches/step (576 launches/32 steps) with bit-exact parity and 0 spills.
template <int BM, int WARPS>
__global__ void w8g128_qkvz_ba_a16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [B, 1024]
    const int8_t* __restrict__ w_q,           // [8192, 1024]
    const float* __restrict__ w_sc,           // [8192, 8]
    const __nv_bfloat16* __restrict__ w_ba,   // [32, 1024] bf16
    __nv_bfloat16* __restrict__ out_qkvz,     // [B, 8192]
    __nv_bfloat16* __restrict__ out_ba,       // [B, 32]
    int B,
    int gn_qkvz
) {
    constexpr int N = 8192, K = 1024, NG = 8, NBA = 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0 = blockIdx.y * BM;
    const int valid_b = (b0 + BM <= B) ? BM : (B - b0);

    if (blockIdx.x < gn_qkvz) {
        const int n = blockIdx.x * WARPS + warp_id;
        if (n >= N) return;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        const int8_t* w_row = w_q + (int64_t)n * K;
        const float* sc_row = w_sc + (int64_t)n * NG;

        #pragma unroll
        for (int k_base = 0; k_base < K; k_base += 512) {
            const int k = k_base + lane * 16;
            const float sc = __ldcs(sc_row + (k >> 7));
            const int4 wv = __ldcs(reinterpret_cast<const int4*>(w_row + k));
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
            if (valid_b == BM) {
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    const __nv_bfloat16* xp = x + (int64_t)(b0 + m) * K + k;
                    const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(xp);
                    const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(xp + 8);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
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
                    acc[m] = fmaf(dot, sc, acc[m]);
                }
            } else {
                for (int m = 0; m < valid_b; ++m) {
                    const __nv_bfloat16* xp = x + (int64_t)(b0 + m) * K + k;
                    const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(xp);
                    const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(xp + 8);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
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
                    acc[m] = fmaf(dot, sc, acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < valid_b) {
                const float tot = warp_sum(acc[m]);
                if (lane == 0) out_qkvz[(int64_t)(b0 + m) * N + n] = __float2bfloat16_rn(tot);
            }
        }
    } else {
        const int n = (blockIdx.x - gn_qkvz) * WARPS + warp_id;
        if (n >= NBA) return;
        const __nv_bfloat16* wr = w_ba + (int64_t)n * K;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
        #pragma unroll
        for (int k_base = 0; k_base < K; k_base += 256) {
            const int k = k_base + lane * 8;
            const bf16x8 wv = *reinterpret_cast<const bf16x8*>(wr + k);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv.v);
            for (int m = 0; m < valid_b; ++m) {
                const bf16x8 xv = *reinterpret_cast<const bf16x8*>(x + (int64_t)(b0 + m) * K + k);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv.v);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 wf = __bfloat1622float2(wp[i]);
                    float2 xf = __bfloat1622float2(xp[i]);
                    acc[m] = fmaf(wf.x, xf.x, acc[m]);
                    acc[m] = fmaf(wf.y, xf.y, acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < valid_b) {
                const float tot = warp_sum(acc[m]);
                if (lane == 0) out_ba[(int64_t)(b0 + m) * NBA + n] = __float2bfloat16_rn(tot);
            }
        }
    }
}

} // namespace

extern "C" int rmsnorm_1024_q8_g128_launch(
    const void* x, const void* w_p1, void* out_q, void* out_sc, void* out_bf,
    int64_t N, float eps, int rotate, void* stream
) {
    if (N <= 0) return 0;
    rmsnorm_1024_q8_g128_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc),
        reinterpret_cast<__nv_bfloat16*>(out_bf),
        eps, rotate
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int add_rmsnorm_1024_q8_g128_launch(
    void* h, const void* res, const void* w_p1, void* out_q, void* out_sc, void* out_bf,
    int64_t N, float eps, int rotate, void* stream
) {
    if (N <= 0) return 0;
    add_rmsnorm_1024_q8_g128_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(h),
        reinterpret_cast<const __nv_bfloat16*>(res),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc),
        reinterpret_cast<__nv_bfloat16*>(out_bf),
        eps, rotate
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int gated_rmsnorm_strided_q8_g128_launch(
    const void* x, const void* packed, const void* w, void* out_q, void* out_sc,
    int64_t N, int z_row_stride, int z_off, float eps, void* stream
) {
    if (N <= 0) return 0;
    dim3 grid(static_cast<unsigned int>((N + 7) / 8));
    gated_rmsnorm_strided_q8_g128_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(packed),
        reinterpret_cast<const float*>(w),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc),
        N, z_row_stride, z_off, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int attn_gate_epilogue_q8_g128_launch(
    const void* sdpa_out, const void* qkv, void* out_q, void* out_sc, int B, int T, void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    const int64_t total_ht = (int64_t)B * T * 8;
    dim3 grid(static_cast<unsigned int>((total_ht + 3) / 4));
    attn_gate_epilogue_q8_g128_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(sdpa_out),
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc),
        T, total_ht
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int gdn_decode_strided_fp16_launch(
    const void* qkv, const void* packed, const void* ba_buf, const void* A_log, const void* dt_bias,
    void* state, void* out, int B, int row_stride, int b_off, int a_off, void* stream
) {
    if (B <= 0) return 0;
    gdn_decode_strided_fp16_kernel<<<B * 16 * 4, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const __nv_bfloat16*>(packed),
        reinterpret_cast<const __nv_bfloat16*>(ba_buf),
        reinterpret_cast<const float*>(A_log),
        reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<__half*>(state),
        reinterpret_cast<__nv_bfloat16*>(out),
        row_stride, b_off, a_off
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w8g128_gemm_a16_launch(
    const void* x, const void* w_q, const void* w_sc, void* out,
    int B, int N, int K, void* stream
) {
    if (B <= 0 || N <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const unsigned int gn = static_cast<unsigned int>((N + 3) / 4);
    if (B == 1) {
        const unsigned int gn8 = static_cast<unsigned int>((N + 7) / 8);
        w8g128_gemm_a16_kernel<1, 8><<<dim3(gn8, 1), 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),
            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);
    } else if (B <= 4) {
        w8g128_gemm_a16_kernel<4><<<dim3(gn, 1), 128, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),
            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);
    } else if (B <= 8) {
        w8g128_gemm_a16_kernel<8><<<dim3(gn, 1), 128, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),
            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);
    } else if (B <= 16) {
        w8g128_gemm_a16_kernel<16><<<dim3(gn, 1), 128, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),
            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);
    } else {
        dim3 grid(gn, static_cast<unsigned int>((B + 31) / 32));
        w8g128_gemm_a16_kernel<32><<<grid, 128, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),
            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w8g128_qkvz_ba_a16_launch(
    const void* x, const void* w_q, const void* w_sc, const void* w_ba,
    void* out_qkvz, void* out_ba, int B, void* stream
) {
    if (B <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const auto xp = reinterpret_cast<const __nv_bfloat16*>(x);
    const auto qp = reinterpret_cast<const int8_t*>(w_q);
    const auto sp = reinterpret_cast<const float*>(w_sc);
    const auto bp = reinterpret_cast<const __nv_bfloat16*>(w_ba);
    const auto oq = reinterpret_cast<__nv_bfloat16*>(out_qkvz);
    const auto ob = reinterpret_cast<__nv_bfloat16*>(out_ba);
    if (B == 1) {
        const int gn = 8192 / 8;
        w8g128_qkvz_ba_a16_kernel<1, 8><<<dim3(gn + 4, 1), 256, 0, s>>>(xp, qp, sp, bp, oq, ob, B, gn);
    } else {
        const int gn = 8192 / 4;
        w8g128_qkvz_ba_a16_kernel<4, 4><<<dim3(gn + 8, static_cast<unsigned int>((B + 3) / 4)), 128, 0, s>>>(xp, qp, sp, bp, oq, ob, B, gn);
    }
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Stage 4B+: Coarse-to-Fine Exact BF16 LM-Head Reranking (CUDA-Graph safe)
// Finds row max of INT8 LM logits and recomputes exact BF16 dot products for
// every vocab entry within `margin` of row max (typically 2-3 rows/token).
// ============================================================================
namespace {

constexpr int LM_CHUNKS = 32;
constexpr int LM_MAX_CANDS = 256;

__device__ __forceinline__ float lm_dot_1024_bf16(
    const __nv_bfloat16* __restrict__ w_row,
    const __nv_bfloat16* __restrict__ x_row
) {
    float acc = 0.0f;
    const bf16x8* wp = reinterpret_cast<const bf16x8*>(w_row);
    const bf16x8* xp = reinterpret_cast<const bf16x8*>(x_row);
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(wp[k].v);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xp[k].v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fw = __bfloat1622float2(w2[i]);
            float2 fx = __bfloat1622float2(x2[i]);
            acc = fmaf(fw.x, fx.x, acc);
            acc = fmaf(fw.y, fx.y, acc);
        }
    }
    return acc;
}

__global__ void lm_row_max_kernel(
    const __nv_bfloat16* __restrict__ logits, // [B, V]
    float* __restrict__ chunk_max,            // [B, LM_CHUNKS]
    int V
) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_vec = V >> 3;
    const __nv_bfloat16* row = logits + (int64_t)b * V;

    float mx = -INFINITY;
    if ((V & 7) == 0) {
        for (int vi = c * 256 + tid; vi < n_vec; vi += LM_CHUNKS * 256) {
            const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + (vi << 3));
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(vp[i]);
                mx = fmaxf(mx, fmaxf(f.x, f.y));
            }
        }
    } else {
        for (int col = c * 256 + tid; col < V; col += LM_CHUNKS * 256) {
            mx = fmaxf(mx, __bfloat162float(row[col]));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    __shared__ float sm[8];
    if (lane == 0) sm[warp_id] = mx;
    __syncthreads();
    if (warp_id == 0) {
        float wmx = (lane < 8) ? sm[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, off));
        }
        if (lane == 0) chunk_max[b * LM_CHUNKS + c] = wmx;
    }
}

__global__ void lm_rerank_exact_kernel(
    const __nv_bfloat16* __restrict__ x,         // [B, 1024]
    const __nv_bfloat16* __restrict__ embed,     // [V, 1024]
    const float* __restrict__ chunk_max,         // [B, LM_CHUNKS]
    __nv_bfloat16* __restrict__ logits,          // [B, V] in-place
    int V,
    float margin
) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_vec = V >> 3;

    __shared__ float s_thresh;
    __shared__ int s_ncand;
    __shared__ int s_cands[LM_MAX_CANDS];
    __shared__ alignas(16) __nv_bfloat16 sx[1024];

    if (tid < LM_CHUNKS) {
        float m = chunk_max[b * LM_CHUNKS + tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (tid == 0) {
            s_thresh = m - margin;
            s_ncand = 0;
        }
    }
    if (tid < 128) {
        *reinterpret_cast<bf16x8*>(sx + tid * 8) = *reinterpret_cast<const bf16x8*>(x + (int64_t)b * 1024 + tid * 8);
    }
    __syncthreads();

    const float thr = s_thresh;
    __nv_bfloat16* row = logits + (int64_t)b * V;

    if ((V & 7) == 0) {
        for (int vi = c * 256 + tid; vi < n_vec; vi += LM_CHUNKS * 256) {
            const int base_col = vi << 3;
            const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + base_col);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(vp[i]);
                if (f.x >= thr) {
                    const int col = base_col + 2 * i;
                    const int slot = atomicAdd(&s_ncand, 1);
                    if (slot < LM_MAX_CANDS) s_cands[slot] = col;
                    else row[col] = __float2bfloat16_rn(lm_dot_1024_bf16(embed + (int64_t)col * 1024, sx));
                }
                if (f.y >= thr) {
                    const int col = base_col + 2 * i + 1;
                    const int slot = atomicAdd(&s_ncand, 1);
                    if (slot < LM_MAX_CANDS) s_cands[slot] = col;
                    else row[col] = __float2bfloat16_rn(lm_dot_1024_bf16(embed + (int64_t)col * 1024, sx));
                }
            }
        }
    } else {
        for (int col = c * 256 + tid; col < V; col += LM_CHUNKS * 256) {
            if (__bfloat162float(row[col]) >= thr) {
                const int slot = atomicAdd(&s_ncand, 1);
                if (slot < LM_MAX_CANDS) s_cands[slot] = col;
                else row[col] = __float2bfloat16_rn(lm_dot_1024_bf16(embed + (int64_t)col * 1024, sx));
            }
        }
    }
    __syncthreads();

    int nc = s_ncand;
    if (nc > LM_MAX_CANDS) nc = LM_MAX_CANDS;
    if (nc == 0) return;

    // Eight independent candidate rows per CTA. Each warp computes the
    // same four 256-element partial sums in the original reduction order.
    for (int ci = warp_id; ci < nc; ci += 8) {
        const int col = s_cands[ci];
        float total = 0.0f;
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            const int offset = (group * 32 + lane) * 8;
            const bf16x8 wv = *reinterpret_cast<const bf16x8*>(embed + (int64_t)col * 1024 + offset);
            const bf16x8 xv = *reinterpret_cast<const bf16x8*>(sx + offset);
            const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(wv.v);
            const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(xv.v);
            float part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fw = __bfloat1622float2(w2[i]);
                const float2 fx = __bfloat1622float2(x2[i]);
                part = fmaf(fw.x, fx.x, part);
                part = fmaf(fw.y, fx.y, part);
            }
            total += warp_sum(part);
        }
        if (lane == 0) row[col] = __float2bfloat16_rn(total);
    }
}

} // namespace

extern "C" int lm_rerank_bf16_launch(
    const void* x, const void* embed, void* chunk_max, void* logits,
    int B, int V, float margin, void* stream
) {
    if (B <= 0 || V <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<unsigned int>(B), LM_CHUNKS);
    lm_row_max_kernel<<<grid, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits),
        reinterpret_cast<float*>(chunk_max),
        V
    );
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;
    lm_rerank_exact_kernel<<<grid, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(embed),
        reinterpret_cast<const float*>(chunk_max),
        reinterpret_cast<__nv_bfloat16*>(logits),
        V, margin
    );
    return static_cast<int>(cudaGetLastError());
}

// Single-pass smem-cached LM rerank for B >= 8: reads logits [B, V] from HBM once
// (31.8 MB vs 63.6 MB at B=64) by staging each contiguous chunk (15.5 KB at V=248320)
// in shared memory; guarantees exact candidates because local_max <= global_max.
namespace {

constexpr int R1_KLOC = 32;
constexpr int R1_MAX_CHUNK = 8192;

struct alignas(8) r1_cand_t {
    int32_t col;
    float val;
};

__device__ __forceinline__ float r1_dot_coop_1024(
    const __nv_bfloat16* w_row, const __nv_bfloat16* sx, int tid, int warp_id, int lane, float s_red[4]
) {
    if (tid < 128) {
        const bf16x8 wv = *reinterpret_cast<const bf16x8*>(w_row + tid * 8);
        const bf16x8 xv = *reinterpret_cast<const bf16x8*>(sx + tid * 8);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(wv.v);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xv.v);
        float part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fw = __bfloat1622float2(w2[i]);
            float2 fx = __bfloat1622float2(x2[i]);
            part = fmaf(fw.x, fx.x, part);
            part = fmaf(fw.y, fx.y, part);
        }
        part = warp_sum(part);
        if (lane == 0) s_red[warp_id] = part;
    }
    __syncthreads();
    return s_red[0] + s_red[1] + s_red[2] + s_red[3];
}

__global__ void lm_rerank_1pass_s1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ chunk_max,
    int32_t* __restrict__ chunk_cnt,
    r1_cand_t* __restrict__ cands,
    int V,
    float margin
) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int n_vec = V >> 3;
    const int v0 = (c * n_vec) / LM_CHUNKS;
    const int v1 = ((c + 1) * n_vec) / LM_CHUNKS;
    const int len_vec = v1 - v0;
    const int col0 = v0 << 3;

    __shared__ alignas(16) __nv_bfloat16 s_buf[R1_MAX_CHUNK];
    __shared__ float s_wmax[8];
    __shared__ float s_thr;
    __shared__ int s_cnt;

    const __nv_bfloat16* row = logits + static_cast<int64_t>(b) * V + col0;
    float mx = -INFINITY;
    for (int i = tid; i < len_vec; i += 256) {
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + (i << 3));
        *reinterpret_cast<bf16x8*>(s_buf + (i << 3)) = v;
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(vp[j]);
            mx = fmaxf(mx, fmaxf(f.x, f.y));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) s_wmax[warp_id] = mx;
    __syncthreads();

    if (warp_id == 0) {
        float wmx = (lane < 8) ? s_wmax[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, off));
        if (lane == 0) {
            chunk_max[b * LM_CHUNKS + c] = wmx;
            s_thr = wmx - margin;
            s_cnt = 0;
        }
    }
    __syncthreads();

    const float thr = s_thr;
    r1_cand_t* out_cands = cands + (static_cast<int64_t>(b) * LM_CHUNKS + c) * R1_KLOC;
    for (int i = tid; i < len_vec; i += 256) {
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(s_buf + (i << 3));
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(vp[j]);
            if (f.x >= thr) {
                int slot = atomicAdd(&s_cnt, 1);
                if (slot < R1_KLOC) out_cands[slot] = {col0 + (i << 3) + 2 * j, f.x};
            }
            if (f.y >= thr) {
                int slot = atomicAdd(&s_cnt, 1);
                if (slot < R1_KLOC) out_cands[slot] = {col0 + (i << 3) + 2 * j + 1, f.y};
            }
        }
    }
    __syncthreads();
    if (tid == 0) chunk_cnt[b * LM_CHUNKS + c] = (s_cnt <= R1_KLOC) ? s_cnt : -1;
}

__global__ void lm_rerank_1pass_s2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ embed,
    const float* __restrict__ chunk_max,
    const int32_t* __restrict__ chunk_cnt,
    const r1_cand_t* __restrict__ cands,
    __nv_bfloat16* __restrict__ logits,
    int V,
    float margin
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_gmax;
    __shared__ float s_cmax[LM_CHUNKS];
    __shared__ int s_ccnt[LM_CHUNKS];
    __shared__ alignas(16) __nv_bfloat16 sx[1024];
    __shared__ float s_red[4];
    __shared__ int s_hit;

    if (tid < LM_CHUNKS) {
        float m = chunk_max[b * LM_CHUNKS + tid];
        s_cmax[tid] = m;
        s_ccnt[tid] = chunk_cnt[b * LM_CHUNKS + tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (tid == 0) s_gmax = m;
    }
    *reinterpret_cast<bf16x8*>(sx + tid * 8) = *reinterpret_cast<const bf16x8*>(x + static_cast<int64_t>(b) * 1024 + tid * 8);
    __syncthreads();

    const float thr = s_gmax - margin;
    __nv_bfloat16* row = logits + static_cast<int64_t>(b) * V;
    const int n_vec = V >> 3;

    for (int c = 0; c < LM_CHUNKS; ++c) {
        if (s_cmax[c] < thr) continue;
        const int cnt = s_ccnt[c];
        if (cnt >= 0) {
            const r1_cand_t* cl = cands + (static_cast<int64_t>(b) * LM_CHUNKS + c) * R1_KLOC;
            for (int ci = 0; ci < cnt; ++ci) {
                const r1_cand_t cd = cl[ci];
                if (cd.val < thr) continue;
                const float dot = r1_dot_coop_1024(embed + static_cast<int64_t>(cd.col) * 1024, sx, tid, warp_id, lane, s_red);
                if (tid == 0) row[cd.col] = __float2bfloat16_rn(dot);
                __syncthreads();
            }
        } else {
            // Exact fallback using identical cooperative dot order when > R1_KLOC local candidates occur.
            const int col0 = ((c * n_vec) / LM_CHUNKS) << 3;
            const int col1 = (((c + 1) * n_vec) / LM_CHUNKS) << 3;
            for (int col = col0; col < col1; ++col) {
                if (tid == 0) s_hit = (__bfloat162float(row[col]) >= thr) ? 1 : 0;
                __syncthreads();
                if (s_hit) {
                    const float dot = r1_dot_coop_1024(embed + static_cast<int64_t>(col) * 1024, sx, tid, warp_id, lane, s_red);
                    if (tid == 0) row[col] = __float2bfloat16_rn(dot);
                    __syncthreads();
                }
            }
        }
    }
}

} // namespace

extern "C" int lm_rerank_bf16_1pass_launch(
    const void* x, const void* embed, void* chunk_max, void* chunk_cnt, void* cands, void* logits,
    int B, int V, float margin, void* stream
) {
    if (B <= 0 || V <= 0) return 0;
    const int n_vec = V >> 3;
    const int max_chunk_elems = ((n_vec + LM_CHUNKS - 1) / LM_CHUNKS) << 3;
    if ((V & 7) != 0 || max_chunk_elems > R1_MAX_CHUNK) {
        return lm_rerank_bf16_launch(x, embed, chunk_max, logits, B, V, margin, stream);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    dim3 g1(static_cast<unsigned int>(B), LM_CHUNKS);
    lm_rerank_1pass_s1_kernel<<<g1, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits),
        reinterpret_cast<float*>(chunk_max),
        reinterpret_cast<int32_t*>(chunk_cnt),
        reinterpret_cast<r1_cand_t*>(cands),
        V, margin
    );
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;
    lm_rerank_1pass_s2_kernel<<<static_cast<unsigned int>(B), 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(embed),
        reinterpret_cast<const float*>(chunk_max),
        reinterpret_cast<const int32_t*>(chunk_cnt),
        reinterpret_cast<const r1_cand_t*>(cands),
        reinterpret_cast<__nv_bfloat16*>(logits),
        V, margin
    );
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Stage 4C Exp 2: Group-64 Symmetric INT8 KV Cache (256 dims = 4 groups of 64)
// Scales stored in BF16 (no underflow/overflow; 3.1% overhead vs 2x KV saving).
// ============================================================================
namespace {

__device__ __forceinline__ float qtrwarp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void quant_g64_bf16x8_store(
    const bf16x8& val,
    int8_t* __restrict__ q_dst,        // row base [256]
    __nv_bfloat16* __restrict__ s_dst, // row base [4]
    int lane
) {
    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(val.v);
    float vf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(vp[i]);
        vf[2 * i] = f.x;
        vf[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = qtrwarp_max(amax);
    const float safe_max = fmaxf(amax, 1e-12f);
    const __nv_bfloat16 sc_bf = __float2bfloat16_rn(safe_max * (1.0f / 127.0f));
    const float sc_f = fmaxf(__bfloat162float(sc_bf), 1e-30f);
    store_i8x8(q_dst + lane * 8, vf, 1.0f / sc_f);
    if ((lane & 7) == 0) {
        s_dst[lane >> 3] = sc_bf;
    }
}

__global__ void attn_prep_prefill_q8_kernel(
    const __nv_bfloat16* __restrict__ qkv,      // [B, T, 5120]
    const float* __restrict__ q_norm_p1,        // [256]
    const float* __restrict__ k_norm_p1,        // [256]
    const __nv_bfloat16* __restrict__ cos_tab,  // [max_len, 64]
    const __nv_bfloat16* __restrict__ sin_tab,  // [max_len, 64]
    __nv_bfloat16* __restrict__ q_out,          // [B, 8, T, 256]
    __nv_bfloat16* __restrict__ k_tmp,          // [B, 2, T, 256] (exact BF16 for prefill SDPA)
    __nv_bfloat16* __restrict__ v_tmp,          // [B, 2, T, 256]
    int8_t* __restrict__ cache_k_q8,            // [B, 2, max_len, 256]
    __nv_bfloat16* __restrict__ cache_k_sc,     // [B, 2, max_len, 4]
    int8_t* __restrict__ cache_v_q8,            // [B, 2, max_len, 256]
    __nv_bfloat16* __restrict__ cache_v_sc,     // [B, 2, max_len, 4]
    int T,
    int max_len,
    float eps
) {
    const int t = blockIdx.x;
    const int b = blockIdx.y;
    const int z = blockIdx.z; // 0..7: Q, 8..9: K, 10..11: V
    const int lane = threadIdx.x;

    const __nv_bfloat16* row = qkv + ((int64_t)b * T + t) * 5120;
    const __nv_bfloat16* cos_row = cos_tab + (int64_t)t * 64;
    const __nv_bfloat16* sin_row = sin_tab + (int64_t)t * 64;

    if (z < 8) {
        const bf16x8 out = qknorm_rope_warp_256(row + z * 512, q_norm_p1, cos_row, sin_row, eps, lane);
        *reinterpret_cast<bf16x8*>(q_out + (((int64_t)b * 8 + z) * T + t) * 256 + lane * 8) = out;
    } else if (z < 10) {
        const int kh = z - 8;
        const bf16x8 out = qknorm_rope_warp_256(row + 4096 + kh * 256, k_norm_p1, cos_row, sin_row, eps, lane);
        *reinterpret_cast<bf16x8*>(k_tmp + (((int64_t)b * 2 + kh) * T + t) * 256 + lane * 8) = out;
        const int64_t slot = ((int64_t)b * 2 + kh) * max_len + t;
        quant_g64_bf16x8_store(out, cache_k_q8 + slot * 256, cache_k_sc + slot * 4, lane);
    } else {
        const int kh = z - 10;
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + 4608 + kh * 256 + lane * 8);
        *reinterpret_cast<bf16x8*>(v_tmp + (((int64_t)b * 2 + kh) * T + t) * 256 + lane * 8) = v;
        const int64_t slot = ((int64_t)b * 2 + kh) * max_len + t;
        quant_g64_bf16x8_store(v, cache_v_q8 + slot * 256, cache_v_sc + slot * 4, lane);
    }
}

__global__ void attn_prep_decode_q8_kernel(
    const __nv_bfloat16* __restrict__ qkv,      // [B, 5120]
    const float* __restrict__ q_norm_p1,        // [256]
    const float* __restrict__ k_norm_p1,        // [256]
    const __nv_bfloat16* __restrict__ cos_tab,  // [max_len, 64]
    const __nv_bfloat16* __restrict__ sin_tab,  // [max_len, 64]
    const int32_t* __restrict__ pos_buf,        // [1]
    __nv_bfloat16* __restrict__ q_out,          // [B, 8, 256]
    int8_t* __restrict__ cache_k_q8,            // [B, 2, max_len, 256]
    __nv_bfloat16* __restrict__ cache_k_sc,     // [B, 2, max_len, 4]
    int8_t* __restrict__ cache_v_q8,            // [B, 2, max_len, 256]
    __nv_bfloat16* __restrict__ cache_v_sc,     // [B, 2, max_len, 4]
    int max_len,
    float eps
) {
    const int b = blockIdx.x;
    const int z = blockIdx.y; // 0..7: Q, 8..9: K, 10..11: V
    const int lane = threadIdx.x;
    const int pos = pos_buf[0];

    const __nv_bfloat16* row = qkv + (int64_t)b * 5120;
    const __nv_bfloat16* cos_row = cos_tab + (int64_t)pos * 64;
    const __nv_bfloat16* sin_row = sin_tab + (int64_t)pos * 64;

    if (z < 8) {
        const bf16x8 out = qknorm_rope_warp_256(row + z * 512, q_norm_p1, cos_row, sin_row, eps, lane);
        *reinterpret_cast<bf16x8*>(q_out + ((int64_t)b * 8 + z) * 256 + lane * 8) = out;
    } else if (z < 10) {
        const int kh = z - 8;
        const bf16x8 out = qknorm_rope_warp_256(row + 4096 + kh * 256, k_norm_p1, cos_row, sin_row, eps, lane);
        const int64_t slot = ((int64_t)b * 2 + kh) * max_len + pos;
        quant_g64_bf16x8_store(out, cache_k_q8 + slot * 256, cache_k_sc + slot * 4, lane);
    } else {
        const int kh = z - 10;
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + 4608 + kh * 256 + lane * 8);
        const int64_t slot = ((int64_t)b * 2 + kh) * max_len + pos;
        quant_g64_bf16x8_store(v, cache_v_q8 + slot * 256, cache_v_sc + slot * 4, lane);
    }
}

__device__ __forceinline__ int pack_i8x4_i32(int q0, int q1, int q2, int q3) {
    unsigned int b0 = (unsigned int)(unsigned char)(signed char)q0;
    unsigned int b1 = (unsigned int)(unsigned char)(signed char)q1;
    unsigned int b2 = (unsigned int)(unsigned char)(signed char)q2;
    unsigned int b3 = (unsigned int)(unsigned char)(signed char)q3;
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ void attn_decode_splitkv_stage1_q8_quant_q(
    const __nv_bfloat16* q_ptr, int& q_pk0, int& q_pk1, float& q_sc0, float& q_sc1
) {
    constexpr float SCALE_LOG2E = 0.0625f * 1.4426950408889634f;
    const bf16x8 qv = *reinterpret_cast<const bf16x8*>(q_ptr);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(qv.v);
    float2 f0 = __bfloat1622float2(qp[0]);
    float2 f1 = __bfloat1622float2(qp[1]);
    float2 f2 = __bfloat1622float2(qp[2]);
    float2 f3 = __bfloat1622float2(qp[3]);
    // Per-4-element (1 __dp4a word) symmetric INT8 quantization: zero shuffles, 16x tighter than g64.
    float a0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    float a1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
    q_sc0 = (a0 > 0.0f) ? (a0 * (SCALE_LOG2E / 127.0f)) : 0.0f;
    q_sc1 = (a1 > 0.0f) ? (a1 * (SCALE_LOG2E / 127.0f)) : 0.0f;
    const float inv0 = (a0 > 0.0f) ? (127.0f / a0) : 0.0f;
    const float inv1 = (a1 > 0.0f) ? (127.0f / a1) : 0.0f;
    q_pk0 = pack_i8x4_i32(
        max(-127, min(127, __float2int_rn(f0.x * inv0))),
        max(-127, min(127, __float2int_rn(f0.y * inv0))),
        max(-127, min(127, __float2int_rn(f1.x * inv0))),
        max(-127, min(127, __float2int_rn(f1.y * inv0)))
    );
    q_pk1 = pack_i8x4_i32(
        max(-127, min(127, __float2int_rn(f2.x * inv1))),
        max(-127, min(127, __float2int_rn(f2.y * inv1))),
        max(-127, min(127, __float2int_rn(f3.x * inv1))),
        max(-127, min(127, __float2int_rn(f3.y * inv1)))
    );
}

__device__ __forceinline__ float attn_fma_v_i8x8_magic(float acc[8], uint2 vp, float pvu) {
    const unsigned int x = vp.x ^ 0x80808080u;
    const unsigned int y = vp.y ^ 0x80808080u;
    constexpr unsigned int M = 0x4b000000u;
    constexpr float BIAS = 8388736.0f; // 2^23 + 128
    acc[0] = fmaf(pvu, __uint_as_float(__byte_perm(x, M, 0x7440)) - BIAS, acc[0]);
    acc[1] = fmaf(pvu, __uint_as_float(__byte_perm(x, M, 0x7441)) - BIAS, acc[1]);
    acc[2] = fmaf(pvu, __uint_as_float(__byte_perm(x, M, 0x7442)) - BIAS, acc[2]);
    acc[3] = fmaf(pvu, __uint_as_float(__byte_perm(x, M, 0x7443)) - BIAS, acc[3]);
    acc[4] = fmaf(pvu, __uint_as_float(__byte_perm(y, M, 0x7440)) - BIAS, acc[4]);
    acc[5] = fmaf(pvu, __uint_as_float(__byte_perm(y, M, 0x7441)) - BIAS, acc[5]);
    acc[6] = fmaf(pvu, __uint_as_float(__byte_perm(y, M, 0x7442)) - BIAS, acc[6]);
    acc[7] = fmaf(pvu, __uint_as_float(__byte_perm(y, M, 0x7443)) - BIAS, acc[7]);
    return acc[0];
}

// Cooperative tiled shared-memory KV + hardware __dp4a INT8 Q.K (4:1 GQA head packing).
// Uses __byte_perm FP32-magic int8->float unpacking (exact, 0 spills) and streaming __ldcs KV loads.
template <int TILE>
__global__ void attn_decode_splitkv_stage1_q8_kernel(
    const __nv_bfloat16* __restrict__ q_in,       // [B, 8, 256]
    const int8_t* __restrict__ cache_k_q8,        // [B, 2, max_len, 256]
    const __nv_bfloat16* __restrict__ cache_k_sc, // [B, 2, max_len, 4]
    const int8_t* __restrict__ cache_v_q8,        // [B, 2, max_len, 256]
    const __nv_bfloat16* __restrict__ cache_v_sc, // [B, 2, max_len, 4]
    const int32_t* __restrict__ pos_buf,          // [1]
    float* __restrict__ partial_o,                // [B, 8, num_splits, 256]
    float* __restrict__ partial_lse,              // [B, 8, num_splits]
    int max_len,
    int num_splits
) {
    const int b = blockIdx.x;
    const int kh = blockIdx.y;
    const int sp = blockIdx.z;
    const int q_local = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 3; // 0..3 (exact group-64 index for all 8 dims of lane)
    const int qh = kh * 4 + q_local;
    const int col = lane * 8;

    const int seq_len = pos_buf[0] + 1;
    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int t_start = sp * chunk;
    int t_end = t_start + chunk;
    if (t_end > seq_len) t_end = seq_len;

    const int64_t out_lse_idx = ((int64_t)b * 8 + qh) * num_splits + sp;
    float* po = partial_o + out_lse_idx * 256 + col;

    if (t_start >= t_end) {
        if (lane == 0) partial_lse[out_lse_idx] = -INFINITY;
        *reinterpret_cast<float4*>(po)     = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(po + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    int q_pk0, q_pk1;
    float q_sc0, q_sc1;
    attn_decode_splitkv_stage1_q8_quant_q(
        q_in + ((int64_t)b * 8 + qh) * 256 + col, q_pk0, q_pk1, q_sc0, q_sc1
    );

    __shared__ uint2 s_k[TILE][32];
    __shared__ uint2 s_v[TILE][32];
    __shared__ float s_ks[TILE][4];
    __shared__ float s_vs[TILE][4];

    const int64_t kv_base = ((int64_t)b * 2 + kh) * max_len;
    const int8_t* k_base = cache_k_q8 + kv_base * 256 + col;
    const __nv_bfloat16* ks_base = cache_k_sc + kv_base * 4;
    const int8_t* v_base = cache_v_q8 + kv_base * 256 + col;
    const __nv_bfloat16* vs_base = cache_v_sc + kv_base * 4;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY;
    float l = 0.0f;

    int t = t_start;
    for (; t + TILE - 1 < t_end; t += TILE) {
        #pragma unroll
        for (int s = 0; s < TILE; s += 4) {
            const int u = s + q_local;
            const int tt = t + u;
            s_k[u][lane] = __ldcs(reinterpret_cast<const uint2*>(k_base + (int64_t)tt * 256));
            s_v[u][lane] = __ldcs(reinterpret_cast<const uint2*>(v_base + (int64_t)tt * 256));
            if (lane < 4) {
                s_ks[u][lane] = __bfloat162float(__ldg(ks_base + (int64_t)tt * 4 + lane));
                s_vs[u][lane] = __bfloat162float(__ldg(vs_base + (int64_t)tt * 4 + lane));
            }
        }
        __syncthreads();

        float sc[TILE];
        float m_blk = -INFINITY;
        #pragma unroll
        for (int u = 0; u < TILE; ++u) {
            const uint2 kp = s_k[u][lane];
            const float d0 = static_cast<float>(__dp4a(q_pk0, static_cast<int>(kp.x), 0));
            const float d1 = static_cast<float>(__dp4a(q_pk1, static_cast<int>(kp.y), 0));
            sc[u] = warp_sum(fmaf(d0, q_sc0, d1 * q_sc1) * s_ks[u][grp]);
            m_blk = fmaxf(m_blk, sc[u]);
        }

        const float m_new = fmaxf(m, m_blk);
        const float alpha = (t == t_start) ? 0.0f : exp2f(m - m_new);
        float pv[TILE];
        float l_add = 0.0f;
        #pragma unroll
        for (int u = 0; u < TILE; ++u) {
            const float p = exp2f(sc[u] - m_new);
            l_add += p;
            pv[u] = p * s_vs[u][grp];
        }
        l = fmaf(l, alpha, l_add);
        m = m_new;

        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= alpha;
        #pragma unroll
        for (int u = 0; u < TILE; ++u) {
            attn_fma_v_i8x8_magic(acc, s_v[u][lane], pv[u]);
        }
        __syncthreads();
    }

    for (; t < t_end; ++t) {
        const uint2 k_pk = __ldcs(reinterpret_cast<const uint2*>(k_base + (int64_t)t * 256));
        const uint2 v_pk = __ldcs(reinterpret_cast<const uint2*>(v_base + (int64_t)t * 256));
        const float k_sc = __bfloat162float(__ldg(ks_base + (int64_t)t * 4 + grp));
        const float v_sc = __bfloat162float(__ldg(vs_base + (int64_t)t * 4 + grp));

        const float d0 = static_cast<float>(__dp4a(q_pk0, static_cast<int>(k_pk.x), 0));
        const float d1 = static_cast<float>(__dp4a(q_pk1, static_cast<int>(k_pk.y), 0));
        const float score = warp_sum(fmaf(d0, q_sc0, d1 * q_sc1) * k_sc);

        const float m_new = fmaxf(m, score);
        const float alpha = (t == t_start) ? 0.0f : exp2f(m - m_new);
        const float p = exp2f(score - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;

        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= alpha;
        attn_fma_v_i8x8_magic(acc, v_pk, p * v_sc);
    }

    const float inv_l = 1.0f / l;
    *reinterpret_cast<float4*>(po) = make_float4(
        acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l
    );
    *reinterpret_cast<float4*>(po + 4) = make_float4(
        acc[4] * inv_l, acc[5] * inv_l, acc[6] * inv_l, acc[7] * inv_l
    );
    if (lane == 0) {
        partial_lse[out_lse_idx] = m + log2f(l);
    }
}

__device__ __forceinline__ float attn_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ bf16x8 qknorm_rope_warp_256_wf(
    const __nv_bfloat16* src, const float wf[8],
    const __nv_bfloat16* cos_row, const __nv_bfloat16* sin_row,
    float eps, int lane
) {
    const int col = lane * 8;
    const bf16x8 xv = *reinterpret_cast<const bf16x8*>(src + col);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(xv.v);
    float xf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xp[i]);
        xf[2 * i] = f.x; xf[2 * i + 1] = f.y;
        ss = fmaf(f.x, f.x, ss); ss = fmaf(f.y, f.y, ss);
    }
    ss = warp_sum(ss);
    const float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    float nf[8];
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        __nv_bfloat162 nb = __floats2bfloat162_rn(xf[i] * inv_rms * wf[i], xf[i + 1] * inv_rms * wf[i + 1]);
        float2 f2 = __bfloat1622float2(nb);
        nf[i] = f2.x; nf[i + 1] = f2.y;
    }
    float pair[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) pair[i] = __shfl_xor_sync(0xffffffffu, nf[i], 4);
    bf16x8 out;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out.v);
    if (lane < 8) {
        const bf16x8 cv = *reinterpret_cast<const bf16x8*>(cos_row + col);
        const bf16x8 sv = *reinterpret_cast<const bf16x8*>(sin_row + col);
        const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(cv.v);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(sv.v);
        const float sign = (lane < 4) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 c2 = __bfloat1622float2(cp[i]);
            float2 s2 = __bfloat1622float2(sp[i]);
            op[i] = __floats2bfloat162_rn(
                fmaf(nf[2 * i], c2.x, sign * pair[2 * i] * s2.x),
                fmaf(nf[2 * i + 1], c2.y, sign * pair[2 * i + 1] * s2.y));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = __floats2bfloat162_rn(nf[2 * i], nf[2 * i + 1]);
    }
    return out;
}

// Deterministic fused attn_prep_prefill + Sage2 Q_i8/Q_sc + partial K_sum / V_amax (BT=16 tokens/warp).
// Eliminates BF16 q_attn write, sage_quant_q_row, sage_k_mean, sage_v_amax, and all atomic non-determinism.
template <int BT>
__global__ void attn_prep_prefill_sage_kernel(
    const __nv_bfloat16* __restrict__ qkv,      // [B, T, 5120]
    const float* __restrict__ q_norm_p1,        // [256]
    const float* __restrict__ k_norm_p1,        // [256]
    const __nv_bfloat16* __restrict__ cos_tab,  // [max_len, 64]
    const __nv_bfloat16* __restrict__ sin_tab,  // [max_len, 64]
    int8_t* __restrict__ q_i8,                  // [B, 8, T, 256]
    float* __restrict__ q_sc,                   // [B, 8, T] (folds 0.0625 * log2(e))
    __nv_bfloat16* __restrict__ k_tmp,          // [B, 2, T, 256]
    __nv_bfloat16* __restrict__ v_tmp,          // [B, 2, T, 256]
    int8_t* __restrict__ cache_k_q8,            // [B, 2, max_len, 256]
    __nv_bfloat16* __restrict__ cache_k_sc,     // [B, 2, max_len, 4]
    int8_t* __restrict__ cache_v_q8,            // [B, 2, max_len, 256]
    __nv_bfloat16* __restrict__ cache_v_sc,     // [B, 2, max_len, 4]
    float* __restrict__ k_part,                 // [B, 2, n_blk, 256]
    float* __restrict__ v_part,                 // [B, 2, n_blk, 256]
    int T,
    int max_len,
    int n_blk,
    float eps
) {
    constexpr float SCALE_LOG2E = 0.0625f * 1.4426950408889634f;
    const int blk = blockIdx.x;
    const int t0 = blk * BT;
    const int t1 = min(t0 + BT, T);
    const int b = blockIdx.y;
    const int z = blockIdx.z; // 0..7: Q, 8..9: K, 10..11: V
    const int lane = threadIdx.x;
    const int col = lane * 8;

    if (z < 8) {
        const float4 w0 = *reinterpret_cast<const float4*>(q_norm_p1 + col);
        const float4 w1 = *reinterpret_cast<const float4*>(q_norm_p1 + col + 4);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const int64_t q_head_base = ((int64_t)b * 8 + z) * T;
        for (int t = t0; t < t1; ++t) {
            const __nv_bfloat16* row = qkv + ((int64_t)b * T + t) * 5120 + z * 512;
            const bf16x8 out = qknorm_rope_warp_256_wf(row, wf, cos_tab + (int64_t)t * 64, sin_tab + (int64_t)t * 64, eps, lane);
            const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(out.v);
            float vf[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(op[i]);
                vf[2 * i] = f.x; vf[2 * i + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            amax = fmaxf(attn_warp_max(amax), 1e-12f);
            store_i8x8(q_i8 + (q_head_base + t) * 256 + col, vf, __fdiv_rn(127.0f, amax));
            if (lane == 0) q_sc[q_head_base + t] = (amax * (1.0f / 127.0f)) * SCALE_LOG2E;
        }
    } else if (z < 10) {
        const int kh = z - 8;
        const float4 w0 = *reinterpret_cast<const float4*>(k_norm_p1 + col);
        const float4 w1 = *reinterpret_cast<const float4*>(k_norm_p1 + col + 4);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const int64_t bh_kv = (int64_t)b * 2 + kh;
        float k_acc[8] = {0.f};
        for (int t = t0; t < t1; ++t) {
            const __nv_bfloat16* row = qkv + ((int64_t)b * T + t) * 5120 + 4096 + kh * 256;
            const bf16x8 out = qknorm_rope_warp_256_wf(row, wf, cos_tab + (int64_t)t * 64, sin_tab + (int64_t)t * 64, eps, lane);
            *reinterpret_cast<bf16x8*>(k_tmp + (bh_kv * T + t) * 256 + col) = out;
            const int64_t slot = bh_kv * max_len + t;
            quant_g64_bf16x8_store(out, cache_k_q8 + slot * 256, cache_k_sc + slot * 4, lane);
            const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(out.v);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(op[i]);
                k_acc[2 * i] += f.x; k_acc[2 * i + 1] += f.y;
            }
        }
        float* kp = k_part + (bh_kv * n_blk + blk) * 256 + col;
        *reinterpret_cast<float4*>(kp)     = make_float4(k_acc[0], k_acc[1], k_acc[2], k_acc[3]);
        *reinterpret_cast<float4*>(kp + 4) = make_float4(k_acc[4], k_acc[5], k_acc[6], k_acc[7]);
    } else {
        const int kh = z - 10;
        const int64_t bh_kv = (int64_t)b * 2 + kh;
        float v_max[8] = {0.f};
        for (int t = t0; t < t1; ++t) {
            const bf16x8 v = *reinterpret_cast<const bf16x8*>(qkv + ((int64_t)b * T + t) * 5120 + 4608 + kh * 256 + col);
            *reinterpret_cast<bf16x8*>(v_tmp + (bh_kv * T + t) * 256 + col) = v;
            const int64_t slot = bh_kv * max_len + t;
            quant_g64_bf16x8_store(v, cache_v_q8 + slot * 256, cache_v_sc + slot * 4, lane);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(vp[i]);
                v_max[2 * i] = fmaxf(v_max[2 * i], fabsf(f.x));
                v_max[2 * i + 1] = fmaxf(v_max[2 * i + 1], fabsf(f.y));
            }
        }
        float* vp = v_part + (bh_kv * n_blk + blk) * 256 + col;
        *reinterpret_cast<float4*>(vp)     = make_float4(v_max[0], v_max[1], v_max[2], v_max[3]);
        *reinterpret_cast<float4*>(vp + 4) = make_float4(v_max[4], v_max[5], v_max[6], v_max[7]);
    }
}

__global__ void attn_sage_reduce_kv_stats_kernel(
    const float* __restrict__ k_part,   // [B, 2, n_blk, 256]
    const float* __restrict__ v_part,   // [B, 2, n_blk, 256]
    float* __restrict__ k_mean,         // [B, 2, 256]
    float* __restrict__ v_amax,         // [B, 2, 256]
    int n_blk,
    float inv_T
) {
    const int64_t bh_kv = blockIdx.x;
    const int col = threadIdx.x * 8;
    const float* kp = k_part + bh_kv * n_blk * 256 + col;
    const float* vp = v_part + bh_kv * n_blk * 256 + col;
    float ka[8] = {0.f};
    float vm[8] = {0.f};
    for (int i = 0; i < n_blk; ++i) {
        const float4 k0 = *reinterpret_cast<const float4*>(kp + (int64_t)i * 256);
        const float4 k1 = *reinterpret_cast<const float4*>(kp + (int64_t)i * 256 + 4);
        const float4 v0 = *reinterpret_cast<const float4*>(vp + (int64_t)i * 256);
        const float4 v1 = *reinterpret_cast<const float4*>(vp + (int64_t)i * 256 + 4);
        ka[0] += k0.x; ka[1] += k0.y; ka[2] += k0.z; ka[3] += k0.w;
        ka[4] += k1.x; ka[5] += k1.y; ka[6] += k1.z; ka[7] += k1.w;
        vm[0] = fmaxf(vm[0], v0.x); vm[1] = fmaxf(vm[1], v0.y); vm[2] = fmaxf(vm[2], v0.z); vm[3] = fmaxf(vm[3], v0.w);
        vm[4] = fmaxf(vm[4], v1.x); vm[5] = fmaxf(vm[5], v1.y); vm[6] = fmaxf(vm[6], v1.z); vm[7] = fmaxf(vm[7], v1.w);
    }
    float* km = k_mean + bh_kv * 256 + col;
    float* va = v_amax + bh_kv * 256 + col;
    *reinterpret_cast<float4*>(km)     = make_float4(ka[0] * inv_T, ka[1] * inv_T, ka[2] * inv_T, ka[3] * inv_T);
    *reinterpret_cast<float4*>(km + 4) = make_float4(ka[4] * inv_T, ka[5] * inv_T, ka[6] * inv_T, ka[7] * inv_T);
    *reinterpret_cast<float4*>(va)     = make_float4(vm[0], vm[1], vm[2], vm[3]);
    *reinterpret_cast<float4*>(va + 4) = make_float4(vm[4], vm[5], vm[6], vm[7]);
}

} // namespace

extern "C" int attn_prep_prefill_sage_launch(
    const void* qkv, const void* q_norm_p1, const void* k_norm_p1,
    const void* cos_tab, const void* sin_tab,
    void* q_i8, void* q_sc, void* k_tmp, void* v_tmp,
    void* cache_k_q8, void* cache_k_sc, void* cache_v_q8, void* cache_v_sc,
    void* k_part, void* v_part, void* k_mean, void* v_amax,
    int B, int T, int max_len, float eps, void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    constexpr int BT = 16;
    const int n_blk = (T + BT - 1) / BT;
    dim3 grid(n_blk, B, 12);
    attn_prep_prefill_sage_kernel<BT><<<grid, 32, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const float*>(q_norm_p1),
        reinterpret_cast<const float*>(k_norm_p1),
        reinterpret_cast<const __nv_bfloat16*>(cos_tab),
        reinterpret_cast<const __nv_bfloat16*>(sin_tab),
        reinterpret_cast<int8_t*>(q_i8),
        reinterpret_cast<float*>(q_sc),
        reinterpret_cast<__nv_bfloat16*>(k_tmp),
        reinterpret_cast<__nv_bfloat16*>(v_tmp),
        reinterpret_cast<int8_t*>(cache_k_q8),
        reinterpret_cast<__nv_bfloat16*>(cache_k_sc),
        reinterpret_cast<int8_t*>(cache_v_q8),
        reinterpret_cast<__nv_bfloat16*>(cache_v_sc),
        reinterpret_cast<float*>(k_part),
        reinterpret_cast<float*>(v_part),
        T, max_len, n_blk, eps
    );
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;
    attn_sage_reduce_kv_stats_kernel<<<B * 2, 32, 0, s>>>(
        reinterpret_cast<const float*>(k_part),
        reinterpret_cast<const float*>(v_part),
        reinterpret_cast<float*>(k_mean),
        reinterpret_cast<float*>(v_amax),
        n_blk, 1.0f / static_cast<float>(T)
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int attn_prep_prefill_q8_launch(
    const void* qkv, const void* q_norm_p1, const void* k_norm_p1,
    const void* cos_tab, const void* sin_tab,
    void* q_out, void* k_tmp, void* v_tmp,
    void* cache_k_q8, void* cache_k_sc, void* cache_v_q8, void* cache_v_sc,
    int B, int T, int max_len, float eps, void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    dim3 grid(T, B, 12);
    attn_prep_prefill_q8_kernel<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const float*>(q_norm_p1),
        reinterpret_cast<const float*>(k_norm_p1),
        reinterpret_cast<const __nv_bfloat16*>(cos_tab),
        reinterpret_cast<const __nv_bfloat16*>(sin_tab),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_tmp),
        reinterpret_cast<__nv_bfloat16*>(v_tmp),
        reinterpret_cast<int8_t*>(cache_k_q8),
        reinterpret_cast<__nv_bfloat16*>(cache_k_sc),
        reinterpret_cast<int8_t*>(cache_v_q8),
        reinterpret_cast<__nv_bfloat16*>(cache_v_sc),
        T, max_len, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int attn_prep_decode_q8_launch(
    const void* qkv, const void* q_norm_p1, const void* k_norm_p1,
    const void* cos_tab, const void* sin_tab, const void* pos_buf,
    void* q_out,
    void* cache_k_q8, void* cache_k_sc, void* cache_v_q8, void* cache_v_sc,
    int B, int max_len, float eps, void* stream
) {
    if (B <= 0) return 0;
    dim3 grid(B, 12);
    attn_prep_decode_q8_kernel<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const float*>(q_norm_p1),
        reinterpret_cast<const float*>(k_norm_p1),
        reinterpret_cast<const __nv_bfloat16*>(cos_tab),
        reinterpret_cast<const __nv_bfloat16*>(sin_tab),
        reinterpret_cast<const int32_t*>(pos_buf),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<int8_t*>(cache_k_q8),
        reinterpret_cast<__nv_bfloat16*>(cache_k_sc),
        reinterpret_cast<int8_t*>(cache_v_q8),
        reinterpret_cast<__nv_bfloat16*>(cache_v_sc),
        max_len, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int attn_decode_gqa_gated_q8_launch(
    const void* q_in,
    const void* cache_k_q8, const void* cache_k_sc,
    const void* cache_v_q8, const void* cache_v_sc,
    const void* qkv, const void* pos_buf,
    void* partial_o, void* partial_lse, void* out,
    int B, int max_len, int num_splits, void* stream
) {
    if (B <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid1(B, 2, num_splits);
    if (B >= 32) {
        attn_decode_splitkv_stage1_q8_kernel<16><<<grid1, 128, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_in),
            reinterpret_cast<const int8_t*>(cache_k_q8),
            reinterpret_cast<const __nv_bfloat16*>(cache_k_sc),
            reinterpret_cast<const int8_t*>(cache_v_q8),
            reinterpret_cast<const __nv_bfloat16*>(cache_v_sc),
            reinterpret_cast<const int32_t*>(pos_buf),
            reinterpret_cast<float*>(partial_o),
            reinterpret_cast<float*>(partial_lse),
            max_len, num_splits
        );
    } else {
        attn_decode_splitkv_stage1_q8_kernel<8><<<grid1, 128, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_in),
            reinterpret_cast<const int8_t*>(cache_k_q8),
            reinterpret_cast<const __nv_bfloat16*>(cache_k_sc),
            reinterpret_cast<const int8_t*>(cache_v_q8),
            reinterpret_cast<const __nv_bfloat16*>(cache_v_sc),
            reinterpret_cast<const int32_t*>(pos_buf),
            reinterpret_cast<float*>(partial_o),
            reinterpret_cast<float*>(partial_lse),
            max_len, num_splits
        );
    }
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;

    dim3 grid2(B, 8);
    attn_decode_merge_gated_kernel<<<grid2, 32, 0, s>>>(
        reinterpret_cast<const float*>(partial_o),
        reinterpret_cast<const float*>(partial_lse),
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<__nv_bfloat16*>(out),
        num_splits
    );
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Stage 5D-2: LM-Head-Only W6g128_sym (4+2 Split) + H_128 Rotation Copy
//   lm_w6_lo4: [V, 512] uint8 (2x 4-bit low crumbs per byte, biased +31 -> 0..62)
//   lm_w6_hi2: [V, 256] uint8 (4x 2-bit high crumbs per byte)
//   lm_w6_sc:  [V, 8]   fp16  (symmetric group-128 scale)
// Unrotated h_norm stays intact for exact BF16 lm_rerank_bf16_launch.
// ============================================================================
namespace {

__global__ void fwht_1024_copy_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [B, 1024]
    __nv_bfloat16* __restrict__ x_rot         // [B, 1024]
) {
    const int b = blockIdx.x;
    const int g = threadIdx.x >> 5;   // 0..7 (8 groups of 128)
    const int lane = threadIdx.x & 31;
    const int col = g * 128 + lane * 4;
    const bf16x4 xv = *reinterpret_cast<const bf16x4*>(x_in + (int64_t)b * 1024 + col);
    float4 f = bf16x4_to_float4(xv);
    fwht_128_warp(f.x, f.y, f.z, f.w);
    *reinterpret_cast<bf16x4*>(x_rot + (int64_t)b * 1024 + col) = float4_to_bf16x4(f);
}

template <int BM, int WARPS_PER_BLK, bool FUSE_BA = false>
__global__ void w6a16_g128_lm_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_rot,  // [B, 1024]
    const uint8_t* __restrict__ w_lo4,        // [V, 512]
    const uint8_t* __restrict__ w_hi2,        // [V, 256]
    const __half* __restrict__ w_sc,          // [V, 8]
    __nv_bfloat16* __restrict__ out,          // [B, V]
    int B,
    int V,
    const __nv_bfloat16* w_ba = nullptr,
    __nv_bfloat16* out_ba = nullptr
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS_PER_BLK + warp_id;
    // The final eight CTAs compute the 32 unquantized scalar gate rows.
    if constexpr (FUSE_BA) {
        if (n >= V) {
            const int gate = n - V;
            float sum = 0.0f;
            #pragma unroll
            for (int k = lane * 8; k < 1024; k += 256) {
                const bf16x8 w = *reinterpret_cast<const bf16x8*>(w_ba + gate * 1024 + k);
                const bf16x8 x = *reinterpret_cast<const bf16x8*>(x_rot + k);
                const auto* wp = reinterpret_cast<const __nv_bfloat162*>(w.v);
                const auto* xp = reinterpret_cast<const __nv_bfloat162*>(x.v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(wp[j]);
                    const float2 xf = __bfloat1622float2(xp[j]);
                    sum = fmaf(wf.x, xf.x, sum);
                    sum = fmaf(wf.y, xf.y, sum);
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) out_ba[gate] = __float2bfloat16_rn(sum);
            return;
        }
    }
    if (n >= V) return;

    const int b0 = blockIdx.y * BM;
    const int valid_b = (b0 + BM <= B) ? BM : (B - b0);
    const int k = lane * 32;

    const uint4 lo_v = __ldcs(reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16));
    const uint2 hi_v = __ldcs(reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8));
    const float sc = __half2float(__ldcs(w_sc + (int64_t)n * 8 + (lane >> 2)));
    const uint8_t* lo_b = reinterpret_cast<const uint8_t*>(&lo_v);
    const uint8_t* hi_b = reinterpret_cast<const uint8_t*>(&hi_v);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    // Unpack 8 weights at a time (keeps only 8 wf regs + 6 packed regs -> 0 spills at BM=4/8).
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bi = c * 4 + i;
            const uint8_t bl = lo_b[bi];
            const uint8_t bh = hi_b[bi >> 1];
            const int sh = (bi & 1) << 2;
            const int u0 = static_cast<int>(bl & 0x0Fu) | ((static_cast<int>(bh >> sh) & 0x03) << 4);
            const int u1 = static_cast<int>(bl >> 4)    | ((static_cast<int>(bh >> (sh + 2)) & 0x03) << 4);
            wf[2 * i]     = static_cast<float>(u0 - 31);
            wf[2 * i + 1] = static_cast<float>(u1 - 31);
        }
        if (valid_b == BM) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                const uint4 xu_ = __ldg(reinterpret_cast<const uint4*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu_);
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
                const uint4 xu_ = __ldg(reinterpret_cast<const uint4*>(x_rot + (int64_t)(b0 + m) * 1024 + k + c * 8));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu_);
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
            if (lane == 0) out[(int64_t)(b0 + m) * V + n] = __float2bfloat16_rn(tot);
        }
    }
}

} // namespace

extern "C" int fwht_1024_copy_launch(const void* x_in, void* x_rot, int B, void* stream) {
    if (B <= 0) return 0;
    fwht_1024_copy_kernel<<<static_cast<unsigned int>(B), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in),
        reinterpret_cast<__nv_bfloat16*>(x_rot)
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w6_qkvz_ba_launch(
    const void* x, const void* lo, const void* hi, const void* sc, const void* ba,
    void* out, void* gates, void* stream
) {
    constexpr int rows = 8192;
    w6a16_g128_lm_gemv_kernel<1, 4, true>
        <<<(rows + 32) / 4, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
            static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
            static_cast<__nv_bfloat16*>(out), 1, rows,
            static_cast<const __nv_bfloat16*>(ba), static_cast<__nv_bfloat16*>(gates));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w6a16_g128_lm_gemv_launch(
    const void* x_rot, const void* w_lo4, const void* w_hi2, const void* w_sc, void* out,
    int B, int V, void* stream
) {
    if (B <= 0 || V <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const __nv_bfloat16* x_p = reinterpret_cast<const __nv_bfloat16*>(x_rot);
    const uint8_t* lo_p = reinterpret_cast<const uint8_t*>(w_lo4);
    const uint8_t* hi_p = reinterpret_cast<const uint8_t*>(w_hi2);
    const __half* sc_p = reinterpret_cast<const __half*>(w_sc);
    __nv_bfloat16* o_p = reinterpret_cast<__nv_bfloat16*>(out);
    if (B == 1) {
        dim3 grid((static_cast<unsigned int>(V) + 3u) >> 2, 1u);
        w6a16_g128_lm_gemv_kernel<1, 4><<<grid, 128, 0, s>>>(x_p, lo_p, hi_p, sc_p, o_p, B, V);
    } else {
        dim3 grid((static_cast<unsigned int>(V) + 3u) >> 2, (static_cast<unsigned int>(B) + 1u) >> 1);
        w6a16_g128_lm_gemv_kernel<2, 4><<<grid, 128, 0, s>>>(x_p, lo_p, hi_p, sc_p, o_p, B, V);
    }
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Stage 7A: Window-Unrolled Read-Only FP16 S0 GDN Decode (W=32, B >= 64 only)
//   - 1 block = 1 (b, h) head: reads win_k/win_u once, reads S0 once with __ldcs
//     streaming hint, writes ZERO bytes to S0 during steps w = 0..31.
//   - Half-warp uint4 dot products process 8 window slots per iteration.
//   - Flush kernel exits immediately on w != 31; folds window into FP16 S0 on w == 31.
// ============================================================================
namespace {

constexpr int GDN_WIN_W = 32;

__device__ __forceinline__ float hwarp16_sum(float v, unsigned int mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_cs(
    const __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    int64_t b, int c, int C, int row_stride
) {
    const int64_t bc = b * C + c;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(packed + b * row_stride + c);
    const uint4 su = __ldcs(reinterpret_cast<const uint4*>(conv_state + bc * 4));
    bf16x8 st = *reinterpret_cast<const bf16x8*>(&su);
    const uint4 wtu = __ldg(reinterpret_cast<const uint4*>(conv_w + static_cast<int64_t>(c) * 4));
    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(&wtu);
    st.v[0] = st.v[1]; st.v[1] = st.v[2]; st.v[2] = st.v[3]; st.v[3] = __low2bfloat16(x2);
    st.v[4] = st.v[5]; st.v[5] = st.v[6]; st.v[6] = st.v[7]; st.v[7] = __high2bfloat16(x2);
    __stcs(reinterpret_cast<uint4*>(conv_state + bc * 4), *reinterpret_cast<const uint4*>(&st));
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(st.v);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wt.v);
    const float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);
    const float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
    const float acc0 = fmaf(s23.y, w23.y, fmaf(s23.x, w23.x, fmaf(s01.y, w01.y, s01.x * w01.x)));
    const float2 s45 = __bfloat1622float2(sp[2]), s67 = __bfloat1622float2(sp[3]);
    const float2 w45 = __bfloat1622float2(wp[2]), w67 = __bfloat1622float2(wp[3]);
    const float acc1 = fmaf(s67.y, w67.y, fmaf(s67.x, w67.x, fmaf(s45.y, w45.y, s45.x * w45.x)));
    return __floats2bfloat162_rn(silu_f(acc0), silu_f(acc1));
}

// 4-Stage head-local mega-kernel for B >= 64 GDN decode (num_k == num_v == 16):
//   Conv1D + SiLU  ->  Win32 RO FP16 GDN  ->  GatedRMSNorm  ->  FWHT H_128 + INT8 g128
// Streaming cache hints (__ldcs/__stcs) on conv_state and __ldcs on s0/win_k/win_u prevent L2 thrashing.
__global__ void gdn_mega_win32_b64_kernel(
    const __nv_bfloat16* __restrict__ packed,     // [B, 8192] (q:0, k:2048, v:4096, z:6144)
    __nv_bfloat16* __restrict__ conv_state,       // [B, 6144, 4] bf16 in-place (disjoint per head)
    const __nv_bfloat16* __restrict__ conv_w,     // [6144, 4] bf16
    const __nv_bfloat16* __restrict__ ba_buf,     // [B, 32] bf16
    const float* __restrict__ A_log,              // [16] fp32
    const float* __restrict__ dt_bias,            // [16] fp32
    const float* __restrict__ norm_w,             // [128] fp32
    const __half* __restrict__ s0,                // [B, 16, 128, 128] fp16 (read-only)
    __half* __restrict__ win_k,                   // [B, 16, 32, 128] fp16
    __half* __restrict__ win_u,                   // [B, 16, 32, 128] fp16
    float* __restrict__ win_g,                    // [B, 16, 32] fp32 (cumulative <= 0)
    const int32_t* __restrict__ win_pos,          // [1] in 0..31
    int8_t* __restrict__ out_q,                   // [B, 2048] int8
    float* __restrict__ out_sc,                   // [B, 16] fp32
    int row_stride,
    int z_off,
    float eps
) {
    constexpr int H = 16, D = 128, C = 3 * H * D;
    constexpr float INV_SQRT_D = 0.08838834764831845f, L2_EPS = 1e-6f;
    const int64_t bh = blockIdx.x, b = bh >> 4;
    const int h = static_cast<int>(bh & 15);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int vx = tid & 15, ky = tid >> 4, v_col = vx * 8;
    const int w = win_pos[0];

    __shared__ __nv_bfloat16 s_q_bf[D], s_k_bf[D], s_v_bf[D];
    __shared__ float s_q[D], s_k[D];
    __shared__ float s_q_ws[4], s_k_ws[4], s_kq_ws[4];
    __shared__ float s_g_cur, s_beta, s_kq_dot;
    __shared__ float s_wg[GDN_WIN_W], s_dk[GDN_WIN_W], s_dq[GDN_WIN_W];
    __shared__ float s_red_k[8][16][8], s_red_q[8][16][8];

    {
        const int c_off = (tid & 63) * 2;
        if (tid < 64) {
            *reinterpret_cast<__nv_bfloat162*>(s_q_bf + c_off) = conv1d_pair_bf16_cs(packed, conv_state, conv_w, b, h * D + c_off, C, row_stride);
            *reinterpret_cast<__nv_bfloat162*>(s_v_bf + c_off) = conv1d_pair_bf16_cs(packed, conv_state, conv_w, b, 2 * H * D + h * D + c_off, C, row_stride);
        } else {
            *reinterpret_cast<__nv_bfloat162*>(s_k_bf + c_off) = conv1d_pair_bf16_cs(packed, conv_state, conv_w, b, H * D + h * D + c_off, C, row_stride);
        }
    }
    if (tid < w) s_wg[tid] = win_g[bh * GDN_WIN_W + tid];
    if (tid == 0) {
        const float b_f = __bfloat162float(ba_buf[b * 32 + h]);
        const float a_f = __bfloat162float(ba_buf[b * 32 + 16 + h]);
        const float x_sp = a_f + dt_bias[h];
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        const float g_step = -expf(A_log[h]) * sp;
        const float g_prev = (w > 0) ? win_g[bh * GDN_WIN_W + w - 1] : 0.0f;
        const float g_cur = g_prev + g_step;
        s_g_cur = g_cur;
        s_beta = 1.0f / (1.0f + expf(-b_f));
        win_g[bh * GDN_WIN_W + w] = g_cur;
    }
    __syncthreads();

    const float q_raw = __bfloat162float(s_q_bf[tid]);
    const float k_raw = __bfloat162float(s_k_bf[tid]);
    const float q_w = warp_sum(q_raw * q_raw);
    const float k_w = warp_sum(k_raw * k_raw);
    const float kq_w = warp_sum(q_raw * k_raw);
    if (lane == 0) { s_q_ws[warp_id] = q_w; s_k_ws[warp_id] = k_w; s_kq_ws[warp_id] = kq_w; }
    __syncthreads();

    const float q_inv = rsqrtf(s_q_ws[0] + s_q_ws[1] + s_q_ws[2] + s_q_ws[3] + L2_EPS) * INV_SQRT_D;
    const float k_inv = rsqrtf(s_k_ws[0] + s_k_ws[1] + s_k_ws[2] + s_k_ws[3] + L2_EPS);
    s_q[tid] = q_raw * q_inv;
    s_k[tid] = k_raw * k_inv;
    if (tid == 0) s_kq_dot = (s_kq_ws[0] + s_kq_ws[1] + s_kq_ws[2] + s_kq_ws[3]) * (q_inv * k_inv);
    __half* wk_head = win_k + bh * (GDN_WIN_W * D);
    __half* wu_head = win_u + bh * (GDN_WIN_W * D);
    wk_head[w * D + tid] = __float2half_rn(k_raw * k_inv);
    __syncthreads();

    const __half* S_head = s0 + bh * (D * D);
    float yk[8] = {0.f}, yq[8] = {0.f};
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int k_idx = ky + r * 8;
        const uint4 sp = __ldcs(reinterpret_cast<const uint4*>(S_head + k_idx * D + v_col));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sp.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sp.w));
        const float kk = s_k[k_idx], qq = s_q[k_idx];
        yk[0] = fmaf(f0.x, kk, yk[0]); yk[1] = fmaf(f0.y, kk, yk[1]);
        yk[2] = fmaf(f1.x, kk, yk[2]); yk[3] = fmaf(f1.y, kk, yk[3]);
        yk[4] = fmaf(f2.x, kk, yk[4]); yk[5] = fmaf(f2.y, kk, yk[5]);
        yk[6] = fmaf(f3.x, kk, yk[6]); yk[7] = fmaf(f3.y, kk, yk[7]);
        yq[0] = fmaf(f0.x, qq, yq[0]); yq[1] = fmaf(f0.y, qq, yq[1]);
        yq[2] = fmaf(f1.x, qq, yq[2]); yq[3] = fmaf(f1.y, qq, yq[3]);
        yq[4] = fmaf(f2.x, qq, yq[4]); yq[5] = fmaf(f2.y, qq, yq[5]);
        yq[6] = fmaf(f3.x, qq, yq[6]); yq[7] = fmaf(f3.y, qq, yq[7]);
    }
    const float g_cur = s_g_cur, e_gcur = expf(g_cur);
    float vpc[8] = {0.f}, oc[8] = {0.f};
    if (w > 0) {
        float rk[8], rq[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { rk[j] = s_k[v_col + j]; rq[j] = s_q[v_col + j]; }
        const unsigned int hmask = (ky & 1) ? 0xffff0000u : 0x0000ffffu;
        for (int i = ky; i < w; i += 8) {
            const uint4 wpk = __ldcs(reinterpret_cast<const uint4*>(wk_head + i * D + v_col));
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wpk.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wpk.y));
            const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wpk.z));
            const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wpk.w));
            float dk = hwarp16_sum(w0.x*rk[0]+w0.y*rk[1]+w1.x*rk[2]+w1.y*rk[3]+w2.x*rk[4]+w2.y*rk[5]+w3.x*rk[6]+w3.y*rk[7], hmask);
            float dq = hwarp16_sum(w0.x*rq[0]+w0.y*rq[1]+w1.x*rq[2]+w1.y*rq[3]+w2.x*rq[4]+w2.y*rq[5]+w3.x*rq[6]+w3.y*rq[7], hmask);
            if (vx == 0) { const float dec = expf(g_cur - s_wg[i]); s_dk[i] = dec * dk; s_dq[i] = dec * dq; }
        }
        __syncthreads();
        for (int i = ky; i < w; i += 8) {
            const float ck = s_dk[i], cq = s_dq[i];
            const uint4 upk = __ldcs(reinterpret_cast<const uint4*>(wu_head + i * D + v_col));
            const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&upk.x));
            const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&upk.y));
            const float2 u2 = __half22float2(*reinterpret_cast<const __half2*>(&upk.z));
            const float2 u3 = __half22float2(*reinterpret_cast<const __half2*>(&upk.w));
            vpc[0] = fmaf(ck, u0.x, vpc[0]); vpc[1] = fmaf(ck, u0.y, vpc[1]);
            vpc[2] = fmaf(ck, u1.x, vpc[2]); vpc[3] = fmaf(ck, u1.y, vpc[3]);
            vpc[4] = fmaf(ck, u2.x, vpc[4]); vpc[5] = fmaf(ck, u2.y, vpc[5]);
            vpc[6] = fmaf(ck, u3.x, vpc[6]); vpc[7] = fmaf(ck, u3.y, vpc[7]);
            oc[0] = fmaf(cq, u0.x, oc[0]); oc[1] = fmaf(cq, u0.y, oc[1]);
            oc[2] = fmaf(cq, u1.x, oc[2]); oc[3] = fmaf(cq, u1.y, oc[3]);
            oc[4] = fmaf(cq, u2.x, oc[4]); oc[5] = fmaf(cq, u2.y, oc[5]);
            oc[6] = fmaf(cq, u3.x, oc[6]); oc[7] = fmaf(cq, u3.y, oc[7]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_red_k[ky][vx][j] = fmaf(yk[j], e_gcur, vpc[j]);
        s_red_q[ky][vx][j] = fmaf(yq[j], e_gcur, oc[j]);
    }
    __syncthreads();

    if (warp_id == 0) {
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (ky == 0) {
            float vp[8] = {0.f}, oq[8] = {0.f};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { vp[j] += s_red_k[r][vx][j]; oq[j] += s_red_q[r][vx][j]; }
            }
            const bf16x8 vbf = *reinterpret_cast<const bf16x8*>(s_v_bf + v_col);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(vbf.v);
            const float2 v0 = __bfloat1622float2(v2[0]), v1 = __bfloat1622float2(v2[1]);
            const float2 v2f = __bfloat1622float2(v2[2]), v3 = __bfloat1622float2(v2[3]);
            const float beta = s_beta, kq_dot = s_kq_dot;
            float uw[8] = {(v0.x-vp[0])*beta, (v0.y-vp[1])*beta, (v1.x-vp[2])*beta, (v1.y-vp[3])*beta,
                           (v2f.x-vp[4])*beta, (v2f.y-vp[5])*beta, (v3.x-vp[6])*beta, (v3.y-vp[7])*beta};
            uint4 upk; __half2* up = reinterpret_cast<__half2*>(&upk);
            #pragma unroll
            for (int j = 0; j < 4; ++j) up[j] = __floats2half2_rn(uw[2*j], uw[2*j+1]);
            *reinterpret_cast<uint4*>(wu_head + w * D + v_col) = upk;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat162 ob = __floats2bfloat162_rn(fmaf(kq_dot, uw[2*j], oq[2*j]), fmaf(kq_dot, uw[2*j+1], oq[2*j+1]));
                const float2 of = __bfloat1622float2(ob);
                vals[2*j] = of.x; vals[2*j+1] = of.y;
                ss = fmaf(of.x, of.x, ss); ss = fmaf(of.y, of.y, ss);
            }
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        if (ky == 0) {
            const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
            const bf16x8 zv = *reinterpret_cast<const bf16x8*>(packed + b * row_stride + z_off + h * D + v_col);
            const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(zv.v);
            const float4 w0 = *reinterpret_cast<const float4*>(norm_w + v_col);
            const float4 w1 = *reinterpret_cast<const float4*>(norm_w + v_col + 4);
            const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fz = __bfloat1622float2(zp[i]);
                vals[2*i] = vals[2*i] * inv_rms * wf[2*i] * silu_f(fz.x);
                vals[2*i+1] = vals[2*i+1] * inv_rms * wf[2*i+1] * silu_f(fz.y);
            }
        }
        fwht_128_halfwarp(vals);
        // A null scale destination selects the W8A16 projection path.
        // Store the rotated values once, without an INT8 round trip.
        if (out_sc == nullptr) {
            if (ky == 0) {
                bf16x8 yv;
                auto* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    yp[i] = __floats2bfloat162_rn(vals[2*i], vals[2*i+1]);
                reinterpret_cast<bf16x8*>(out_q)[(bh * D + v_col) / 8] = yv;
            }
            return;
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vals[i]));
        amax = halfwarp_max(amax);
        if (ky == 0) {
            const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
            store_i8x8(out_q + bh * D + v_col, vals, 127.0f / fmaxf(amax, 1e-12f));
            if (vx == 0) out_sc[bh] = sc;
        }
    }
}

__global__ void gdn_win32_flush_all18_kernel(
    __half* __restrict__ s0_all,
    const __half* __restrict__ win_k_all,
    const __half* __restrict__ win_u_all,
    const float* __restrict__ win_g_all,
    const int32_t* __restrict__ win_pos,
    int total_bh
) {
    if (win_pos[0] != GDN_WIN_W - 1) return;
    constexpr int D = 128;
    const int tid = threadIdx.x;
    const int vx = tid & 3;
    const int ky = tid >> 2;

    __shared__ float s_dec[GDN_WIN_W];
    __shared__ float4 s_wu[GDN_WIN_W][8];
    __shared__ float s_wk[GDN_WIN_W][D];

    for (int64_t bh = blockIdx.x; bh < total_bh; bh += gridDim.x) {
        const float g_last = win_g_all[bh * GDN_WIN_W + (GDN_WIN_W - 1)];
        const float decay = expf(g_last);
        if (tid < GDN_WIN_W) s_dec[tid] = expf(g_last - win_g_all[bh * GDN_WIN_W + tid]);
        __syncthreads();

        // Load and decay win_k ONCE per (layer, b, h) head (4x reuse across all 4 v_tiles!).
        const __half* wk_head = win_k_all + bh * (GDN_WIN_W * D);
        for (int idx = tid; idx < GDN_WIN_W * D; idx += 128) {
            const int wi = idx >> 7;
            s_wk[wi][idx & 127] = __half2float(__ldg(wk_head + idx)) * s_dec[wi];
        }
        const __half* wu_head = win_u_all + bh * (GDN_WIN_W * D);
        __half* S_head = s0_all + bh * (D * D);

        #pragma unroll 1
        for (int v_tile = 0; v_tile < 4; ++v_tile) {
            const int v_col = v_tile * 32 + vx * 8;
            for (int i = tid; i < GDN_WIN_W * 8; i += 128) {
                const int wi = i >> 3;
                const int c = i & 7;
                const uint2 upk = __ldg(reinterpret_cast<const uint2*>(wu_head + wi * D + v_tile * 32 + c * 4));
                const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&upk.x));
                const float2 u23 = __half22float2(*reinterpret_cast<const __half2*>(&upk.y));
                s_wu[wi][c] = make_float4(u01.x, u01.y, u23.x, u23.y);
            }
            __syncthreads();

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int k_idx = ky + r * 32;
                const uint4 sp = *reinterpret_cast<const uint4*>(S_head + k_idx * D + v_col);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sp.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sp.w));
                float s0v = f0.x * decay, s1v = f0.y * decay, s2v = f1.x * decay, s3v = f1.y * decay;
                float s4v = f2.x * decay, s5v = f2.y * decay, s6v = f3.x * decay, s7v = f3.y * decay;

                #pragma unroll
                for (int wi = 0; wi < GDN_WIN_W; ++wi) {
                    const float kw = s_wk[wi][k_idx];
                    const float4 u0 = s_wu[wi][vx * 2];
                    const float4 u1 = s_wu[wi][vx * 2 + 1];
                    s0v = fmaf(kw, u0.x, s0v); s1v = fmaf(kw, u0.y, s1v);
                    s2v = fmaf(kw, u0.z, s2v); s3v = fmaf(kw, u0.w, s3v);
                    s4v = fmaf(kw, u1.x, s4v); s5v = fmaf(kw, u1.y, s5v);
                    s6v = fmaf(kw, u1.z, s6v); s7v = fmaf(kw, u1.w, s7v);
                }
                uint4 out_s;
                __half2* hp = reinterpret_cast<__half2*>(&out_s);
                hp[0] = __floats2half2_rn(s0v, s1v);
                hp[1] = __floats2half2_rn(s2v, s3v);
                hp[2] = __floats2half2_rn(s4v, s5v);
                hp[3] = __floats2half2_rn(s6v, s7v);
                *reinterpret_cast<uint4*>(S_head + k_idx * D + v_col) = out_s;
            }
            __syncthreads();
        }
    }
}

__global__ void inc_pos_win_kernel(int32_t* __restrict__ pos_buf, int32_t* __restrict__ win_pos) {
    pos_buf[0] += 1;
    int w = win_pos[0] + 1;
    win_pos[0] = (w == GDN_WIN_W) ? 0 : w;
}


// Kernel-local PTX L2 cache eviction hints (Ada sm_89 / Ampere sm_80+; zero process-global state).
__device__ __forceinline__ uint4 ld_global_evict_last_u4(const void* p) {
    uint4 v;
    asm volatile(
        "{\n"
        "  .reg .b64 policy;\n"
        "  createpolicy.fractional.L2::evict_last.b64 policy, 1.0;\n"
        "  ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], policy;\n"
        "}\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p)
    );
    return v;
}

__device__ __forceinline__ void st_global_evict_last_u4(void* p, uint4 v) {
    asm volatile(
        "{\n"
        "  .reg .b64 policy;\n"
        "  createpolicy.fractional.L2::evict_last.b64 policy, 1.0;\n"
        "  st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, policy;\n"
        "}\n"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
    );
}

__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_mega(
    const __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    int64_t b, int c, int C, int row_stride
) {
    const int64_t bc = b * C + c;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(packed + b * row_stride + c);
    const uint4 st_u = ld_global_evict_last_u4(conv_state + bc * 4);
    bf16x8 st = *reinterpret_cast<const bf16x8*>(&st_u);
    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(conv_w + static_cast<int64_t>(c) * 4);
    st.v[0] = st.v[1]; st.v[1] = st.v[2]; st.v[2] = st.v[3]; st.v[3] = __low2bfloat16(x2);
    st.v[4] = st.v[5]; st.v[5] = st.v[6]; st.v[6] = st.v[7]; st.v[7] = __high2bfloat16(x2);
    st_global_evict_last_u4(conv_state + bc * 4, *reinterpret_cast<const uint4*>(&st));
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(st.v);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wt.v);
    const float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);
    const float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
    const float acc0 = fmaf(s23.y, w23.y, fmaf(s23.x, w23.x, fmaf(s01.y, w01.y, s01.x * w01.x)));
    const float2 s45 = __bfloat1622float2(sp[2]), s67 = __bfloat1622float2(sp[3]);
    const float2 w45 = __bfloat1622float2(wp[2]), w67 = __bfloat1622float2(wp[3]);
    const float acc1 = fmaf(s67.y, w67.y, fmaf(s67.x, w67.x, fmaf(s45.y, w45.y, s45.x * w45.x)));
    return __floats2bfloat162_rn(silu_f(acc0), silu_f(acc1));
}

// 3-Stage head-local mega-kernel for B <= 4 GDN decode (in-place FP16 state):
//   Conv1D + SiLU  ->  FP16 GDN Delta Update  ->  GatedRMSNorm + FWHT H_128 -> BF16 [B, 2048]
// Eliminates 36 kernel launches/step and q1_buf/gdn_o L2 round-trips with 0 B spills.
__global__ void gdn_mega_fp16_b1_kernel(
    const __nv_bfloat16* __restrict__ packed,     // [B, 8192]
    __nv_bfloat16* __restrict__ conv_state,       // [B, 6144, 4] bf16
    const __nv_bfloat16* __restrict__ conv_w,     // [6144, 4] bf16
    const __nv_bfloat16* __restrict__ ba_buf,     // [B, 32] bf16
    const float* __restrict__ A_log,              // [16] fp32
    const float* __restrict__ dt_bias,            // [16] fp32
    const float* __restrict__ norm_w,             // [128] fp32
    __half* __restrict__ state,                   // [B, 16, 128, 128] fp16 in-place
    __nv_bfloat16* __restrict__ out,              // [B, 2048] bf16 (H_128-rotated)
    int row_stride,
    int z_off,
    float eps
) {
    constexpr int H = 16, D = 128, C = 3 * H * D;
    constexpr int KY = 8, R = 16;
    constexpr float INV_SQRT_D = 0.08838834764831845f, L2_EPS = 1e-6f;

    const int64_t bh = blockIdx.x, b = bh >> 4;
    const int h = static_cast<int>(bh & 15);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int vx = tid & 15, ky = tid >> 4, v_col = vx * 8;

    __shared__ __nv_bfloat16 s_q_bf[D], s_k_bf[D], s_v_bf[D];
    __shared__ float s_q[D], s_k[D];
    __shared__ float s_q_ws[4], s_k_ws[4];
    __shared__ float s_decay, s_beta;
    __shared__ float s_red[KY][16][8];

    {
        const int c_off = (tid & 63) * 2;
        if (tid < 64) {
            *reinterpret_cast<__nv_bfloat162*>(s_q_bf + c_off) = conv1d_pair_bf16_mega(packed, conv_state, conv_w, b, h * D + c_off, C, row_stride);
            *reinterpret_cast<__nv_bfloat162*>(s_v_bf + c_off) = conv1d_pair_bf16_mega(packed, conv_state, conv_w, b, 2 * H * D + h * D + c_off, C, row_stride);
        } else {
            *reinterpret_cast<__nv_bfloat162*>(s_k_bf + c_off) = conv1d_pair_bf16_mega(packed, conv_state, conv_w, b, H * D + h * D + c_off, C, row_stride);
        }
    }
    if (tid == 0) {
        const float b_f = __bfloat162float(ba_buf[b * 32 + h]);
        const float a_f = __bfloat162float(ba_buf[b * 32 + 16 + h]);
        const float x_sp = a_f + dt_bias[h];
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        const float g = -expf(A_log[h]) * sp;
        s_decay = expf(g);
        s_beta = 1.0f / (1.0f + expf(-b_f));
    }
    __syncthreads();

    const float q_raw = __bfloat162float(s_q_bf[tid]);
    const float k_raw = __bfloat162float(s_k_bf[tid]);
    const float q_w = warp_sum(q_raw * q_raw);
    const float k_w = warp_sum(k_raw * k_raw);
    if (lane == 0) { s_q_ws[warp_id] = q_w; s_k_ws[warp_id] = k_w; }
    __syncthreads();

    const float q_inv = rsqrtf(s_q_ws[0] + s_q_ws[1] + s_q_ws[2] + s_q_ws[3] + L2_EPS) * INV_SQRT_D;
    const float k_inv = rsqrtf(s_k_ws[0] + s_k_ws[1] + s_k_ws[2] + s_k_ws[3] + L2_EPS);
    s_q[tid] = q_raw * q_inv;
    s_k[tid] = k_raw * k_inv;
    __syncthreads();

    const float decay = s_decay, beta = s_beta;
    __half* S_head = state + bh * (D * D);
    float rS[R][8];
    float kv_part[8] = {0.f};

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int k_idx = ky + r * KY;
        const uint4 sp = ld_global_evict_last_u4(S_head + k_idx * D + v_col);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sp.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sp.w));
        rS[r][0] = f0.x * decay; rS[r][1] = f0.y * decay;
        rS[r][2] = f1.x * decay; rS[r][3] = f1.y * decay;
        rS[r][4] = f2.x * decay; rS[r][5] = f2.y * decay;
        rS[r][6] = f3.x * decay; rS[r][7] = f3.y * decay;
        const float kk = s_k[k_idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) kv_part[j] = fmaf(rS[r][j], kk, kv_part[j]);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_red[ky][vx][j] = kv_part[j];
    __syncthreads();

    float kv_tot[8] = {0.f};
    #pragma unroll
    for (int r = 0; r < KY; ++r) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) kv_tot[j] += s_red[r][vx][j];
    }
    const bf16x8 vbf = *reinterpret_cast<const bf16x8*>(s_v_bf + v_col);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(vbf.v);
    const float2 v0 = __bfloat1622float2(v2[0]), v1 = __bfloat1622float2(v2[1]);
    const float2 v2f = __bfloat1622float2(v2[2]), v3 = __bfloat1622float2(v2[3]);
    const float delta[8] = {
        (v0.x - kv_tot[0]) * beta, (v0.y - kv_tot[1]) * beta,
        (v1.x - kv_tot[2]) * beta, (v1.y - kv_tot[3]) * beta,
        (v2f.x - kv_tot[4]) * beta, (v2f.y - kv_tot[5]) * beta,
        (v3.x - kv_tot[6]) * beta, (v3.y - kv_tot[7]) * beta,
    };

    float o_part[8] = {0.f};
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int k_idx = ky + r * KY;
        const float kk = s_k[k_idx], qq = s_q[k_idx];
        uint4 out_s;
        __half2* hp = reinterpret_cast<__half2*>(&out_s);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            rS[r][j] = fmaf(kk, delta[j], rS[r][j]);
            o_part[j] = fmaf(rS[r][j], qq, o_part[j]);
        }
        hp[0] = __floats2half2_rn(rS[r][0], rS[r][1]);
        hp[1] = __floats2half2_rn(rS[r][2], rS[r][3]);
        hp[2] = __floats2half2_rn(rS[r][4], rS[r][5]);
        hp[3] = __floats2half2_rn(rS[r][6], rS[r][7]);
        st_global_evict_last_u4(S_head + k_idx * D + v_col, out_s);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_red[ky][vx][j] = o_part[j];
    __syncthreads();

    if (warp_id == 0) {
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (ky == 0) {
            float o_tot[8] = {0.f};
            #pragma unroll
            for (int r = 0; r < KY; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) o_tot[j] += s_red[r][vx][j];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat162 ob = __floats2bfloat162_rn(o_tot[2*j], o_tot[2*j+1]);
                const float2 of = __bfloat1622float2(ob);
                vals[2*j] = of.x; vals[2*j+1] = of.y;
                ss = fmaf(of.x, of.x, ss); ss = fmaf(of.y, of.y, ss);
            }
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        if (ky == 0) {
            const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
            const bf16x8 zv = *reinterpret_cast<const bf16x8*>(packed + b * row_stride + z_off + h * D + v_col);
            const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(zv.v);
            const float4 w0 = *reinterpret_cast<const float4*>(norm_w + v_col);
            const float4 w1 = *reinterpret_cast<const float4*>(norm_w + v_col + 4);
            const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fz = __bfloat1622float2(zp[i]);
                vals[2*i] = vals[2*i] * inv_rms * wf[2*i] * silu_f(fz.x);
                vals[2*i+1] = vals[2*i+1] * inv_rms * wf[2*i+1] * silu_f(fz.y);
            }
        }
        fwht_128_halfwarp(vals);
        if (ky == 0) {
            bf16x8 yv;
            __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
            #pragma unroll
            for (int i = 0; i < 4; ++i) yp[i] = __floats2bfloat162_rn(vals[2*i], vals[2*i+1]);
            *reinterpret_cast<bf16x8*>(out + bh * D + v_col) = yv;
        }
    }
}

} // namespace

extern "C" int gdn_mega_fp16_b1_launch(
    const void* packed, void* conv_state, const void* conv_w,
    const void* ba_buf, const void* A_log, const void* dt_bias, const void* norm_w,
    void* state, void* out,
    int B, int row_stride, int z_off, float eps, void* stream
) {
    if (B <= 0) return 0;
    gdn_mega_fp16_b1_kernel<<<B * 16, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed),
        reinterpret_cast<__nv_bfloat16*>(conv_state),
        reinterpret_cast<const __nv_bfloat16*>(conv_w),
        reinterpret_cast<const __nv_bfloat16*>(ba_buf),
        reinterpret_cast<const float*>(A_log),
        reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const float*>(norm_w),
        reinterpret_cast<__half*>(state),
        reinterpret_cast<__nv_bfloat16*>(out),
        row_stride, z_off, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int gdn_mega_win32_b64_launch(
    const void* packed, void* conv_state, const void* conv_w,
    const void* ba_buf, const void* A_log, const void* dt_bias, const void* norm_w,
    const void* s0, void* win_k, void* win_u, void* win_g, const void* win_pos,
    void* out_q, void* out_sc,
    int B, int row_stride, int z_off, float eps, void* stream
) {
    if (B <= 0) return 0;
    gdn_mega_win32_b64_kernel<<<B * 16, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed),
        reinterpret_cast<__nv_bfloat16*>(conv_state),
        reinterpret_cast<const __nv_bfloat16*>(conv_w),
        reinterpret_cast<const __nv_bfloat16*>(ba_buf),
        reinterpret_cast<const float*>(A_log),
        reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const float*>(norm_w),
        reinterpret_cast<const __half*>(s0),
        reinterpret_cast<__half*>(win_k),
        reinterpret_cast<__half*>(win_u),
        reinterpret_cast<float*>(win_g),
        reinterpret_cast<const int32_t*>(win_pos),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc),
        row_stride, z_off, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int gdn_win32_flush_all18_launch(
    void* s0_all, const void* win_k_all, const void* win_u_all, const void* win_g_all,
    const void* win_pos, int B, int n_gdn, void* stream
) {
    if (B <= 0 || n_gdn <= 0) return 0;
    const int total_bh = B * 16 * n_gdn;
    // Cap grid at 256 CTAs so the 31/32 no-op steps exit in ~7 us instead of scheduling 73,728 empty CTAs!
    // Each CTA loads/decays win_k ONCE per (layer, b, h) head and reuses it across all 4 v_tiles.
    const int grid = (total_bh < 256) ? total_bh : 256;
    gdn_win32_flush_all18_kernel<<<static_cast<unsigned int>(grid), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__half*>(s0_all),
        reinterpret_cast<const __half*>(win_k_all),
        reinterpret_cast<const __half*>(win_u_all),
        reinterpret_cast<const float*>(win_g_all),
        reinterpret_cast<const int32_t*>(win_pos),
        total_bh
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inc_pos_win_launch(void* pos_buf, void* win_pos, void* stream) {
    inc_pos_win_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<int32_t*>(pos_buf),
        reinterpret_cast<int32_t*>(win_pos)
    );
    return static_cast<int>(cudaGetLastError());
}
