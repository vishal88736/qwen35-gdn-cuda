#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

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

// ============================================================================
// 1. gated_rmsnorm: x, z [N, 128] bf16, w [128] fp32 -> y [N, 128] bf16
// ============================================================================
__global__ void gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int64_t N,
    float eps
) {
    const int lane_in_row = threadIdx.x & 15;   // 0..15 (half-warp per row)
    const int row_in_blk  = threadIdx.x >> 4;   // 0..7  (8 rows per block)
    const int64_t row = (int64_t)blockIdx.x * 8 + row_in_blk;
    const int col = lane_in_row * 8;
    const bool valid = (row < N);

    float xf[8], zf[8];
    float ss = 0.0f;

    if (valid) {
        const int64_t offset = row * 128 + col;
        bf16x8 xv = *reinterpret_cast<const bf16x8*>(x + offset);
        bf16x8 zv = *reinterpret_cast<const bf16x8*>(z + offset);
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

    // Half-warp reduction (bits 0..3 stay strictly inside each 16-lane half-warp)
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);

    if (!valid) return;

    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    const float4 w0 = *reinterpret_cast<const float4*>(w + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    bf16x8 yv;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float o0 = xf[2 * i]     * inv_rms * wf[2 * i]     * silu_f(zf[2 * i]);
        const float o1 = xf[2 * i + 1] * inv_rms * wf[2 * i + 1] * silu_f(zf[2 * i + 1]);
        yp[i] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<bf16x8*>(y + row * 128 + col) = yv;
}

// ============================================================================
// 2. conv1d_decode: x [B, C], state [B, C, 4] in-place, w [C, 4] -> y [B, C]
// ============================================================================
__global__ void conv1d_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int C
) {
    const int b = blockIdx.y;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (c >= C) return;

    const int64_t bc = (int64_t)b * C + c;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x + bc);
    bf16x8 st = *reinterpret_cast<const bf16x8*>(conv_state + bc * 4);
    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(weight + (int64_t)c * 4);

    // Exact bf16 shift-left + append for both channels (no float roundtrip)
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

// ============================================================================
// 3. conv1d_prefill: x [B, T, C], w [C, 4] -> y [B, T, C], conv_state [B, C, 4]
// ============================================================================
template <int BT>
__global__ void conv1d_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    __nv_bfloat16* __restrict__ conv_state,
    int T,
    int C
) {
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= C) return;
    const int t_start = blockIdx.y * BT;
    const int t_end = (t_start + BT < T) ? (t_start + BT) : T;
    const int b = blockIdx.z;

    // Load 4 channels x 4 taps of weight into registers, grouped by tap j = 0..3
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

    const __nv_bfloat16* x_b = x + (int64_t)b * T * C + c;
    __nv_bfloat16*       y_b = y + (int64_t)b * T * C + c;

    // Prime 3-step causal halo in registers
    float4 f0 = (t_start >= 3) ? bf16x4_to_float4(*reinterpret_cast<const bf16x4*>(x_b + (int64_t)(t_start - 3) * C)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 f1 = (t_start >= 2) ? bf16x4_to_float4(*reinterpret_cast<const bf16x4*>(x_b + (int64_t)(t_start - 2) * C)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 f2 = (t_start >= 1) ? bf16x4_to_float4(*reinterpret_cast<const bf16x4*>(x_b + (int64_t)(t_start - 1) * C)) : make_float4(0.f, 0.f, 0.f, 0.f);

    for (int t = t_start; t < t_end; ++t) {
        float4 f3 = bf16x4_to_float4(*reinterpret_cast<const bf16x4*>(x_b + (int64_t)t * C));
        float4 acc;
        acc.x = silu_f(fmaf(wt[3].x, f3.x, fmaf(wt[2].x, f2.x, fmaf(wt[1].x, f1.x, wt[0].x * f0.x))));
        acc.y = silu_f(fmaf(wt[3].y, f3.y, fmaf(wt[2].y, f2.y, fmaf(wt[1].y, f1.y, wt[0].y * f0.y))));
        acc.z = silu_f(fmaf(wt[3].z, f3.z, fmaf(wt[2].z, f2.z, fmaf(wt[1].z, f1.z, wt[0].z * f0.z))));
        acc.w = silu_f(fmaf(wt[3].w, f3.w, fmaf(wt[2].w, f2.w, fmaf(wt[1].w, f1.w, wt[0].w * f0.w))));
        *reinterpret_cast<bf16x4*>(y_b + (int64_t)t * C) = float4_to_bf16x4(acc);

        f0 = f1; f1 = f2; f2 = f3;
    }

    // Last time tile writes bit-exact conv_state [B, C, 4] from hot L1 lines
    if (t_end == T) {
        bf16x4 s0 = (T >= 4) ? *reinterpret_cast<const bf16x4*>(x_b + (int64_t)(T - 4) * C) : zero_bf16x4();
        bf16x4 s1 = (T >= 3) ? *reinterpret_cast<const bf16x4*>(x_b + (int64_t)(T - 3) * C) : zero_bf16x4();
        bf16x4 s2 = (T >= 2) ? *reinterpret_cast<const bf16x4*>(x_b + (int64_t)(T - 2) * C) : zero_bf16x4();
        bf16x4 s3 = (T >= 1) ? *reinterpret_cast<const bf16x4*>(x_b + (int64_t)(T - 1) * C) : zero_bf16x4();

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

} // namespace

extern "C" int gated_rmsnorm_launch(
    const void* x, const void* z, const void* w, void* y,
    int64_t N, float eps, void* stream
) {
    if (N <= 0) return 0;
    dim3 grid(static_cast<unsigned int>((N + 7) / 8));
    dim3 block(128);
    gated_rmsnorm_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(z),
        reinterpret_cast<const float*>(w),
        reinterpret_cast<__nv_bfloat16*>(y),
        N, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int conv1d_decode_launch(
    const void* x, void* conv_state, const void* weight, void* y,
    int B, int C, void* stream
) {
    if (B <= 0 || C <= 0) return 0;
    const int threads = (B <= 4) ? 64 : 128;
    const int pairs = C / 2;
    dim3 grid((pairs + threads - 1) / threads, B);
    dim3 block(threads);
    conv1d_decode_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<__nv_bfloat16*>(conv_state),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(y),
        C
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int conv1d_prefill_launch(
    const void* x, const void* weight, void* y, void* conv_state,
    int B, int T, int C, void* stream
) {
    if (B <= 0 || T <= 0 || C <= 0) return 0;
    constexpr int BT = 64;
    const int quads = C / 4;
    dim3 block(128);
    dim3 grid((quads + 127) / 128, (T + BT - 1) / BT, B);
    conv1d_prefill_kernel<BT><<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(y),
        reinterpret_cast<__nv_bfloat16*>(conv_state),
        T, C
    );
    return static_cast<int>(cudaGetLastError());
}
