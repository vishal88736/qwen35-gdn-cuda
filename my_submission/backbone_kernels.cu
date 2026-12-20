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
    float eps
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

    bf16x8 yv;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yp[i] = __floats2bfloat162_rn(
            xf[2 * i] * inv_rms * wf[2 * i],
            xf[2 * i + 1] * inv_rms * wf[2 * i + 1]
        );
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
    float eps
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

    bf16x8 yv;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yp[i] = __floats2bfloat162_rn(
            xf[2 * i] * inv_rms * wf[2 * i],
            xf[2 * i + 1] * inv_rms * wf[2 * i + 1]
        );
    }
    *reinterpret_cast<bf16x8*>(norm_out + off) = yv;
}

// ============================================================================
// 4. swiglu_packed: gu [N, 7168] bf16 -> out [N, 3584] bf16
//    gate = gu[:, :3584], up = gu[:, 3584:]. Exact 448 bf16x8 vectors/row.
// ============================================================================
__global__ void swiglu_packed_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out
) {
    const int64_t row = blockIdx.x;
    const int vec = blockIdx.y * blockDim.x + threadIdx.x; // 0..447
    const int col = vec * 8;

    const int64_t g_off = row * 7168 + col;
    const bf16x8 gv = *reinterpret_cast<const bf16x8*>(gu + g_off);
    const bf16x8 uv = *reinterpret_cast<const bf16x8*>(gu + g_off + 3584);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv.v);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(uv.v);

    bf16x8 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg = __bfloat1622float2(gp[i]);
        float2 fu = __bfloat1622float2(up[i]);
        op[i] = __floats2bfloat162_rn(silu_f(fg.x) * fu.x, silu_f(fg.y) * fu.y);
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

__global__ void gdn_decode_strided_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [B, 6144] contiguous
    const __nv_bfloat16* __restrict__ packed,  // [B, 8224]
    const float* __restrict__ A_log,           // [16]
    const float* __restrict__ dt_bias,         // [16]
    float* __restrict__ state,                 // [B, 16, 128, 128] in-place
    __nv_bfloat16* __restrict__ out,           // [B, 16, 128]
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
        const float a_f = __bfloat162float(packed[b * row_stride + a_off + h]);
        const float b_f = __bfloat162float(packed[b * row_stride + b_off + h]);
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

    float* S_head = state + bh * (D * D);
    float4 rS[8];
    float4 kv_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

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

    kv_part = add4(kv_part, shfl_xor4(kv_part, 16));
    kv_part = add4(kv_part, shfl_xor4(kv_part, 8));
    if (lane < 8) {
        s_red[warp_id][vx] = kv_part;
    }
    __syncthreads();

    float4 kv_tot = add4(
        add4(s_red[0][vx], s_red[1][vx]),
        add4(s_red[2][vx], s_red[3][vx])
    );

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

        *reinterpret_cast<float4*>(S_head + k_idx * D + v_col) = s;

        o_part.x = fmaf(s.x, qq, o_part.x);
        o_part.y = fmaf(s.y, qq, o_part.y);
        o_part.z = fmaf(s.z, qq, o_part.z);
        o_part.w = fmaf(s.w, qq, o_part.w);
    }

    o_part = add4(o_part, shfl_xor4(o_part, 16));
    o_part = add4(o_part, shfl_xor4(o_part, 8));
    __syncthreads();
    if (lane < 8) {
        s_red[warp_id][vx] = o_part;
    }
    __syncthreads();

    if (tid < 8) {
        const float4 o_tot = add4(
            add4(s_red[0][tid], s_red[1][tid]),
            add4(s_red[2][tid], s_red[3][tid])
        );
        uint2 o_packed;
        const __nv_bfloat162 o01 = __floats2bfloat162_rn(o_tot.x, o_tot.y);
        const __nv_bfloat162 o23 = __floats2bfloat162_rn(o_tot.z, o_tot.w);
        o_packed.x = *reinterpret_cast<const unsigned int*>(&o01);
        o_packed.y = *reinterpret_cast<const unsigned int*>(&o23);
        *reinterpret_cast<uint2*>(out + bh * D + v_tile * 32 + tid * 4) = o_packed;
    }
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

__global__ void attn_prep_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [B, T, 5120]
    const float* __restrict__ q_norm_p1,       // [256]
    const float* __restrict__ k_norm_p1,       // [256]
    const __nv_bfloat16* __restrict__ cos_tab, // [max_len, 64]
    const __nv_bfloat16* __restrict__ sin_tab, // [max_len, 64]
    __nv_bfloat16* __restrict__ q_out,         // [B, 8, T, 256]
    __nv_bfloat16* __restrict__ cache_k,       // [B, 2, max_len, 256]
    __nv_bfloat16* __restrict__ cache_v,       // [B, 2, max_len, 256]
    int T,
    int max_len,
    float eps
) {
    const int t = blockIdx.x;
    const int b = blockIdx.y;
    const int z = blockIdx.z; // 0..7: Q, 8..9: K, 10..11: V
    const int lane = threadIdx.x; // 32 threads = 1 warp

    const __nv_bfloat16* row = qkv + ((int64_t)b * T + t) * 5120;
    const __nv_bfloat16* cos_row = cos_tab + (int64_t)t * 64;
    const __nv_bfloat16* sin_row = sin_tab + (int64_t)t * 64;

    if (z < 8) {
        const bf16x8 out = qknorm_rope_warp_256(row + z * 512, q_norm_p1, cos_row, sin_row, eps, lane);
        *reinterpret_cast<bf16x8*>(q_out + (((int64_t)b * 8 + z) * T + t) * 256 + lane * 8) = out;
    } else if (z < 10) {
        const int kh = z - 8;
        const bf16x8 out = qknorm_rope_warp_256(row + 4096 + kh * 256, k_norm_p1, cos_row, sin_row, eps, lane);
        *reinterpret_cast<bf16x8*>(cache_k + (((int64_t)b * 2 + kh) * max_len + t) * 256 + lane * 8) = out;
    } else {
        const int kh = z - 10;
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + 4608 + kh * 256 + lane * 8);
        *reinterpret_cast<bf16x8*>(cache_v + (((int64_t)b * 2 + kh) * max_len + t) * 256 + lane * 8) = v;
    }
}

__global__ void attn_gate_epilogue_kernel(
    const __nv_bfloat16* __restrict__ sdpa_out, // [B, 8, T, 256]
    const __nv_bfloat16* __restrict__ qkv,      // [B, T, 5120]
    __nv_bfloat16* __restrict__ out,            // [B, T, 2048]
    int T,
    int64_t total_ht
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ht = (int64_t)blockIdx.x * 4 + warp_id; // 4 warps/block
    if (ht >= total_ht) return;

    const int h = static_cast<int>(ht & 7);
    const int64_t bt = ht >> 3;
    const int64_t b = bt / T;
    const int64_t t = bt - b * T;
    const int col = lane * 8;

    const bf16x8 ov = *reinterpret_cast<const bf16x8*>(sdpa_out + ((b * 8 + h) * T + t) * 256 + col);
    const bf16x8 gv = *reinterpret_cast<const bf16x8*>(qkv + bt * 5120 + h * 512 + 256 + col);
    const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(ov.v);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv.v);

    bf16x8 res;
    __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(res.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fo = __bfloat1622float2(op[i]);
        float2 fg = __bfloat1622float2(gp[i]);
        rp[i] = __floats2bfloat162_rn(fo.x * sigmoid_f(fg.x), fo.y * sigmoid_f(fg.y));
    }
    *reinterpret_cast<bf16x8*>(out + bt * 2048 + h * 256 + col) = res;
}

__global__ void attn_prep_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [B, 5120]
    const float* __restrict__ q_norm_p1,       // [256]
    const float* __restrict__ k_norm_p1,       // [256]
    const __nv_bfloat16* __restrict__ cos_tab, // [max_len, 64]
    const __nv_bfloat16* __restrict__ sin_tab, // [max_len, 64]
    const int32_t* __restrict__ pos_buf,       // [1] GPU scalar
    __nv_bfloat16* __restrict__ q_out,         // [B, 8, 256]
    __nv_bfloat16* __restrict__ cache_k,       // [B, 2, max_len, 256]
    __nv_bfloat16* __restrict__ cache_v,       // [B, 2, max_len, 256]
    int max_len,
    float eps
) {
    const int b = blockIdx.x;
    const int z = blockIdx.y; // 0..7: Q, 8..9: K, 10..11: V
    const int lane = threadIdx.x; // 32 threads = 1 warp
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
        *reinterpret_cast<bf16x8*>(cache_k + (((int64_t)b * 2 + kh) * max_len + pos) * 256 + lane * 8) = out;
    } else {
        const int kh = z - 10;
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + 4608 + kh * 256 + lane * 8);
        *reinterpret_cast<bf16x8*>(cache_v + (((int64_t)b * 2 + kh) * max_len + pos) * 256 + lane * 8) = v;
    }
}

// ============================================================================
// 7. Split-KV FlashDecoding with 4:1 GQA Packing + Fused Sigmoid Gate
//    Stage 1: Grid (B, 2, num_splits), Block 128 (4 warps = 4 Q heads sharing 1 KV head)
//    Stage 2: Grid (B, 8), Block 32 (merges splits + reads gate from qkv + writes [B, 2048])
// ============================================================================
__global__ void attn_decode_splitkv_stage1_kernel(
    const __nv_bfloat16* __restrict__ q_in,       // [B, 8, 256]
    const __nv_bfloat16* __restrict__ cache_k,    // [B, 2, max_len, 256]
    const __nv_bfloat16* __restrict__ cache_v,    // [B, 2, max_len, 256]
    const int32_t* __restrict__ pos_buf,          // [1] GPU scalar
    float* __restrict__ partial_o,                // [B, 8, num_splits, 256]
    float* __restrict__ partial_lse,              // [B, 8, num_splits]
    int max_len,
    int num_splits
) {
    constexpr float SCALE_LOG2E = 0.0625f * 1.4426950408889634f; // 256^-0.5 * log2(e)
    const int b = blockIdx.x;
    const int kh = blockIdx.y;      // 0..1
    const int sp = blockIdx.z;      // 0..num_splits-1
    const int q_local = threadIdx.x >> 5; // 0..3 (4 Q heads share kh)
    const int lane = threadIdx.x & 31;    // 0..31 (8 dims per lane)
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

    // Load Q vector scaled by (1/sqrt(256)) * log2(e) for single-instruction exp2f.
    const bf16x8 qv = *reinterpret_cast<const bf16x8*>(q_in + ((int64_t)b * 8 + qh) * 256 + col);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(qv.v);
    float qf[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qp[i]);
        qf[2 * i]     = f.x * SCALE_LOG2E;
        qf[2 * i + 1] = f.y * SCALE_LOG2E;
    }

    const __nv_bfloat16* k_base = cache_k + ((int64_t)b * 2 + kh) * max_len * 256 + col;
    const __nv_bfloat16* v_base = cache_v + ((int64_t)b * 2 + kh) * max_len * 256 + col;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY;
    float l = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        const bf16x8 kv = *reinterpret_cast<const bf16x8*>(k_base + (int64_t)t * 256);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(kv.v);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fk = __bfloat1622float2(kp[i]);
            dot = fmaf(qf[2 * i], fk.x, dot);
            dot = fmaf(qf[2 * i + 1], fk.y, dot);
        }
        const float score = warp_sum(dot); // base-2 log scale

        const float m_new = fmaxf(m, score);
        const float alpha = (t == t_start) ? 0.0f : exp2f(m - m_new);
        const float p = exp2f(score - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;

        const bf16x8 vv = *reinterpret_cast<const bf16x8*>(v_base + (int64_t)t * 256);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(vv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fv = __bfloat1622float2(vp[i]);
            acc[2 * i]     = fmaf(p, fv.x, acc[2 * i] * alpha);
            acc[2 * i + 1] = fmaf(p, fv.y, acc[2 * i + 1] * alpha);
        }
    }

    const float inv_l = 1.0f / l;
    *reinterpret_cast<float4*>(po) = make_float4(
        acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l
    );
    *reinterpret_cast<float4*>(po + 4) = make_float4(
        acc[4] * inv_l, acc[5] * inv_l, acc[6] * inv_l, acc[7] * inv_l
    );
    if (lane == 0) {
        partial_lse[out_lse_idx] = m + log2f(l); // base-2 log-sum-exp
    }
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

    bf16x8 res;
    __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(res.v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg = __bfloat1622float2(gp[i]);
        rp[i] = __floats2bfloat162_rn(
            acc[2 * i] * inv_d * sigmoid_f(fg.x),
            acc[2 * i + 1] * inv_d * sigmoid_f(fg.y)
        );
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
    const void* x, const void* w_p1, void* out, int64_t N, float eps, void* stream
) {
    if (N <= 0) return 0;
    rmsnorm_1024_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<__nv_bfloat16*>(out),
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int add_rmsnorm_1024_launch(
    void* h, const void* res, const void* w_p1, void* norm_out, int64_t N, float eps, void* stream
) {
    if (N <= 0) return 0;
    add_rmsnorm_1024_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(h),
        reinterpret_cast<const __nv_bfloat16*>(res),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<__nv_bfloat16*>(norm_out),
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int swiglu_packed_launch(
    const void* gu, void* out, int64_t N, void* stream
) {
    if (N <= 0) return 0;
    if (N <= 16) {
        dim3 grid(static_cast<unsigned int>(N), 7);
        swiglu_packed_kernel<<<grid, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu),
            reinterpret_cast<__nv_bfloat16*>(out)
        );
    } else {
        dim3 grid(static_cast<unsigned int>(N), 2);
        swiglu_packed_kernel<<<grid, 224, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu),
            reinterpret_cast<__nv_bfloat16*>(out)
        );
    }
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

extern "C" int gdn_decode_strided_launch(
    const void* qkv, const void* packed, const void* A_log, const void* dt_bias,
    void* state, void* out, int B, int row_stride, int b_off, int a_off, void* stream
) {
    if (B <= 0) return 0;
    gdn_decode_strided_kernel<<<B * 16 * 4, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const __nv_bfloat16*>(packed),
        reinterpret_cast<const float*>(A_log),
        reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<float*>(state),
        reinterpret_cast<__nv_bfloat16*>(out),
        row_stride, b_off, a_off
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

extern "C" int attn_prep_prefill_launch(
    const void* qkv, const void* q_norm_p1, const void* k_norm_p1,
    const void* cos_tab, const void* sin_tab,
    void* q_out, void* cache_k, void* cache_v,
    int B, int T, int max_len, float eps, void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    dim3 grid(T, B, 12);
    attn_prep_prefill_kernel<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const float*>(q_norm_p1),
        reinterpret_cast<const float*>(k_norm_p1),
        reinterpret_cast<const __nv_bfloat16*>(cos_tab),
        reinterpret_cast<const __nv_bfloat16*>(sin_tab),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(cache_k),
        reinterpret_cast<__nv_bfloat16*>(cache_v),
        T, max_len, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int attn_gate_epilogue_launch(
    const void* sdpa_out, const void* qkv, void* out, int B, int T, void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    const int64_t total_ht = (int64_t)B * T * 8;
    dim3 grid(static_cast<unsigned int>((total_ht + 3) / 4));
    attn_gate_epilogue_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(sdpa_out),
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<__nv_bfloat16*>(out),
        T, total_ht
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int attn_prep_decode_launch(
    const void* qkv, const void* q_norm_p1, const void* k_norm_p1,
    const void* cos_tab, const void* sin_tab, const void* pos_buf,
    void* q_out, void* cache_k, void* cache_v,
    int B, int max_len, float eps, void* stream
) {
    if (B <= 0) return 0;
    dim3 grid(B, 12);
    attn_prep_decode_kernel<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const float*>(q_norm_p1),
        reinterpret_cast<const float*>(k_norm_p1),
        reinterpret_cast<const __nv_bfloat16*>(cos_tab),
        reinterpret_cast<const __nv_bfloat16*>(sin_tab),
        reinterpret_cast<const int32_t*>(pos_buf),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(cache_k),
        reinterpret_cast<__nv_bfloat16*>(cache_v),
        max_len, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int attn_decode_gqa_gated_launch(
    const void* q_in, const void* cache_k, const void* cache_v,
    const void* qkv, const void* pos_buf,
    void* partial_o, void* partial_lse, void* out,
    int B, int max_len, int num_splits, void* stream
) {
    if (B <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid1(B, 2, num_splits);
    attn_decode_splitkv_stage1_kernel<<<grid1, 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_in),
        reinterpret_cast<const __nv_bfloat16*>(cache_k),
        reinterpret_cast<const __nv_bfloat16*>(cache_v),
        reinterpret_cast<const int32_t*>(pos_buf),
        reinterpret_cast<float*>(partial_o),
        reinterpret_cast<float*>(partial_lse),
        max_len, num_splits
    );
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
    float eps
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
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        __nv_bfloat162 nb = __floats2bfloat162_rn(xf[i] * inv_rms * wf[i], xf[i + 1] * inv_rms * wf[i + 1]);
        float2 f2 = __bfloat1622float2(nb);
        nf[i] = f2.x;
        nf[i + 1] = f2.y;
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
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
    float eps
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
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        __nv_bfloat162 nb = __floats2bfloat162_rn(xf[i] * inv_rms * wf[i], xf[i + 1] * inv_rms * wf[i + 1]);
        float2 f2 = __bfloat1622float2(nb);
        nf[i] = f2.x;
        nf[i + 1] = f2.y;
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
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

// 3584 = 28 groups of 128; grid(N, 4), block(128) = 8 groups/block (32 >= 28).
__global__ void swiglu_packed_q8_g128_kernel(
    const __nv_bfloat16* __restrict__ gu,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_sc
) {
    const int64_t row = blockIdx.x;
    const int grp_local = threadIdx.x >> 4; // 0..7
    const int glane = threadIdx.x & 15;     // 0..15
    const int grp = blockIdx.y * 8 + grp_local;
    const bool valid = (grp < 28);

    float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float amax = 0.0f;
    const int col = grp * 128 + glane * 8;
    if (valid) {
        const int64_t g_off = row * 7168 + col;
        const bf16x8 gv = *reinterpret_cast<const bf16x8*>(gu + g_off);
        const bf16x8 uv = *reinterpret_cast<const bf16x8*>(gu + g_off + 3584);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(gv.v);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(uv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg = __bfloat1622float2(gp[i]);
            float2 fu = __bfloat1622float2(up[i]);
            __nv_bfloat162 ob = __floats2bfloat162_rn(silu_f(fg.x) * fu.x, silu_f(fg.y) * fu.y);
            float2 fo = __bfloat1622float2(ob);
            vals[2 * i] = fo.x;
            vals[2 * i + 1] = fo.y;
            amax = fmaxf(amax, fmaxf(fabsf(fo.x), fabsf(fo.y)));
        }
    }
    amax = halfwarp_max(amax);
    if (!valid) return;
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
    const float inv_sc = 127.0f / fmaxf(amax, 1e-12f);
    store_i8x8(out_q + row * 3584 + col, vals, inv_sc);
    if (glane == 0) out_sc[row * 28 + grp] = sc;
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
    float amax = 0.0f;
    if (valid) {
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float4 w0 = *reinterpret_cast<const float4*>(w + col);
        const float4 w1 = *reinterpret_cast<const float4*>(w + col + 4);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 ob = __floats2bfloat162_rn(
                xf[2 * i]     * inv_rms * wf[2 * i]     * silu_f(zf[2 * i]),
                xf[2 * i + 1] * inv_rms * wf[2 * i + 1] * silu_f(zf[2 * i + 1])
            );
            float2 fo = __bfloat1622float2(ob);
            vals[2 * i] = fo.x;
            vals[2 * i + 1] = fo.y;
            amax = fmaxf(amax, fmaxf(fabsf(fo.x), fabsf(fo.y)));
        }
    }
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
    float amax = 0.0f;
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
            __nv_bfloat162 rb = __floats2bfloat162_rn(fo.x * sigmoid_f(fg.x), fo.y * sigmoid_f(fg.y));
            float2 fr = __bfloat1622float2(rb);
            vals[2 * i] = fr.x;
            vals[2 * i + 1] = fr.y;
            amax = fmaxf(amax, fmaxf(fabsf(fr.x), fabsf(fr.y)));
        }
    }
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
// Every 8 lanes share 1 group-128 fp32 scale.
template <int BM>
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
    const int n = blockIdx.x * 4 + warp_id; // 4 warps/block -> 4 output rows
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
        const float sc = sc_row[g];
        const int4 wv = *reinterpret_cast<const int4*>(w_row + k);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) wf[i] = static_cast<float>(wb[i]) * sc;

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
                    dot = fmaf(wf[2 * i], f0.x, dot);
                    dot = fmaf(wf[2 * i + 1], f0.y, dot);
                    dot = fmaf(wf[8 + 2 * i], f1.x, dot);
                    dot = fmaf(wf[8 + 2 * i + 1], f1.y, dot);
                }
                acc[m] += dot;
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
                    dot = fmaf(wf[2 * i], f0.x, dot);
                    dot = fmaf(wf[2 * i + 1], f0.y, dot);
                    dot = fmaf(wf[8 + 2 * i], f1.x, dot);
                    dot = fmaf(wf[8 + 2 * i + 1], f1.y, dot);
                }
                acc[m] += dot;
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

} // namespace

extern "C" int rmsnorm_1024_q8_g128_launch(
    const void* x, const void* w_p1, void* out_q, void* out_sc, void* out_bf,
    int64_t N, float eps, void* stream
) {
    if (N <= 0) return 0;
    rmsnorm_1024_q8_g128_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc),
        reinterpret_cast<__nv_bfloat16*>(out_bf),
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int add_rmsnorm_1024_q8_g128_launch(
    void* h, const void* res, const void* w_p1, void* out_q, void* out_sc, void* out_bf,
    int64_t N, float eps, void* stream
) {
    if (N <= 0) return 0;
    add_rmsnorm_1024_q8_g128_kernel<<<static_cast<unsigned int>(N), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(h),
        reinterpret_cast<const __nv_bfloat16*>(res),
        reinterpret_cast<const float*>(w_p1),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc),
        reinterpret_cast<__nv_bfloat16*>(out_bf),
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int swiglu_packed_q8_g128_launch(
    const void* gu, void* out_q, void* out_sc, int64_t N, void* stream
) {
    if (N <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(N), 4);
    swiglu_packed_q8_g128_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_sc)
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
        w8g128_gemm_a16_kernel<1><<<dim3(gn, 1), 128, 0, s>>>(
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
    __shared__ float s_red[4];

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

    // Cooperative coalesced 128-thread dot product for each candidate row.
    for (int ci = 0; ci < nc; ++ci) {
        const int col = s_cands[ci];
        if (tid < 128) {
            const bf16x8 wv = *reinterpret_cast<const bf16x8*>(embed + (int64_t)col * 1024 + tid * 8);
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
        if (tid == 0) {
            const float dot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            row[col] = __float2bfloat16_rn(dot);
        }
        __syncthreads();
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
    constexpr float SCALE_LOG2E = 0.0625f * 1.4426950408889634f;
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

    const bf16x8 qv = *reinterpret_cast<const bf16x8*>(q_in + ((int64_t)b * 8 + qh) * 256 + col);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(qv.v);
    float qf[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qp[i]);
        qf[2 * i]     = f.x * SCALE_LOG2E;
        qf[2 * i + 1] = f.y * SCALE_LOG2E;
    }

    const int64_t kv_base = ((int64_t)b * 2 + kh) * max_len;
    const int8_t* k_base = cache_k_q8 + kv_base * 256 + col;
    const __nv_bfloat16* ks_base = cache_k_sc + kv_base * 4 + grp;
    const int8_t* v_base = cache_v_q8 + kv_base * 256 + col;
    const __nv_bfloat16* vs_base = cache_v_sc + kv_base * 4 + grp;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY;
    float l = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        const uint2 k_pk = *reinterpret_cast<const uint2*>(k_base + (int64_t)t * 256);
        const uint2 v_pk = *reinterpret_cast<const uint2*>(v_base + (int64_t)t * 256);
        const float k_sc = __bfloat162float(ks_base[(int64_t)t * 4]);
        const float v_sc = __bfloat162float(vs_base[(int64_t)t * 4]);
        const int8_t* kb = reinterpret_cast<const int8_t*>(&k_pk);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qf[i], static_cast<float>(kb[i]), dot);
        }
        const float score = warp_sum(dot * k_sc);

        const float m_new = fmaxf(m, score);
        const float alpha = (t == t_start) ? 0.0f : exp2f(m - m_new);
        const float p = exp2f(score - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;

        const int8_t* vb = reinterpret_cast<const int8_t*>(&v_pk);
        const float pv = p * v_sc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(pv, static_cast<float>(vb[i]), acc[i] * alpha);
        }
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

} // namespace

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
    attn_decode_splitkv_stage1_q8_kernel<<<grid1, 128, 0, s>>>(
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
