#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int GDN_WIN_W = 32;
struct alignas(16) bf16x8 { __nv_bfloat16 v[8]; };

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float hwarp16_sum(float v, unsigned int mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}
__device__ __forceinline__ float halfwarp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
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
__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_cs(
    const __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    int64_t b, int c, int C, int row_stride
) {
    const int64_t bc = b * C + c;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(packed + b * row_stride + c);
    const uint4 st_u = __ldcs(reinterpret_cast<const uint4*>(conv_state + bc * 4));
    bf16x8 st = *reinterpret_cast<const bf16x8*>(&st_u);
    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(conv_w + static_cast<int64_t>(c) * 4);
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

// =============================================================================
// FMT=10: FP10 (E4M5) with 1-byte per-head e_base in [1..15] (exp16 window [e_base .. e_base+15]).
//         hi: [bh, 128, 128] uint8 (top 8 bits = sign | exp4 | mant[4:2])
//         lo: [bh, 128, 32]  uint8 (bottom 2 mantissa bits x 4 elems/byte)
//         eb: [bh]           uint8 (e_base per head; 18 KB total!)
//         Zero scales, zero amax multiply, 3 integer ALU ops per elem!
// FMT=12: FP12 (E5M6) scale-free exact FP16 >> 4 (hi: 128x128 uint8, lo: 128x64 uint8).
// =============================================================================
template <int FMT>
__device__ __forceinline__ void load_fpn8(
    const uint8_t* __restrict__ hi_head,
    const uint8_t* __restrict__ lo_head,
    int e_base,
    int k_idx, int vx, int v_col,
    float out[8]
) {
    static_assert(FMT == 10 || FMT == 12, "FMT must be 10 or 12");
    const uint2 hv = __ldcs(reinterpret_cast<const uint2*>(hi_head + k_idx * 128 + v_col));
    const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
    if constexpr (FMT == 10) {
        const uint16_t lv = __ldcs(reinterpret_cast<const uint16_t*>(lo_head + k_idx * 32 + vx * 2));
        const unsigned e_off = static_cast<unsigned>(e_base) << 5;
        uint16_t h16[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned c = (unsigned(hb[j]) << 2) | ((unsigned(lv) >> (2 * j)) & 3u);
            const unsigned s = (c & 0x200u) << 6;
            const unsigned m = c & 0x1FFu;
            h16[j] = static_cast<uint16_t>(m ? (s | ((m + e_off) << 5)) : 0u);
        }
        const __half2* hp = reinterpret_cast<const __half2*>(h16);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __half22float2(hp[p]);
            out[2 * p] = f.x; out[2 * p + 1] = f.y;
        }
    } else {
        const uint32_t lv = __ldcs(reinterpret_cast<const uint32_t*>(lo_head + k_idx * 64 + vx * 4));
        uint16_t h16[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned c = (unsigned(hb[j]) << 4) | ((lv >> (4 * j)) & 0xFu);
            h16[j] = static_cast<uint16_t>(c << 4);
        }
        const __half2* hp = reinterpret_cast<const __half2*>(h16);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __half22float2(hp[p]);
            out[2 * p] = f.x; out[2 * p + 1] = f.y;
        }
    }
}

template <int FMT>
__device__ __forceinline__ void store_fpn8(
    uint8_t* __restrict__ hi_head,
    uint8_t* __restrict__ lo_head,
    int e_base,
    int k_idx, int vx, int v_col,
    const float vals[8]
) {
    uint8_t hb[8];
    unsigned lv = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __half h = __float2half_rn(vals[j]);
        const unsigned u = static_cast<unsigned>(__half_as_ushort(h));
        const unsigned s = (u >> 15) & 1u;
        if constexpr (FMT == 10) {
            const unsigned mag = u & 0x7FFFu;
            const unsigned ur = (mag + 16u) >> 5;   // exp16:mant5
            const int es = static_cast<int>(ur >> 5) - e_base;
            unsigned c = 0u;
            if (es >= 0) {
                const unsigned e_cl = (es > 15) ? 15u : static_cast<unsigned>(es);
                const unsigned m_cl = (es > 15) ? 31u : (ur & 31u);
                c = (s << 9) | (e_cl << 5) | m_cl;
            }
            hb[j] = static_cast<uint8_t>(c >> 2);
            lv |= (c & 3u) << (2 * j);
        } else {
            const unsigned mag = u & 0x7FFFu;
            unsigned rmag = (mag + 8u) >> 4;
            if (rmag > 0x7BFu) rmag = 0x7BFu;
            const unsigned c = (s << 11) | rmag;
            hb[j] = static_cast<uint8_t>(c >> 4);
            lv |= (c & 0xFu) << (4 * j);
        }
    }
    *reinterpret_cast<uint2*>(hi_head + k_idx * 128 + v_col) = *reinterpret_cast<const uint2*>(hb);
    if constexpr (FMT == 10) {
        *reinterpret_cast<uint16_t*>(lo_head + k_idx * 32 + vx * 2) = static_cast<uint16_t>(lv);
    } else {
        *reinterpret_cast<uint32_t*>(lo_head + k_idx * 64 + vx * 4) = lv;
    }
}

template <int FMT>
__device__ __forceinline__ void store_fpn8_cs(
    uint8_t* __restrict__ hi_head,
    uint8_t* __restrict__ lo_head,
    int e_base,
    int k_idx, int vx, int v_col,
    const float vals[8]
) {
    uint8_t hb[8];
    unsigned lv = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __half h = __float2half_rn(vals[j]);
        const unsigned u = static_cast<unsigned>(__half_as_ushort(h));
        const unsigned s = (u >> 15) & 1u;
        if constexpr (FMT == 10) {
            const unsigned mag = u & 0x7FFFu;
            const unsigned ur = (mag + 16u) >> 5;
            const int es = static_cast<int>(ur >> 5) - e_base;
            unsigned c = 0u;
            if (es >= 0) {
                const unsigned e_cl = (es > 15) ? 15u : static_cast<unsigned>(es);
                const unsigned m_cl = (es > 15) ? 31u : (ur & 31u);
                c = (s << 9) | (e_cl << 5) | m_cl;
            }
            hb[j] = static_cast<uint8_t>(c >> 2);
            lv |= (c & 3u) << (2 * j);
        } else {
            const unsigned mag = u & 0x7FFFu;
            unsigned rmag = (mag + 8u) >> 4;
            if (rmag > 0x7BFu) rmag = 0x7BFu;
            const unsigned c = (s << 11) | rmag;
            hb[j] = static_cast<uint8_t>(c >> 4);
            lv |= (c & 0xFu) << (4 * j);
        }
    }
    __stcs(reinterpret_cast<uint2*>(hi_head + k_idx * 128 + v_col), *reinterpret_cast<const uint2*>(hb));
    if constexpr (FMT == 10) {
        __stcs(reinterpret_cast<uint16_t*>(lo_head + k_idx * 32 + vx * 2), static_cast<uint16_t>(lv));
    } else {
        __stcs(reinterpret_cast<uint32_t*>(lo_head + k_idx * 64 + vx * 4), lv);
    }
}

template <int FMT>
__global__ void gdn_mega_win32_b64_fpn_kernel(
    const __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_buf,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    const uint8_t* __restrict__ s0_hi,
    const uint8_t* __restrict__ s0_lo,
    const uint8_t* __restrict__ s0_eb,
    __half* __restrict__ win_k,
    __half* __restrict__ win_u,
    float* __restrict__ win_g,
    const int32_t* __restrict__ win_pos,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_sc,
    int row_stride,
    int z_off,
    float eps
) {
    constexpr int H = 16, D = 128, C = 3 * H * D;
    constexpr int LO_STRIDE = (FMT == 10) ? 32 : 64;
    constexpr float INV_SQRT_D = 0.08838834764831845f, L2_EPS = 1e-6f;
    const int64_t bh = blockIdx.x, b = bh >> 4;
    const int h = static_cast<int>(bh & 15);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int vx = tid & 15, ky = tid >> 4, v_col = vx * 8;
    const int w = win_pos[0];
    const int e_base = (FMT == 10) ? static_cast<int>(s0_eb[bh]) : 0;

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

    const uint8_t* hi_head = s0_hi + bh * (D * D);
    const uint8_t* lo_head = s0_lo + bh * (D * LO_STRIDE);
    float yk[8] = {0.f}, yq[8] = {0.f};
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int k_idx = ky + r * 8;
        float sf[8];
        load_fpn8<FMT>(hi_head, lo_head, e_base, k_idx, vx, v_col, sf);
        const float kk = s_k[k_idx], qq = s_q[k_idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            yk[j] = fmaf(sf[j], kk, yk[j]);
            yq[j] = fmaf(sf[j], qq, yq[j]);
        }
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
        if (out_sc == nullptr) {
            if (ky == 0) {
                bf16x8 yv;
                auto* yp = reinterpret_cast<__nv_bfloat162*>(yv.v);
                #pragma unroll
                for (int i = 0; i < 4; ++i) yp[i] = __floats2bfloat162_rn(vals[2*i], vals[2*i+1]);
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

template <int FMT>
__global__ void gdn_win32_flush_all18_fpn_kernel(
    uint8_t* __restrict__ s0_hi,
    uint8_t* __restrict__ s0_lo,
    uint8_t* __restrict__ s0_eb,
    const __half* __restrict__ win_k_all,
    const __half* __restrict__ win_u_all,
    const float* __restrict__ win_g_all,
    const int32_t* __restrict__ win_pos,
    int total_bh
) {
    if (win_pos[0] != GDN_WIN_W - 1) return;
    constexpr int D = 128;
    constexpr int LO_STRIDE = (FMT == 10) ? 32 : 64;
    const int tid = threadIdx.x;
    // Fully coalesced row layout: 16 threads x 8 v-cols = FULL 128-col row!
    // Half-warp reads/writes exactly 128 B (1 cache line) of hi + 32 B (1 sector) of lo (FP10) / 64 B (FP12).
    const int vx = tid & 15;
    const int ky = tid >> 4;
    const int v_col = vx * 8;

    __shared__ float s_dec[GDN_WIN_W];
    __shared__ __half s_wk[GDN_WIN_W][D];
    __shared__ __half s_wu[GDN_WIN_W][D];

    for (int64_t bh = blockIdx.x; bh < total_bh; bh += gridDim.x) {
        const float g_last = win_g_all[bh * GDN_WIN_W + (GDN_WIN_W - 1)];
        const float decay = expf(g_last);
        if (tid < GDN_WIN_W) s_dec[tid] = expf(g_last - win_g_all[bh * GDN_WIN_W + tid]);
        __syncthreads();

        const __half* wk_head = win_k_all + bh * (GDN_WIN_W * D);
        const __half* wu_head = win_u_all + bh * (GDN_WIN_W * D);
        // Vectorized uint4 loads (8 halves = 16 B) across 32x128 = 512 uint4s (4 iters/thread).
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx8 = tid + it * 128;
            const int wi = idx8 >> 4;
            const int c8 = (idx8 & 15) * 8;
            const float dec = s_dec[wi];
            const uint4 wpk = __ldg(reinterpret_cast<const uint4*>(wk_head + wi * D + c8));
            const __half2* hp = reinterpret_cast<const __half2*>(&wpk);
            uint4 out_k;
            __half2* okp = reinterpret_cast<__half2*>(&out_k);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __half22float2(hp[p]);
                okp[p] = __floats2half2_rn(f.x * dec, f.y * dec);
            }
            *reinterpret_cast<uint4*>(&s_wk[wi][c8]) = out_k;
            *reinterpret_cast<uint4*>(&s_wu[wi][c8]) = __ldg(reinterpret_cast<const uint4*>(wu_head + wi * D + c8));
        }
        __syncthreads();

        uint8_t* hi_head = s0_hi + bh * (D * D);
        uint8_t* lo_head = s0_lo + bh * (D * LO_STRIDE);
        const int e_old = (FMT == 10) ? static_cast<int>(s0_eb[bh]) : 0;

        // Single pass over all 128 rows (16 iterations x 8 rows/iter), full-row coalesced!
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            const int k_idx = ky + r * 8;
            float sv[8];
            load_fpn8<FMT>(hi_head, lo_head, e_old, k_idx, vx, v_col, sv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sv[j] *= decay;
            #pragma unroll
            for (int wi = 0; wi < GDN_WIN_W; ++wi) {
                const float kw = __half2float(s_wk[wi][k_idx]);
                const uint4 upk = *reinterpret_cast<const uint4*>(&s_wu[wi][v_col]);
                const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&upk.x));
                const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&upk.y));
                const float2 u2 = __half22float2(*reinterpret_cast<const __half2*>(&upk.z));
                const float2 u3 = __half22float2(*reinterpret_cast<const __half2*>(&upk.w));
                sv[0] = fmaf(kw, u0.x, sv[0]); sv[1] = fmaf(kw, u0.y, sv[1]);
                sv[2] = fmaf(kw, u1.x, sv[2]); sv[3] = fmaf(kw, u1.y, sv[3]);
                sv[4] = fmaf(kw, u2.x, sv[4]); sv[5] = fmaf(kw, u2.y, sv[5]);
                sv[6] = fmaf(kw, u3.x, sv[6]); sv[7] = fmaf(kw, u3.y, sv[7]);
            }
            store_fpn8_cs<FMT>(hi_head, lo_head, e_old, k_idx, vx, v_col, sv);
        }
        __syncthreads();
    }
}

template <int FMT>
__global__ void pack_s0_fpn_from_fp16_kernel(
    const __half* __restrict__ s_fp16,
    uint8_t* __restrict__ s0_hi,
    uint8_t* __restrict__ s0_lo,
    uint8_t* __restrict__ s0_eb
) {
    // Grid: (total_bh,), Block: 128 threads. Computes per-head e_base = clamp(exp_max - 14, 1, 15) for FMT==10.
    constexpr int D = 128;
    constexpr int LO_STRIDE = (FMT == 10) ? 32 : 64;
    const int64_t bh = blockIdx.x;
    const int tid = threadIdx.x;
    const __half* S_head = s_fp16 + bh * (D * D);
    uint8_t* hi_head = s0_hi + bh * (D * D);
    uint8_t* lo_head = s0_lo + bh * (D * LO_STRIDE);

    int e_base = 0;
    if constexpr (FMT == 10) {
        int emax = 0;
        for (int idx = tid; idx < D * D; idx += 128) {
            const unsigned u = static_cast<unsigned>(__half_as_ushort(__ldg(S_head + idx))) & 0x7FFFu;
            const int e = static_cast<int>(u >> 10);
            if (e > emax) emax = e;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int o = __shfl_xor_sync(0xffffffffu, emax, off);
            if (o > emax) emax = o;
        }
        __shared__ int s_em[4];
        if ((tid & 31) == 0) s_em[tid >> 5] = emax;
        __syncthreads();
        int gmax = max(max(s_em[0], s_em[1]), max(s_em[2], s_em[3]));
        // Leave 1 octave headroom for flush growth (+1) so exp window [e_base..e_base+15] never clips!
        e_base = gmax - 14;
        if (e_base < 1) e_base = 1;
        if (e_base > 15) e_base = 15;
        if (tid == 0) s0_eb[bh] = static_cast<uint8_t>(e_base);
    }

    const int vx = tid & 15;
    const int ky = tid >> 4;
    const int v_col = vx * 8;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int k_idx = ky + r * 8;
        const uint4 sp = __ldg(reinterpret_cast<const uint4*>(S_head + k_idx * D + v_col));
        const __half2* hp = reinterpret_cast<const __half2*>(&sp);
        float sv[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __half22float2(hp[p]);
            sv[2 * p] = f.x; sv[2 * p + 1] = f.y;
        }
        store_fpn8<FMT>(hi_head, lo_head, e_base, k_idx, vx, v_col, sv);
    }
}

} // namespace

extern "C" int pack_s0_fp10_launch(const void* s_fp16, void* hi, void* lo, void* eb, int total_bh, void* stream) {
    if (total_bh <= 0) return 0;
    pack_s0_fpn_from_fp16_kernel<10><<<static_cast<unsigned int>(total_bh), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(s_fp16), reinterpret_cast<uint8_t*>(hi),
        reinterpret_cast<uint8_t*>(lo), reinterpret_cast<uint8_t*>(eb));
    return static_cast<int>(cudaGetLastError());
}
extern "C" int pack_s0_fp12_launch(const void* s_fp16, void* hi, void* lo, void* eb, int total_bh, void* stream) {
    if (total_bh <= 0) return 0;
    pack_s0_fpn_from_fp16_kernel<12><<<static_cast<unsigned int>(total_bh), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(s_fp16), reinterpret_cast<uint8_t*>(hi),
        reinterpret_cast<uint8_t*>(lo), reinterpret_cast<uint8_t*>(eb));
    return static_cast<int>(cudaGetLastError());
}
extern "C" int gdn_mega_win32_b64_fp10_launch(
    const void* packed, void* conv_state, const void* conv_w,
    const void* ba_buf, const void* A_log, const void* dt_bias, const void* norm_w,
    const void* s0_hi, const void* s0_lo, const void* s0_eb,
    void* win_k, void* win_u, void* win_g, const void* win_pos,
    void* out_q, void* out_sc, int B, int row_stride, int z_off, float eps, void* stream
) {
    if (B <= 0) return 0;
    gdn_mega_win32_b64_fpn_kernel<10><<<B * 16, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed), reinterpret_cast<__nv_bfloat16*>(conv_state),
        reinterpret_cast<const __nv_bfloat16*>(conv_w), reinterpret_cast<const __nv_bfloat16*>(ba_buf),
        reinterpret_cast<const float*>(A_log), reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const float*>(norm_w),
        reinterpret_cast<const uint8_t*>(s0_hi), reinterpret_cast<const uint8_t*>(s0_lo), reinterpret_cast<const uint8_t*>(s0_eb),
        reinterpret_cast<__half*>(win_k), reinterpret_cast<__half*>(win_u),
        reinterpret_cast<float*>(win_g), reinterpret_cast<const int32_t*>(win_pos),
        reinterpret_cast<int8_t*>(out_q), reinterpret_cast<float*>(out_sc), row_stride, z_off, eps);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int gdn_mega_win32_b64_fp12_launch(
    const void* packed, void* conv_state, const void* conv_w,
    const void* ba_buf, const void* A_log, const void* dt_bias, const void* norm_w,
    const void* s0_hi, const void* s0_lo, const void* s0_eb,
    void* win_k, void* win_u, void* win_g, const void* win_pos,
    void* out_q, void* out_sc, int B, int row_stride, int z_off, float eps, void* stream
) {
    if (B <= 0) return 0;
    gdn_mega_win32_b64_fpn_kernel<12><<<B * 16, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed), reinterpret_cast<__nv_bfloat16*>(conv_state),
        reinterpret_cast<const __nv_bfloat16*>(conv_w), reinterpret_cast<const __nv_bfloat16*>(ba_buf),
        reinterpret_cast<const float*>(A_log), reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const float*>(norm_w),
        reinterpret_cast<const uint8_t*>(s0_hi), reinterpret_cast<const uint8_t*>(s0_lo), reinterpret_cast<const uint8_t*>(s0_eb),
        reinterpret_cast<__half*>(win_k), reinterpret_cast<__half*>(win_u),
        reinterpret_cast<float*>(win_g), reinterpret_cast<const int32_t*>(win_pos),
        reinterpret_cast<int8_t*>(out_q), reinterpret_cast<float*>(out_sc), row_stride, z_off, eps);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int gdn_win32_flush_all18_fp10_launch(
    void* s0_hi, void* s0_lo, void* s0_eb,
    const void* win_k_all, const void* win_u_all, const void* win_g_all,
    const void* win_pos, int B, int n_gdn, void* stream
) {
    const int total_bh = n_gdn * B * 16;
    if (total_bh <= 0) return 0;
    const int grid = (total_bh < 256) ? total_bh : 256;
    gdn_win32_flush_all18_fpn_kernel<10><<<static_cast<unsigned int>(grid), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint8_t*>(s0_hi), reinterpret_cast<uint8_t*>(s0_lo), reinterpret_cast<uint8_t*>(s0_eb),
        reinterpret_cast<const __half*>(win_k_all), reinterpret_cast<const __half*>(win_u_all),
        reinterpret_cast<const float*>(win_g_all), reinterpret_cast<const int32_t*>(win_pos), total_bh);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int gdn_win32_flush_all18_fp12_launch(
    void* s0_hi, void* s0_lo, void* s0_eb,
    const void* win_k_all, const void* win_u_all, const void* win_g_all,
    const void* win_pos, int B, int n_gdn, void* stream
) {
    const int total_bh = n_gdn * B * 16;
    if (total_bh <= 0) return 0;
    const int grid = (total_bh < 256) ? total_bh : 256;
    gdn_win32_flush_all18_fpn_kernel<12><<<static_cast<unsigned int>(grid), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint8_t*>(s0_hi), reinterpret_cast<uint8_t*>(s0_lo), reinterpret_cast<uint8_t*>(s0_eb),
        reinterpret_cast<const __half*>(win_k_all), reinterpret_cast<const __half*>(win_u_all),
        reinterpret_cast<const float*>(win_g_all), reinterpret_cast<const int32_t*>(win_pos), total_bh);
    return static_cast<int>(cudaGetLastError());
}
