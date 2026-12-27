#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <math.h>

namespace {

struct alignas(16) bf16x8 { __nv_bfloat16 v[8]; };

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float dot_1024_warp(
    const __nv_bfloat16* __restrict__ w_row,
    const __nv_bfloat16* __restrict__ sx,
    int lane
) {
    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int col = it * 256 + lane * 8;
        const bf16x8 w = *reinterpret_cast<const bf16x8*>(w_row + col);
        const bf16x8 x = *reinterpret_cast<const bf16x8*>(sx + col);
        const auto* wp = reinterpret_cast<const __nv_bfloat162*>(w.v);
        const auto* xp = reinterpret_cast<const __nv_bfloat162*>(x.v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(wp[j]);
            const float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    return warp_sum(acc);
}

// =============================================================================
// 1. Packed W5g64 (4+1 bit split, bias +15 -> [-15, +16], fp16 scale per 64)
//    lo4: [N, 512] uint8, hi1: [N, 128] uint8, sc: [N, 16] fp16. K = 1024.
// =============================================================================
template <int BM, int WARPS = 4>
__global__ void w5g64_k1024_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_rot,
    const uint8_t* __restrict__ w_lo4,
    const uint8_t* __restrict__ w_hi1,
    const __half* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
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

    const uint4 lo_v = __ldcs(reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16));
    const uint32_t hi_v = __ldcs(reinterpret_cast<const uint32_t*>(w_hi1 + (int64_t)n * 128 + lane * 4));
    const float sc = __half2float(__ldcs(w_sc + (int64_t)n * 16 + (lane >> 1)));
    const uint8_t* lo_b = reinterpret_cast<const uint8_t*>(&lo_v);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bi = c * 4 + i;
            const uint8_t bl = lo_b[bi];
            const int sh = bi * 2;
            const int u0 = int(bl & 0x0Fu) | (int((hi_v >> sh) & 1u) << 4);
            const int u1 = int(bl >> 4)    | (int((hi_v >> (sh + 1)) & 1u) << 4);
            wf[2 * i]     = float(u0 - 15);
            wf[2 * i + 1] = float(u1 - 15);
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

// =============================================================================
// 2. Histogram-capped exact BF16 reranker (guaranteed bounded <= max_k rows!)
//    Rescores every vocab row with logit >= max(gmax - margin, hist_cutoff(max_k)).
//    Pass 1a: chunk_max [B, 32] (plus zero hist[B, 256] and g_cnt[B])
//    Pass 1b: build 256-bin histogram of (gmax - logit) in [0, HIST_RANGE]
//    Pass 2:  prefix-sum hist -> exact cutoff giving ~<= max_k rows;
//             parallel bf16x8 scan + global atomic cap at max_k + 1-warp exact dot!
//    Note: Pass 1a & 1b are tiny (496 KB logits from L2 cache at B=1!).
// =============================================================================
constexpr int RH_CHUNKS = 32;
constexpr int RH_BINS = 256;
constexpr int RH_MAX_LOCAL = 512;

__global__ void rh_s1_max_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ chunk_max,
    int32_t* __restrict__ hist,
    int32_t* __restrict__ g_cnt,
    int V
) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (c == 0) {
        hist[b * RH_BINS + tid] = 0;
        if (tid == 0) g_cnt[b] = 0;
    }

    const int n_vec = V >> 3;
    const int v0 = (c * n_vec) / RH_CHUNKS;
    const int v1 = ((c + 1) * n_vec) / RH_CHUNKS;
    const __nv_bfloat16* row = logits + (int64_t)b * V;

    float mx = -INFINITY;
    for (int vi = v0 + tid; vi < v1; vi += 256) {
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + (vi << 3));
        const auto* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(vp[j]);
            mx = fmaxf(mx, fmaxf(f.x, f.y));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp_id] = mx;
    __syncthreads();
    if (warp_id == 0) {
        float wmx = (lane < 8) ? s_wmax[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, off));
        if (lane == 0) chunk_max[b * RH_CHUNKS + c] = wmx;
    }
}

__global__ void rh_s1b_hist_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ chunk_max,
    int32_t* __restrict__ hist,
    int V,
    float margin
) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ float s_gmax;
    __shared__ int s_skip;
    __shared__ int32_t s_hist[RH_BINS];

    if (tid < RH_CHUNKS) {
        float gm = chunk_max[b * RH_CHUNKS + tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, off));
        if (tid == 0) {
            s_gmax = gm;
            s_skip = (chunk_max[b * RH_CHUNKS + c] < gm - margin) ? 1 : 0;
        }
    }
    s_hist[tid] = 0;
    __syncthreads();
    if (s_skip) return;

    const float gmax = s_gmax;
    const float inv_bin = float(RH_BINS - 1) / fmaxf(margin, 1e-3f);
    const int n_vec = V >> 3;
    const int v0 = (c * n_vec) / RH_CHUNKS;
    const int v1 = ((c + 1) * n_vec) / RH_CHUNKS;
    const __nv_bfloat16* row = logits + (int64_t)b * V;

    for (int vi = v0 + tid; vi < v1; vi += 256) {
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + (vi << 3));
        const auto* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(vp[j]);
            const float d0 = gmax - f.x;
            const float d1 = gmax - f.y;
            if (d0 <= margin) {
                const int bi = min(RH_BINS - 1, max(0, int(d0 * inv_bin)));
                atomicAdd(&s_hist[bi], 1);
            }
            if (d1 <= margin) {
                const int bi = min(RH_BINS - 1, max(0, int(d1 * inv_bin)));
                atomicAdd(&s_hist[bi], 1);
            }
        }
    }
    __syncthreads();
    const int hv = s_hist[tid];
    if (hv > 0) atomicAdd(&hist[b * RH_BINS + tid], hv);
}

__global__ void rh_s2_rescore_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ embed,
    const float* __restrict__ chunk_max,
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ g_cnt,
    __nv_bfloat16* __restrict__ logits,
    int V,
    float margin,
    int max_k
) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_thr;
    __shared__ float s_straddle_hi;
    __shared__ int s_budget;
    __shared__ int s_skip;
    __shared__ alignas(16) __nv_bfloat16 sx[1024];
    __shared__ int s_cands[RH_MAX_LOCAL];
    __shared__ int s_cnt;

    if (tid == 0) s_cnt = 0;
    if (tid < RH_CHUNKS) {
        float gm = chunk_max[b * RH_CHUNKS + tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, off));
        if (tid == 0) s_thr = gm; // temp store gmax
    }
    __syncthreads();

    // All threads compute exact histogram prefix sum in warp 0 (256 bins = 8 iters of 32)
    if (warp_id == 0) {
        int running = 0;
        int cutoff_bin = RH_BINS - 1;
        bool found = false;
        #pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int hv = hist[b * RH_BINS + grp * 32 + lane];
            int ps = hv;
            int tmp;
            tmp = __shfl_up_sync(0xffffffffu, ps, 1);  if (lane >= 1)  ps += tmp;
            tmp = __shfl_up_sync(0xffffffffu, ps, 2);  if (lane >= 2)  ps += tmp;
            tmp = __shfl_up_sync(0xffffffffu, ps, 4);  if (lane >= 4)  ps += tmp;
            tmp = __shfl_up_sync(0xffffffffu, ps, 8);  if (lane >= 8)  ps += tmp;
            tmp = __shfl_up_sync(0xffffffffu, ps, 16); if (lane >= 16) ps += tmp;
            const int tot = running + ps;
            const unsigned over = __ballot_sync(0xffffffffu, tot > max_k);
            if (!found && over != 0u) {
                const int first_lane = __ffs(over) - 1;
                cutoff_bin = grp * 32 + first_lane;
                const int prev_tot = (first_lane > 0) ? __shfl_sync(0xffffffffu, tot, first_lane - 1) : running;
                s_budget = max(0, max_k - prev_tot);
                found = true;
            }
            running += __shfl_sync(0xffffffffu, ps, 31);
        }
        if (lane == 0) {
            const float gmax = s_thr;
            const float bin_w = fmaxf(margin, 1e-3f) / float(RH_BINS - 1);
            const float thr_full = found ? (gmax - float(cutoff_bin) * bin_w) : (gmax - margin);
            const float thr_incl = found ? (gmax - float(cutoff_bin + 1) * bin_w) : (gmax - margin);
            s_straddle_hi = thr_full;
            s_thr = thr_incl;
            if (!found) s_budget = max_k;
            s_skip = (chunk_max[b * RH_CHUNKS + c] < thr_incl) ? 1 : 0;
        }
    }
    __syncthreads();
    if (s_skip) return;

    if (tid < 128) {
        *reinterpret_cast<bf16x8*>(sx + tid * 8) =
            *reinterpret_cast<const bf16x8*>(x + (int64_t)b * 1024 + tid * 8);
    }
    __syncthreads();

    const float thr_full = s_straddle_hi;
    const float thr_incl = s_thr;
    const int budget = s_budget;
    __nv_bfloat16* row = logits + (int64_t)b * V;
    const int n_vec = V >> 3;
    const int v0 = (c * n_vec) / RH_CHUNKS;
    const int v1 = ((c + 1) * n_vec) / RH_CHUNKS;

    // Fast path: full-256 vectorized scan (single sync per chunk when <= RH_MAX_LOCAL hits!)
    for (int vi = v0 + tid; vi < v1; vi += 256) {
        const int base_col = vi << 3;
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + base_col);
        const auto* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(vp[j]);
            if (f.x >= thr_full) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < RH_MAX_LOCAL) s_cands[slot] = base_col + 2 * j;
            } else if (f.x >= thr_incl) {
                if (atomicAdd(&g_cnt[b], 1) < budget) {
                    const int slot = atomicAdd(&s_cnt, 1);
                    if (slot < RH_MAX_LOCAL) s_cands[slot] = base_col + 2 * j;
                }
            }
            if (f.y >= thr_full) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < RH_MAX_LOCAL) s_cands[slot] = base_col + 2 * j + 1;
            } else if (f.y >= thr_incl) {
                if (atomicAdd(&g_cnt[b], 1) < budget) {
                    const int slot = atomicAdd(&s_cnt, 1);
                    if (slot < RH_MAX_LOCAL) s_cands[slot] = base_col + 2 * j + 1;
                }
            }
        }
    }
    __syncthreads();
    const int bc = s_cnt;
    const int nb = min(bc, RH_MAX_LOCAL);
    for (int ci = warp_id; ci < nb; ci += 8) {
        const int col = s_cands[ci];
        const float dot = dot_1024_warp(embed + (int64_t)col * 1024, sx, lane);
        if (lane == 0) row[col] = __float2bfloat16_rn(dot);
    }
    if (bc > RH_MAX_LOCAL) {
        for (int vi_base = v0; vi_base < v1; vi_base += 64) {
            __syncthreads();
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            const int vi = vi_base + tid;
            if (tid < 64 && vi < v1) {
                const int base_col = vi << 3;
                const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + base_col);
                const auto* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(vp[j]);
                    if (f.x >= thr_full) {
                        const int slot = atomicAdd(&s_cnt, 1);
                        if (slot < RH_MAX_LOCAL) s_cands[slot] = base_col + 2 * j;
                    }
                    if (f.y >= thr_full) {
                        const int slot = atomicAdd(&s_cnt, 1);
                        if (slot < RH_MAX_LOCAL) s_cands[slot] = base_col + 2 * j + 1;
                    }
                }
            }
            __syncthreads();
            const int b2 = min(s_cnt, RH_MAX_LOCAL);
            for (int ci = warp_id; ci < b2; ci += 8) {
                const int col = s_cands[ci];
                const float dot = dot_1024_warp(embed + (int64_t)col * 1024, sx, lane);
                if (lane == 0) row[col] = __float2bfloat16_rn(dot);
            }
        }
    }
}

} // namespace

extern "C" int w5g64_lm_gemv_launch(
    const void* x_rot, const void* w_lo4, const void* w_hi1, const void* w_sc, void* out,
    int B, int N, void* stream
) {
    if (B <= 0 || N <= 0) return 0;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B == 1) {
        w5g64_k1024_gemv_kernel<1, 4><<<dim3((N + 3) / 4, 1), 128, 0, s>>>(
            (const __nv_bfloat16*)x_rot, (const uint8_t*)w_lo4, (const uint8_t*)w_hi1,
            (const __half*)w_sc, (__nv_bfloat16*)out, B, N);
    } else {
        w5g64_k1024_gemv_kernel<2, 4><<<dim3((N + 3) / 4, (B + 1) / 2), 128, 0, s>>>(
            (const __nv_bfloat16*)x_rot, (const uint8_t*)w_lo4, (const uint8_t*)w_hi1,
            (const __half*)w_sc, (__nv_bfloat16*)out, B, N);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int rerank_hist_cap_launch(
    const void* x, const void* embed, void* chunk_max, void* hist, void* g_cnt, void* logits,
    int B, int V, float margin, int max_k, void* stream
) {
    if (B <= 0 || V <= 0 || (V & 7) != 0) return 1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<unsigned int>(B), RH_CHUNKS);
    rh_s1_max_kernel<<<grid, 256, 0, s>>>(
        (const __nv_bfloat16*)logits, (float*)chunk_max, (int32_t*)hist, (int32_t*)g_cnt, V);
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;
    rh_s1b_hist_kernel<<<grid, 256, 0, s>>>(
        (const __nv_bfloat16*)logits, (const float*)chunk_max, (int32_t*)hist, V, margin);
    err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;
    rh_s2_rescore_kernel<<<grid, 256, 0, s>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)embed, (const float*)chunk_max,
        (const int32_t*)hist, (int32_t*)g_cnt, (__nv_bfloat16*)logits, V, margin, max_k);
    return static_cast<int>(cudaGetLastError());
}
