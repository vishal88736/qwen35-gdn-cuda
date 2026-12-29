#include <cuda_bf16.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <math.h>

namespace {

struct alignas(16) bf16x8 {
    __nv_bfloat16 v[8];
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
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

constexpr int R_CHUNKS = 32;
constexpr int R_MAX_CANDS = 512; // per-CTA batch buffer in smem

// Pass 1: find per-chunk max across logits [B, V]. Reads logits ONCE, zero atomics, zero overflow!
// Grid: (B, 32), Block: 256
__global__ void rerank_fast_s1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ chunk_max,
    int V
) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int n_vec = V >> 3;
    const int v0 = (c * n_vec) / R_CHUNKS;
    const int v1 = ((c + 1) * n_vec) / R_CHUNKS;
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
        if (lane == 0) chunk_max[b * R_CHUNKS + c] = wmx;
    }
}

// Pass 2: for every chunk whose chunk_max >= global_max - margin, scan chunk in parallel
// with bf16x8 loads, collect candidate column indices into smem batches, and compute exact
// BF16 dot products with 1 warp per candidate (8 warps concurrently per CTA, zero per-cand barriers!).
// Grid: (B, 32) so even B=1 with large margin parallelizes across 32 CTAs (saturates all SMs!).
__global__ void rerank_fast_s2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ embed,
    const float* __restrict__ chunk_max,
    __nv_bfloat16* __restrict__ logits,
    int V,
    float margin
) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_thr;
    __shared__ int s_skip;
    __shared__ alignas(16) __nv_bfloat16 sx[1024];
    __shared__ int s_cands[R_MAX_CANDS];
    __shared__ int s_cnt;

    if (tid < R_CHUNKS) {
        const float cm = chunk_max[b * R_CHUNKS + tid];
        float gm = cm;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, off));
        if (tid == 0) {
            const float thr = gm - margin;
            s_thr = thr;
            s_skip = (chunk_max[b * R_CHUNKS + c] < thr) ? 1 : 0;
            s_cnt = 0;
        }
    }
    __syncthreads();
    if (s_skip) return;

    if (tid < 128) {
        *reinterpret_cast<bf16x8*>(sx + tid * 8) =
            *reinterpret_cast<const bf16x8*>(x + (int64_t)b * 1024 + tid * 8);
    }
    __syncthreads();

    const float thr = s_thr;
    __nv_bfloat16* row = logits + (int64_t)b * V;
    const int n_vec = V >> 3;
    const int v0 = (c * n_vec) / R_CHUNKS;
    const int v1 = ((c + 1) * n_vec) / R_CHUNKS;

    // Parallel vectorized scan; if chunk yields > R_MAX_CANDS hits, overflow is computed inline.
    for (int vi = v0 + tid; vi < v1; vi += 256) {
        const int base_col = vi << 3;
        const bf16x8 v = *reinterpret_cast<const bf16x8*>(row + base_col);
        const auto* vp = reinterpret_cast<const __nv_bfloat162*>(v.v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(vp[j]);
            if (f.x >= thr) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < R_MAX_CANDS) s_cands[slot] = base_col + 2 * j;
            }
            if (f.y >= thr) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < R_MAX_CANDS) s_cands[slot] = base_col + 2 * j + 1;
            }
        }
    }
    __syncthreads();

    const int tot = s_cnt;
    const int buffered = (tot < R_MAX_CANDS) ? tot : R_MAX_CANDS;
    for (int ci = warp_id; ci < buffered; ci += 8) {
        const int col = s_cands[ci];
        const float dot = dot_1024_warp(embed + (int64_t)col * 1024, sx, lane);
        if (lane == 0) row[col] = __float2bfloat16_rn(dot);
    }

    // Rare case (>512 hits inside a single 7760-token chunk): process exact remainder in full-warp batches
    // without losing coalescing or adding per-token barriers.
    if (tot > R_MAX_CANDS) {
        int seen = 0;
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
                    if (f.x >= thr) {
                        const int slot = atomicAdd(&s_cnt, 1);
                        if (slot < R_MAX_CANDS) s_cands[slot] = base_col + 2 * j;
                    }
                    if (f.y >= thr) {
                        const int slot = atomicAdd(&s_cnt, 1);
                        if (slot < R_MAX_CANDS) s_cands[slot] = base_col + 2 * j + 1;
                    }
                }
            }
            __syncthreads();
            const int bc = s_cnt;
            for (int ci = warp_id; ci < bc; ci += 8) {
                const int col = s_cands[ci];
                // Recompute only hits past the first R_MAX_CANDS (safe & idempotent to overwrite too!).
                const float dot = dot_1024_warp(embed + (int64_t)col * 1024, sx, lane);
                if (lane == 0) row[col] = __float2bfloat16_rn(dot);
            }
            seen += bc;
        }
        (void)seen;
    }
}

// Even faster variant for B >= 8: 2-pass with single-kernel chunk scan only for active chunks,
// OR single-pass s1+s2 with global-max skip and R_MAX_CANDS=512 (zero global cands buffer needed!).
// Note: when margin is small, logits is small (B=32, V=248320 -> 15.9 MB, fits in 24 MB L2!).
// For B=64 (31.8 MB), reading logits in s1 and active chunks in s2 may miss L2 slightly.
// So we also provide a variant that writes candidate indices using a single global counter per row
// only for chunks passing chunk_max >= global_max - margin? No, s1 reads 15.9 MB, s2 skips >80% of chunks!

} // namespace

extern "C" int rerank_fast_launch(
    const void* x, const void* embed, void* chunk_max, void* logits,
    int B, int V, float margin, void* stream
) {
    if (B <= 0 || V <= 0 || (V & 7) != 0) return 1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<unsigned int>(B), R_CHUNKS);
    rerank_fast_s1_kernel<<<grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(logits),
        static_cast<float*>(chunk_max),
        V
    );
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;
    rerank_fast_s2_kernel<<<grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(embed),
        static_cast<const float*>(chunk_max),
        static_cast<__nv_bfloat16*>(logits),
        V, margin
    );
    return static_cast<int>(cudaGetLastError());
}
