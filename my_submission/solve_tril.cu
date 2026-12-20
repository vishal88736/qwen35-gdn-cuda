#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// In-place inversion of (I + tril(A, -1)) for batched 64x64 strictly-lower-triangular matrices.
// 1 block = 128 threads (4 warps) per 64x64 matrix.
// All math is exact FP32 in shared memory (~22 KB/block).
template <typename T>
__device__ __forceinline__ float load_elem(const T* p);

template <>
__device__ __forceinline__ float load_elem<float>(const float* p) {
    return *p;
}

template <>
__device__ __forceinline__ float load_elem<__nv_bfloat16>(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}

template <typename T>
__device__ __forceinline__ void store_elem(T* p, float v);

template <>
__device__ __forceinline__ void store_elem<float>(float* p, float v) {
    *p = v;
}

template <>
__device__ __forceinline__ void store_elem<__nv_bfloat16>(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16_rn(v);
}

template <typename T>
__global__ void solve_tril_64_kernel(T* __restrict__ A, int64_t n_chunks) {
    const int64_t cid = blockIdx.x;
    if (cid >= n_chunks) return;

    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31

    __shared__ float sL[64][65];
    __shared__ float sT[32][33];

    T* mat = A + cid * 4096;

    // 1. Load 64x64 strictly lower triangle, force unit diagonal and zero upper triangle
    #pragma unroll 4
    for (int idx = tid; idx < 4096; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        float val = 0.0f;
        if (r > c) {
            val = load_elem<T>(mat + idx);
        } else if (r == c) {
            val = 1.0f;
        }
        sL[r][c] = val;
    }
    __syncthreads();

    // 2. Invert the four 16x16 diagonal blocks in parallel (1 warp per block, lanes 0..15)
    if (lane < 16) {
        const int base = warp_id * 16;
        const int c = lane;
        float m[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            m[r] = (r == c) ? 1.0f : 0.0f;
        }
        for (int r = 1; r < 16; ++r) {
            if (c < r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) {
                    sum = fmaf(sL[base + r][base + k], m[k], sum);
                }
                m[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            sL[base + r][base + c] = m[r];
        }
    }
    __syncthreads();

    // 3. Merge pairs of 16x16 -> 32x32 blocks in parallel (2 warps per pair)
    // pair 0 updates sL[16..31][0..15] using sT[0..15][0..15]
    // pair 1 updates sL[48..63][32..47] using sT[16..31][0..15]
    {
        const int pair = tid >> 6;          // 0 or 1
        const int ltid = tid & 63;          // 0..63
        const int off = pair * 32;
        const int t_row_off = pair * 16;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = ltid + i * 64;  // 0..255
            const int r = idx >> 4;         // 0..15
            const int c = idx & 15;         // 0..15
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                sum = fmaf(sL[off + 16 + r][off + k], sL[off + k][off + c], sum);
            }
            sT[t_row_off + r][c] = sum;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = ltid + i * 64;
            const int r = idx >> 4;
            const int c = idx & 15;
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                sum = fmaf(sL[off + 16 + r][off + 16 + k], sT[t_row_off + k][c], sum);
            }
            sL[off + 16 + r][off + c] = -sum;
        }
        __syncthreads();
    }

    // 4. Merge 32x32 -> 64x64 (all 128 threads update sL[32..63][0..31])
    {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;  // 0..1023
            const int r = idx >> 5;         // 0..31
            const int c = idx & 31;         // 0..31
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                sum = fmaf(sL[32 + r][k], sL[k][c], sum);
            }
            sT[r][c] = sum;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 5;
            const int c = idx & 31;
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                sum = fmaf(sL[32 + r][32 + k], sT[k][c], sum);
            }
            sL[32 + r][c] = -sum;
        }
        __syncthreads();
    }

    // 5. Write M = (I + tril(A, -1))^{-1} back in place
    #pragma unroll 4
    for (int idx = tid; idx < 4096; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        store_elem<T>(mat + idx, (r >= c) ? sL[r][c] : 0.0f);
    }
}

} // namespace

struct alignas(16) bf16x8_s {
    __nv_bfloat16 v[8];
};

// Optimized BT=64 bf16 solver: 128 threads (4 warps), 128-bit bf16x8 loads/stores,
// 2x2 / 2x4 register-tiled block merges (2.7x fewer shared-memory reads), unrolled fixed bounds.
__global__ void solve_tril_64_bf16_fast_kernel(__nv_bfloat16* __restrict__ A, int64_t n_chunks) {
    const int64_t cid = blockIdx.x;
    if (cid >= n_chunks) return;

    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31

    __shared__ float sL[64][65];
    __shared__ float sT[32][33];

    __nv_bfloat16* mat = A + cid * 4096;

    // 1. Vectorized 128-bit load (512 bf16x8 per chunk -> 4 loads/thread)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx8 = tid + i * 128;
        const int r = idx8 >> 3;       // 0..63
        const int c0 = (idx8 & 7) * 8; // 0, 8, ..., 56
        bf16x8_s vec = *reinterpret_cast<const bf16x8_s*>(mat + idx8 * 8);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = c0 + k;
            float val = 0.0f;
            if (r > c) val = __bfloat162float(vec.v[k]);
            else if (r == c) val = 1.0f;
            sL[r][c] = val;
        }
    }
    __syncthreads();

    // 2. Invert all four 16x16 diagonal blocks in parallel (all 4 warps active, lanes 0..15)
    if (lane < 16) {
        const int base = warp_id * 16;
        const int c = lane;
        float m[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m[r] = (r == c) ? 1.0f : 0.0f;
        for (int r = 1; r < 16; ++r) {
            if (c < r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) {
                    sum = fmaf(sL[base + r][base + k], m[k], sum);
                }
                m[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) sL[base + r][base + c] = m[r];
    }
    __syncthreads();

    // 3. Merge pairs 16x16 -> 32x32 (2 warps per pair, 2x2 register tile per thread)
    {
        const int pair = tid >> 6;          // 0 or 1
        const int ltid = tid & 63;          // 0..63
        const int off = pair * 32;
        const int t_row_off = pair * 16;
        const int r0 = (ltid >> 3) * 2;     // 0, 2, ..., 14
        const int c0 = (ltid & 7) * 2;      // 0, 2, ..., 14

        float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = sL[off + 16 + r0][off + k];
            const float a1 = sL[off + 16 + r0 + 1][off + k];
            const float b0 = sL[off + k][off + c0];
            const float b1 = sL[off + k][off + c0 + 1];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        sT[t_row_off + r0][c0]         = acc00;
        sT[t_row_off + r0][c0 + 1]     = acc01;
        sT[t_row_off + r0 + 1][c0]     = acc10;
        sT[t_row_off + r0 + 1][c0 + 1] = acc11;
        __syncthreads();

        acc00 = 0.f; acc01 = 0.f; acc10 = 0.f; acc11 = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = sL[off + 16 + r0][off + 16 + k];
            const float a1 = sL[off + 16 + r0 + 1][off + 16 + k];
            const float b0 = sT[t_row_off + k][c0];
            const float b1 = sT[t_row_off + k][c0 + 1];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        sL[off + 16 + r0][off + c0]         = -acc00;
        sL[off + 16 + r0][off + c0 + 1]     = -acc01;
        sL[off + 16 + r0 + 1][off + c0]     = -acc10;
        sL[off + 16 + r0 + 1][off + c0 + 1] = -acc11;
        __syncthreads();
    }

    // 4. Merge 32x32 -> 64x64 (all 128 threads, 2x4 register tile per thread)
    {
        const int r0 = (tid >> 3) * 2;      // 0, 2, ..., 30
        const int c0 = (tid & 7) * 4;       // 0, 4, ..., 28

        float a0[4] = {0.f, 0.f, 0.f, 0.f};
        float a1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float u0 = sL[32 + r0][k];
            const float u1 = sL[32 + r0 + 1][k];
            const float b0 = sL[k][c0];
            const float b1 = sL[k][c0 + 1];
            const float b2 = sL[k][c0 + 2];
            const float b3 = sL[k][c0 + 3];
            a0[0] = fmaf(u0, b0, a0[0]); a0[1] = fmaf(u0, b1, a0[1]);
            a0[2] = fmaf(u0, b2, a0[2]); a0[3] = fmaf(u0, b3, a0[3]);
            a1[0] = fmaf(u1, b0, a1[0]); a1[1] = fmaf(u1, b1, a1[1]);
            a1[2] = fmaf(u1, b2, a1[2]); a1[3] = fmaf(u1, b3, a1[3]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sT[r0][c0 + j]     = a0[j];
            sT[r0 + 1][c0 + j] = a1[j];
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 4; ++j) { a0[j] = 0.f; a1[j] = 0.f; }
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float u0 = sL[32 + r0][32 + k];
            const float u1 = sL[32 + r0 + 1][32 + k];
            const float b0 = sT[k][c0];
            const float b1 = sT[k][c0 + 1];
            const float b2 = sT[k][c0 + 2];
            const float b3 = sT[k][c0 + 3];
            a0[0] = fmaf(u0, b0, a0[0]); a0[1] = fmaf(u0, b1, a0[1]);
            a0[2] = fmaf(u0, b2, a0[2]); a0[3] = fmaf(u0, b3, a0[3]);
            a1[0] = fmaf(u1, b0, a1[0]); a1[1] = fmaf(u1, b1, a1[1]);
            a1[2] = fmaf(u1, b2, a1[2]); a1[3] = fmaf(u1, b3, a1[3]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sL[32 + r0][c0 + j]     = -a0[j];
            sL[32 + r0 + 1][c0 + j] = -a1[j];
        }
        __syncthreads();
    }

    // 5. Vectorized 128-bit store back to bf16
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx8 = tid + i * 128;
        const int r = idx8 >> 3;
        const int c0 = (idx8 & 7) * 8;
        bf16x8_s vec;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(vec.v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = c0 + 2 * k;
            const float v0 = (r >= c) ? sL[r][c] : 0.0f;
            const float v1 = (r >= c + 1) ? sL[r][c + 1] : 0.0f;
            p[k] = __floats2bfloat162_rn(v0, v1);
        }
        *reinterpret_cast<bf16x8_s*>(mat + idx8 * 8) = vec;
    }
}

extern "C" int solve_tril_64_bf16_launch(void* A, int64_t n_chunks, void* stream) {
    if (n_chunks <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(n_chunks));
    dim3 block(128);
    solve_tril_64_bf16_fast_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(A), n_chunks
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int solve_tril_64_fp32_launch(void* A, int64_t n_chunks, void* stream) {
    if (n_chunks <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(n_chunks));
    dim3 block(128);
    solve_tril_64_kernel<float><<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<float*>(A), n_chunks
    );
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// BT = 32: 1 block = 64 threads (2 warps) per 32x32 matrix (~4.5 KB smem!)
// Vectorized 128-bit bf16x8 loads/stores, 2 parallel 16x16 inversions, 2x2 register-tiled merge.
// ============================================================================
__global__ void solve_tril_32_bf16_kernel(__nv_bfloat16* __restrict__ A, int64_t n_chunks) {
    const int64_t cid = blockIdx.x;
    if (cid >= n_chunks) return;

    const int tid = threadIdx.x;       // 0..63
    const int warp_id = tid >> 5;      // 0 or 1
    const int lane = tid & 31;         // 0..31

    __shared__ float sL[32][33];
    __shared__ float sT[16][17];

    __nv_bfloat16* mat = A + cid * 1024;

    // 1. Vectorized 128-bit load (128 bf16x8 -> 2 loads/thread)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx8 = tid + i * 64;
        const int r = idx8 >> 2;       // 0..31
        const int c0 = (idx8 & 3) * 8; // 0, 8, 16, 24
        bf16x8_s vec = *reinterpret_cast<const bf16x8_s*>(mat + idx8 * 8);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = c0 + k;
            float val = 0.0f;
            if (r > c) val = __bfloat162float(vec.v[k]);
            else if (r == c) val = 1.0f;
            sL[r][c] = val;
        }
    }
    __syncthreads();

    // 2. Invert two 16x16 diagonal blocks in parallel
    if (lane < 16) {
        const int base = warp_id * 16;
        const int c = lane;
        float m[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m[r] = (r == c) ? 1.0f : 0.0f;
        for (int r = 1; r < 16; ++r) {
            if (c < r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) {
                    sum = fmaf(sL[base + r][base + k], m[k], sum);
                }
                m[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) sL[base + r][base + c] = m[r];
    }
    __syncthreads();

    // 3. Single 16x16 merge: 2x2 register tile per thread, unrolled fixed bounds
    {
        const int r0 = (tid >> 3) * 2;
        const int c0 = (tid & 7) * 2;
        float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = sL[16 + r0][k];
            const float a1 = sL[16 + r0 + 1][k];
            const float b0 = sL[k][c0];
            const float b1 = sL[k][c0 + 1];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        sT[r0][c0]         = acc00;
        sT[r0][c0 + 1]     = acc01;
        sT[r0 + 1][c0]     = acc10;
        sT[r0 + 1][c0 + 1] = acc11;
        __syncthreads();

        acc00 = 0.f; acc01 = 0.f; acc10 = 0.f; acc11 = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = sL[16 + r0][16 + k];
            const float a1 = sL[16 + r0 + 1][16 + k];
            const float b0 = sT[k][c0];
            const float b1 = sT[k][c0 + 1];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        sL[16 + r0][c0]         = -acc00;
        sL[16 + r0][c0 + 1]     = -acc01;
        sL[16 + r0 + 1][c0]     = -acc10;
        sL[16 + r0 + 1][c0 + 1] = -acc11;
        __syncthreads();
    }

    // 4. Vectorized 128-bit store back to bf16
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx8 = tid + i * 64;
        const int r = idx8 >> 2;
        const int c0 = (idx8 & 3) * 8;
        bf16x8_s vec;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(vec.v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = c0 + 2 * k;
            const float v0 = (r >= c) ? sL[r][c] : 0.0f;
            const float v1 = (r >= c + 1) ? sL[r][c + 1] : 0.0f;
            p[k] = __floats2bfloat162_rn(v0, v1);
        }
        *reinterpret_cast<bf16x8_s*>(mat + idx8 * 8) = vec;
    }
}

// ============================================================================
// BT = 16: 1 warp per 16x16 matrix, 4 matrices per block (128 threads, 0 smem!)
// ============================================================================
__global__ void solve_tril_16_bf16_kernel(__nv_bfloat16* __restrict__ A, int64_t n_chunks) {
    const int warp_in_blk = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;          // 0..31
    const int64_t cid = (int64_t)blockIdx.x * 4 + warp_in_blk;
    if (cid >= n_chunks) return;

    __shared__ float sL[4][16][17];
    __nv_bfloat16* mat = A + cid * 256;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        const int r = idx >> 4;
        const int c = idx & 15;
        float val = 0.0f;
        if (r > c) val = __bfloat162float(mat[idx]);
        else if (r == c) val = 1.0f;
        sL[warp_in_blk][r][c] = val;
    }
    __syncwarp();

    if (lane < 16) {
        const int c = lane;
        float m[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m[r] = (r == c) ? 1.0f : 0.0f;
        for (int r = 1; r < 16; ++r) {
            if (c < r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) {
                    sum = fmaf(sL[warp_in_blk][r][k], m[k], sum);
                }
                m[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) sL[warp_in_blk][r][c] = m[r];
    }
    __syncwarp();

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        const int r = idx >> 4;
        const int c = idx & 15;
        mat[idx] = __float2bfloat16_rn((r >= c) ? sL[warp_in_blk][r][c] : 0.0f);
    }
}

extern "C" int solve_tril_32_bf16_launch(void* A, int64_t n_chunks, void* stream) {
    if (n_chunks <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(n_chunks));
    dim3 block(64);
    solve_tril_32_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(A), n_chunks
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int solve_tril_16_bf16_launch(void* A, int64_t n_chunks, void* stream) {
    if (n_chunks <= 0) return 0;
    dim3 grid(static_cast<unsigned int>((n_chunks + 3) / 4));
    dim3 block(128);
    solve_tril_16_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(A), n_chunks
    );
    return static_cast<int>(cudaGetLastError());
}
