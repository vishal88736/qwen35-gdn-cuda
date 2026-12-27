#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int GDN_WIN_W = 32;

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Tensor-Core MMA win32 flush directly on exact FP16 S0 (zero bit-pack/unpack ALU).
// Same 28.7 KB smem -> 3 CTAs/SM on sm_89 Ada.
__global__ void gdn_win32_flush_all18_fp16_mma_kernel(
    __half* __restrict__ s0_all,
    const __half* __restrict__ win_k_all,
    const __half* __restrict__ win_u_all,
    const float* __restrict__ win_g_all,
    const int32_t* __restrict__ win_pos,
    int total_bh
) {
    if (win_pos[0] != GDN_WIN_W - 1) return;
    constexpr int D = 128;
    constexpr int PAD_K = 40;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tidg = lane & 3;
    const int vx = tid & 15;
    const int ky = tid >> 4;
    const int v_col = vx * 8;

    __shared__ float s_dec[GDN_WIN_W];
    __shared__ __half s_wk_t[D][PAD_K];
    __shared__ __half s_wu_t[D][PAD_K];
    __shared__ float s_ep[16][D];

    for (int64_t bh = blockIdx.x; bh < total_bh; bh += gridDim.x) {
        const float g_last = win_g_all[bh * GDN_WIN_W + (GDN_WIN_W - 1)];
        const float decay = expf(g_last);
        if (tid < GDN_WIN_W) s_dec[tid] = expf(g_last - win_g_all[bh * GDN_WIN_W + tid]);
        __syncthreads();

        const __half* wk_head = win_k_all + bh * (GDN_WIN_W * D);
        const __half* wu_head = win_u_all + bh * (GDN_WIN_W * D);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx8 = tid + it * 128;
            const int wi = idx8 >> 4;
            const int c8 = (idx8 & 15) * 8;
            const float dec = s_dec[wi];
            const uint4 wpk = __ldg(reinterpret_cast<const uint4*>(wk_head + wi * D + c8));
            const uint4 upk = __ldg(reinterpret_cast<const uint4*>(wu_head + wi * D + c8));
            const __half2* kp = reinterpret_cast<const __half2*>(&wpk);
            const __half* up = reinterpret_cast<const __half*>(&upk);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 kf = __half22float2(kp[p]);
                s_wk_t[c8 + 2 * p][wi]     = __float2half_rn(kf.x * dec);
                s_wk_t[c8 + 2 * p + 1][wi] = __float2half_rn(kf.y * dec);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_wu_t[c8 + j][wi] = up[j];
            }
        }
        __syncthreads();

        __half* S_head = s0_all + bh * (D * D);
        const int warp_n = warp_id * 32;
        #pragma unroll 1
        for (int mb = 0; mb < 8; ++mb) {
            const int m_row = mb * 16;
            const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][tidg * 2]);
            const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][tidg * 2]);
            const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][tidg * 2 + 8]);
            const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][tidg * 2 + 8]);

            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][16 + tidg * 2]);
            const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][16 + tidg * 2]);
            const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][16 + tidg * 2 + 8]);
            const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][16 + tidg * 2 + 8]);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_col = warp_n + nt * 8;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2 + 8]);
                mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][16 + tidg * 2]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][16 + tidg * 2 + 8]);
                mma_m16n8k16_f16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                const int c0 = n_col + tidg * 2;
                s_ep[gid][c0]         = d0;
                s_ep[gid][c0 + 1]     = d1;
                s_ep[gid + 8][c0]     = d2;
                s_ep[gid + 8][c0 + 1] = d3;
            }
            __syncthreads();

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int lr = r * 8 + ky;
                const int k_idx = m_row + lr;
                const uint4 sp = __ldcs(reinterpret_cast<const uint4*>(S_head + k_idx * D + v_col));
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sp.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sp.w));
                const float4 e0 = *reinterpret_cast<const float4*>(&s_ep[lr][v_col]);
                const float4 e1 = *reinterpret_cast<const float4*>(&s_ep[lr][v_col + 4]);
                uint4 out_s;
                __half2* hp = reinterpret_cast<__half2*>(&out_s);
                hp[0] = __floats2half2_rn(fmaf(f0.x, decay, e0.x), fmaf(f0.y, decay, e0.y));
                hp[1] = __floats2half2_rn(fmaf(f1.x, decay, e0.z), fmaf(f1.y, decay, e0.w));
                hp[2] = __floats2half2_rn(fmaf(f2.x, decay, e1.x), fmaf(f2.y, decay, e1.y));
                hp[3] = __floats2half2_rn(fmaf(f3.x, decay, e1.z), fmaf(f3.y, decay, e1.w));
                __stcs(reinterpret_cast<uint4*>(S_head + k_idx * D + v_col), out_s);
            }
            __syncthreads();
        }
    }
}

} // namespace

extern "C" int gdn_win32_flush_all18_fp16_mma_launch(
    void* s0_all,
    const void* win_k_all, const void* win_u_all, const void* win_g_all,
    const void* win_pos, int B, int n_gdn, void* stream
) {
    const int total_bh = n_gdn * B * 16;
    if (total_bh <= 0) return 0;
    const int grid = (total_bh < 512) ? total_bh : 512;
    gdn_win32_flush_all18_fp16_mma_kernel<<<static_cast<unsigned int>(grid), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__half*>(s0_all),
        reinterpret_cast<const __half*>(win_k_all), reinterpret_cast<const __half*>(win_u_all),
        reinterpret_cast<const float*>(win_g_all), reinterpret_cast<const int32_t*>(win_pos), total_bh);
    return static_cast<int>(cudaGetLastError());
}
