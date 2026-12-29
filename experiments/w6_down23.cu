#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cuda_runtime.h>

// One warp per output row. Each iteration reads 16 packed weights per lane.
__global__ void down_w6(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ low, const uint8_t* __restrict__ high,
    const __half* __restrict__ scale, __nv_bfloat16* __restrict__ output
) {
    constexpr int K = 3584;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    float accum = 0.0f;
    #pragma unroll 1
    for (int start = 0; start < K; start += 512) {
        const int k = start + lane * 16;
        const uint2 lo = __ldcs(reinterpret_cast<const uint2*>(low + row * (K / 2) + k / 2));
        const uint32_t hi = __ldcs(reinterpret_cast<const uint32_t*>(high + row * (K / 4) + k / 4));
        const float group_scale = __half2float(scale[row * (K / 128) + k / 128]);
        float dot = 0.0f;
        #pragma unroll
        for (int section = 0; section < 2; ++section) {
            const unsigned lo_bits = section == 0 ? lo.x : lo.y;
            const auto* a = reinterpret_cast<const __nv_bfloat162*>(input + k + 8 * section);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned offset = 8 * section + 2 * pair;
                const int w0 = int(((lo_bits >> (8 * pair)) & 15u) | (((hi >> (2 * offset)) & 3u) << 4)) - 31;
                const int w1 = int(((lo_bits >> (8 * pair + 4)) & 15u) | (((hi >> (2 * offset + 2)) & 3u) << 4)) - 31;
                const float2 x = __bfloat1622float2(a[pair]);
                dot = fmaf(float(w0), x.x, dot);
                dot = fmaf(float(w1), x.y, dot);
            }
        }
        accum = fmaf(dot, group_scale, accum);
    }
    #pragma unroll
    for (int displacement = 16; displacement > 0; displacement /= 2)
        accum += __shfl_xor_sync(0xffffffff, accum, displacement);
    if (lane == 0) output[row] = __float2bfloat16_rn(accum);
}

extern "C" int down_w6_launch(const void* input, const void* low, const void* high,
                              const void* scale, void* output, void* stream) {
    down_w6<<<256, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<const uint8_t*>(low),
        static_cast<const uint8_t*>(high), static_cast<const __half*>(scale),
        static_cast<__nv_bfloat16*>(output)
    );
    return static_cast<int>(cudaGetLastError());
}
