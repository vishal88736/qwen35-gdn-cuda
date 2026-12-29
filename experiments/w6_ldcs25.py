"""Benchmark __ldcs streaming hint and unpack variants for B1 W6 GEMV kernels (GB/s vs W8)."""
import ctypes
import json
from pathlib import Path
from statistics import median

import torch
from gdnbench.cuda import load_cuda, ptr, stream

cu_src = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cuda_runtime.h>

struct alignas(16) bf16x8 { __nv_bfloat16 v[8]; };

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Original w6a16_g128_lm_gemv_kernel (BM=1, WARPS=4) without vs with __ldcs
template <bool USE_CS, int WARPS = 4>
__global__ void lm_w6_b1_kernel(
    const __nv_bfloat16* __restrict__ x_rot,
    const uint8_t* __restrict__ w_lo4,
    const uint8_t* __restrict__ w_hi2,
    const __half* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int V
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS + warp_id;
    if (n >= V) return;
    const int k = lane * 32;
    const uint4 lo_v = USE_CS ? __ldcs(reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16))
                              : *reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16);
    const uint2 hi_v = USE_CS ? __ldcs(reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8))
                              : *reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8);
    const __half sc_h = USE_CS ? __ldcs(w_sc + (int64_t)n * 8 + (lane >> 2))
                               : w_sc[(int64_t)n * 8 + (lane >> 2)];
    const float sc = __half2float(sc_h);
    const uint8_t* lo_b = reinterpret_cast<const uint8_t*>(&lo_v);
    const uint8_t* hi_b = reinterpret_cast<const uint8_t*>(&hi_v);
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x_rot + k + c * 8));
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bi = c * 4 + i;
            const uint8_t bl = lo_b[bi];
            const uint8_t bh = hi_b[bi >> 1];
            const int sh = (bi & 1) << 2;
            const int u0 = int(bl & 0x0Fu) | ((int(bh >> sh) & 0x03) << 4);
            const int u1 = int(bl >> 4)    | ((int(bh >> (sh + 2)) & 0x03) << 4);
            const float2 f = __bfloat1622float2(x2[i]);
            dot = fmaf(float(u0 - 31), f.x, dot);
            dot = fmaf(float(u1 - 31), f.y, dot);
        }
        acc += dot;
    }
    const float tot = warp_sum(acc * sc);
    if (lane == 0) out[n] = __float2bfloat16_rn(tot);
}

// Alternative: shared memory x_rot + __ldcs + 4/8 warps + BF16x2 arithmetic (exact FP32 acc via -31 offset trick:
// sum((u - 31) * x) = sum(u * x) - 31 * sum(x)! Eliminates 32 subtractions per lane!)
template <int WARPS, bool USE_CS, bool USE_SUMX>
__global__ void lm_w6_b1_v2_kernel(
    const __nv_bfloat16* __restrict__ x_rot,
    const uint8_t* __restrict__ w_lo4,
    const uint8_t* __restrict__ w_hi2,
    const __half* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int V
) {
    __shared__ alignas(16) __nv_bfloat16 sx[1024];
    const int tid = threadIdx.x;
    for (int i = tid; i < 128; i += WARPS * 32) {
        *reinterpret_cast<bf16x8*>(sx + i * 8) = *reinterpret_cast<const bf16x8*>(x_rot + i * 8);
    }
    __syncthreads();
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * WARPS + warp_id;
    if (n >= V) return;
    const int k = lane * 32;
    const uint4 lo_v = USE_CS ? __ldcs(reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16))
                              : *reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16);
    const uint2 hi_v = USE_CS ? __ldcs(reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8))
                              : *reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8);
    const float sc = __half2float(USE_CS ? __ldcs(w_sc + (int64_t)n * 8 + (lane >> 2))
                                         : w_sc[(int64_t)n * 8 + (lane >> 2)]);
    const uint8_t* lo_b = reinterpret_cast<const uint8_t*>(&lo_v);
    const uint8_t* hi_b = reinterpret_cast<const uint8_t*>(&hi_v);
    float acc = 0.0f, sx_sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const bf16x8 xv = *reinterpret_cast<const bf16x8*>(sx + k + c * 8);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xv.v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bi = c * 4 + i;
            const uint8_t bl = lo_b[bi];
            const uint8_t bh = hi_b[bi >> 1];
            const int sh = (bi & 1) << 2;
            const int u0 = int(bl & 0x0Fu) | ((int(bh >> sh) & 0x03) << 4);
            const int u1 = int(bl >> 4)    | ((int(bh >> (sh + 2)) & 0x03) << 4);
            const float2 f = __bfloat1622float2(x2[i]);
            if constexpr (USE_SUMX) {
                acc = fmaf(float(u0), f.x, acc);
                acc = fmaf(float(u1), f.y, acc);
                sx_sum += f.x + f.y;
            } else {
                acc = fmaf(float(u0 - 31), f.x, acc);
                acc = fmaf(float(u1 - 31), f.y, acc);
            }
        }
    }
    if constexpr (USE_SUMX) acc = fmaf(-31.0f, sx_sum, acc);
    const float tot = warp_sum(acc * sc);
    if (lane == 0) out[n] = __float2bfloat16_rn(tot);
}

// Also packed W6 with 2 rows per warp? Or 4+2 interleaved? Test w8 for comparison on same shape!
__global__ void lm_w8_b1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int V
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    if (n >= V) return;
    float acc = 0.0f;
    #pragma unroll
    for (int kb = 0; kb < 1024; kb += 512) {
        const int k = kb + lane * 16;
        const float sc = __ldcs(w_sc + (int64_t)n * 8 + (k >> 7));
        const int4 wv = __ldcs(reinterpret_cast<const int4*>(w_q + (int64_t)n * 1024 + k));
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(x + k);
        const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(x + k + 8);
        const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
        const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(p0[i]), f1 = __bfloat1622float2(p1[i]);
            dot = fmaf(float(wb[2*i]), f0.x, dot);
            dot = fmaf(float(wb[2*i+1]), f0.y, dot);
            dot = fmaf(float(wb[8+2*i]), f1.x, dot);
            dot = fmaf(float(wb[8+2*i+1]), f1.y, dot);
        }
        acc = fmaf(dot, sc, acc);
    }
    const float tot = warp_sum(acc);
    if (lane == 0) out[n] = __float2bfloat16_rn(tot);
}

extern "C" int run_lm_w6(int mode, const void* x, const void* lo, const void* hi, const void* sc, void* out, int V, void* s) {
    cudaStream_t st = static_cast<cudaStream_t>(s);
    if (mode == 0) lm_w6_b1_kernel<false, 4><<<(V+3)/4, 128, 0, st>>>((const __nv_bfloat16*)x,(const uint8_t*)lo,(const uint8_t*)hi,(const __half*)sc,(__nv_bfloat16*)out,V);
    else if (mode == 1) lm_w6_b1_kernel<true, 4><<<(V+3)/4, 128, 0, st>>>((const __nv_bfloat16*)x,(const uint8_t*)lo,(const uint8_t*)hi,(const __half*)sc,(__nv_bfloat16*)out,V);
    else if (mode == 2) lm_w6_b1_kernel<true, 8><<<(V+7)/8, 256, 0, st>>>((const __nv_bfloat16*)x,(const uint8_t*)lo,(const uint8_t*)hi,(const __half*)sc,(__nv_bfloat16*)out,V);
    else if (mode == 3) lm_w6_b1_v2_kernel<4, true, false><<<(V+3)/4, 128, 0, st>>>((const __nv_bfloat16*)x,(const uint8_t*)lo,(const uint8_t*)hi,(const __half*)sc,(__nv_bfloat16*)out,V);
    else if (mode == 4) lm_w6_b1_v2_kernel<8, true, false><<<(V+7)/8, 256, 0, st>>>((const __nv_bfloat16*)x,(const uint8_t*)lo,(const uint8_t*)hi,(const __half*)sc,(__nv_bfloat16*)out,V);
    else if (mode == 5) lm_w6_b1_v2_kernel<8, true, true><<<(V+7)/8, 256, 0, st>>>((const __nv_bfloat16*)x,(const uint8_t*)lo,(const uint8_t*)hi,(const __half*)sc,(__nv_bfloat16*)out,V);
    else if (mode == 6) lm_w6_b1_v2_kernel<4, false, true><<<(V+3)/4, 128, 0, st>>>((const __nv_bfloat16*)x,(const uint8_t*)lo,(const uint8_t*)hi,(const __half*)sc,(__nv_bfloat16*)out,V);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int run_lm_w8(const void* x, const void* q, const void* sc, void* out, int V, void* s) {
    lm_w8_b1_kernel<<<(V+3)/4, 128, 0, static_cast<cudaStream_t>(s)>>>((const __nv_bfloat16*)x,(const int8_t*)q,(const float*)sc,(__nv_bfloat16*)out,V);
    return static_cast<int>(cudaGetLastError());
}
"""
cu_path = Path("experiments/.build/w6_ldcs25.cu")
cu_path.write_text(cu_src)
lib = load_cuda([str(cu_path)], name="w6_ldcs25", extra_flags=("--ptxas-options=-v",), verbose=False)
lib.run_lm_w6.restype = ctypes.c_int
lib.run_lm_w8.restype = ctypes.c_int

V, K = 248320, 1024
x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
lo = torch.randint(0, 256, (V, K // 2), device="cuda", dtype=torch.uint8)
hi = torch.randint(0, 256, (V, K // 4), device="cuda", dtype=torch.uint8)
sc = torch.rand(V, K // 128, device="cuda", dtype=torch.float16) * 0.05
wq = torch.randint(-127, 127, (V, K), device="cuda", dtype=torch.int8)
wsc = torch.rand(V, K // 128, device="cuda", dtype=torch.float32) * 0.05
out = torch.empty(V, device="cuda", dtype=torch.bfloat16)
w6_bytes = V * (K // 2 + K // 4 + (K // 128) * 2) + K * 2 + V * 2
w8_bytes = V * (K + (K // 128) * 4) + K * 2 + V * 2

names = [
    (0, "w6_orig_4w"), (1, "w6_ldcs_4w"), (2, "w6_ldcs_8w"),
    (3, "w6_smem_cs_4w"), (4, "w6_smem_cs_8w"), (5, "w6_smem_cs_8w_sumx"), (6, "w6_smem_4w_sumx"),
]
ref = None
for m, name in names:
    lib.run_lm_w6(m, ptr(x), ptr(lo), ptr(hi), ptr(sc), ptr(out), V, stream())
    torch.cuda.synchronize()
    if ref is None: ref = out.clone()
    else: assert torch.allclose(out, ref, rtol=1e-2, atol=1e-2), name

flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
res = {}
for m, name in names + [(-1, "w8_ldcs_4w")]:
    ms = []
    for it in range(14):
        flush.zero_()
        e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        e0.record()
        if m >= 0: lib.run_lm_w6(m, ptr(x), ptr(lo), ptr(hi), ptr(sc), ptr(out), V, stream())
        else: lib.run_lm_w8(ptr(x), ptr(wq), ptr(wsc), ptr(out), V, stream())
        e1.record()
        e1.synchronize()
        if it >= 4: ms.append(e0.elapsed_time(e1))
    b = w6_bytes if m >= 0 else w8_bytes
    gbs = (b / 1e9) / (median(ms) / 1e3)
    res[name] = {"ms": ms, "med": median(ms), "gb_s": gbs}
    print(f"{name:22s}: {median(ms):.4f} ms  {gbs:.1f} GB/s logical", flush=True)

Path("experiments/results/w6_ldcs25.json").write_text(json.dumps(res, indent=2) + "\n")
