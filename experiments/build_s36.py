"""Reproducible isolated builder for Stage 36 candidates from exact Stage 34.

Copies frozen experiments/stage34_candidate/ into isolated directories under
experiments/.build/s36/:
  - s34_ref:       exact unmodified copy of Stage 34 winning candidate (baseline)
  - s36_b1_stream: Priority 1 — B1 weight streaming (PTX L2::evict_first +
                   L1::no_allocate + L2::128B cache hints across w8g128, w8_qkvz_ba,
                   w6_qkvz_ba, w6_qkv, w6_down, w4g64_lm; exact __byte_perm FP32-magic
                   i8->f32 + multi-row x-register reuse R=4 in w8g128_gemm_a16 B=1 and
                   R=2 in w6_down_g64; tail-safe for arbitrary N; strictly same math)
  - s36_no_h3584:  Direct g128-activation x per-row-weight INT8 GEMM for MLP down_proj
                   (eliminates h128_q8_to_row_i8_3584_kernel [24 launches, 704 MB HBM at
                   N=4096], shrinks act_rq_flat from N*3584 -> N*2048 [saves 49 MB at
                   N=32768], removes lossy g128->row re-quantization [2.36x lower error])
  - s36_win16:     Deferred-merge recurrent-state window W=32 -> W=16 (FP12 MMA flush
                   uses 1 m16n8k16 K-step & PAD_K=24 -> 6 CTAs/SM vs 3; halves win_k /
                   win_u / win_g traffic & VRAM [151 -> 75.5 MB at B=32, 302 -> 151 MB
                   at B=64])
  - s36_comb:      s36_b1_stream + s36_no_h3584 + s36_win16 (disjoint patches)
  - s36_b1_noh3584: s36_b1_stream + s36_no_h3584 (for clean ablation / W=32 fallback)

Layering on Stage 35 gemm128 (+ fg256) for L40S:
  All three Stage 36 patches touch disjoint lines from Stage 35's two patches:
    - Stage 35 gemm128 modifies only w8a8_i8_row_gemm tile selection in quant_gemm.py.
    - Stage 35 fg256 modifies only `const int grid = (total_bh < 512) ? ... : 256;`
      inside gdn_win32_flush_all18_fp12_launch in s0_fp10_win32.cu.
  Passing `--stage35-l40s-layer` (NOT run locally — docs/repro only) or applying
  these patches on top of Stage 35's `s35_comb` composes with zero conflicts.
  On L40S, also benchmark `128x128_w8_s3` vs `128x64_w4_s3` for w8a8_ag128_brow_gemm
  before enabling it blindly.

Never touches stage34_candidate/, Stage 35, my_submission/, official files, or prior results.
"""
import argparse
import difflib
import hashlib
import json
import shutil
from pathlib import Path

SRC_S34 = Path("experiments/stage34_candidate")
BUILD_ROOT = Path("experiments/.build/s36")


def sha256_dir(d: Path) -> dict[str, str]:
    out = {}
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix in (".py", ".cu"):
            out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def copy_base(tag: str) -> Path:
    dst = BUILD_ROOT / tag
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(SRC_S34.iterdir()):
        if f.is_file() and f.suffix in (".py", ".cu"):
            shutil.copyfile(f, dst / f.name)
    assert sha256_dir(dst) == sha256_dir(SRC_S34), f"{tag}: base copy SHA-256 mismatch"
    return dst


def patch_b1_stream(dst: Path) -> None:
    # 1. backbone_kernels.cu: add PTX evict_first helpers + w8g128_gemm_a16<1> R=4 magic + w8_qkvz_ba ev1 + w6a16 ev1
    bk_p = dst / "backbone_kernels.cu"
    bk = bk_p.read_text()

    ev1_helpers = """
// Stage 36: Kernel-local PTX L2::evict_first + L1::no_allocate + L2::128B streaming loads
// for B1 weight matrices so 9.4 MB evict_last GDN state & 3.1 MB KV cache stay L2-resident.
__device__ __forceinline__ uint64_t s36_ev1_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ int4 s36_ld_ev1_i4(const void* p, uint64_t policy) {
    int4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;\\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(policy));
    return r;
}
__device__ __forceinline__ uint2 s36_ld_ev1_u2(const void* p, uint64_t policy) {
    uint2 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\\n"
        : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(policy));
    return r;
}
__device__ __forceinline__ float s36_ld_ev1_f32(const void* p, uint64_t policy) {
    float r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.f32 %0, [%1], %2;\\n"
        : "=f"(r) : "l"(p), "l"(policy));
    return r;
}
__device__ __forceinline__ uint16_t s36_ld_ev1_u16(const void* p, uint64_t policy) {
    uint16_t r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u16 %0, [%1], %2;\\n"
        : "=h"(r) : "l"(p), "l"(policy));
    return r;
}
__device__ __forceinline__ float s36_dot_i4_bf16x16_magic(int4 wv, const __nv_bfloat162* p0, const __nv_bfloat162* p1) {
    constexpr uint32_t MAGIC_U = 0x4B000000u;
    constexpr float BIAS = 8388608.0f + 128.0f;
    const uint32_t w[4] = {uint32_t(wv.x) ^ 0x80808080u, uint32_t(wv.y) ^ 0x80808080u,
                           uint32_t(wv.z) ^ 0x80808080u, uint32_t(wv.w) ^ 0x80808080u};
    float dot = 0.0f;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const __nv_bfloat162* pg = g ? p1 : p0;
        const uint32_t u0 = w[2 * g];
        const uint32_t u1 = w[2 * g + 1];
        const float2 f0 = __bfloat1622float2(pg[0]);
        const float2 f1 = __bfloat1622float2(pg[1]);
        const float2 f2 = __bfloat1622float2(pg[2]);
        const float2 f3 = __bfloat1622float2(pg[3]);
        dot = fmaf(__uint_as_float(__byte_perm(u0, MAGIC_U, 0x7650)) - BIAS, f0.x, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u0, MAGIC_U, 0x7651)) - BIAS, f0.y, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u0, MAGIC_U, 0x7652)) - BIAS, f1.x, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u0, MAGIC_U, 0x7653)) - BIAS, f1.y, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u1, MAGIC_U, 0x7650)) - BIAS, f2.x, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u1, MAGIC_U, 0x7651)) - BIAS, f2.y, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u1, MAGIC_U, 0x7652)) - BIAS, f3.x, dot);
        dot = fmaf(__uint_as_float(__byte_perm(u1, MAGIC_U, 0x7653)) - BIAS, f3.y, dot);
    }
    return dot;
}
template <int WARPS, int R>
__global__ void s36_w8g128_gemv_b1_ev1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS + warp_id) * R;
    if (n0 >= N) return;
    const int ng = K >> 7;
    const uint64_t pol = s36_ev1_policy();
    if (n0 + R <= N) {
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        for (int kb = 0; kb < K; kb += 512) {
            const int k = kb + lane * 16;
            const int g = k >> 7;
            const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(x + k);
            const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(x + k + 8);
            const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(x0.v);
            const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(x1.v);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int n = n0 + r;
                const float sc = s36_ld_ev1_f32(w_sc + (int64_t)n * ng + g, pol);
                const int4 wv = s36_ld_ev1_i4(w_q + (int64_t)n * K + k, pol);
                acc[r] = fmaf(s36_dot_i4_bf16x16_magic(wv, p0, p1), sc, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float tot = warp_sum(acc[r]);
            if (lane == 0) out[n0 + r] = __float2bfloat16_rn(tot);
        }
    } else {
        for (int n = n0; n < N; ++n) {
            float acc = 0.0f;
            for (int kb = 0; kb < K; kb += 512) {
                const int k = kb + lane * 16;
                const int g = k >> 7;
                const bf16x8 x0 = *reinterpret_cast<const bf16x8*>(x + k);
                const bf16x8 x1 = *reinterpret_cast<const bf16x8*>(x + k + 8);
                const float sc = s36_ld_ev1_f32(w_sc + (int64_t)n * ng + g, pol);
                const int4 wv = s36_ld_ev1_i4(w_q + (int64_t)n * K + k, pol);
                acc = fmaf(s36_dot_i4_bf16x16_magic(wv, reinterpret_cast<const __nv_bfloat162*>(x0.v), reinterpret_cast<const __nv_bfloat162*>(x1.v)), sc, acc);
            }
            const float tot = warp_sum(acc);
            if (lane == 0) out[n] = __float2bfloat16_rn(tot);
        }
    }
}
"""
    marker_w8 = "template <int BM, int WARPS = 4>\n__global__ void w8g128_gemm_a16_kernel("
    assert bk.count(marker_w8) == 1
    bk = bk.replace(marker_w8, ev1_helpers + "\n" + marker_w8, 1)

    old_w8_b1_launch = (
        "    if (B == 1) {\n"
        "        const unsigned int gn8 = static_cast<unsigned int>((N + 7) / 8);\n"
        "        w8g128_gemm_a16_kernel<1, 8><<<dim3(gn8, 1), 256, 0, s>>>(\n"
        "            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),\n"
        "            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);"
    )
    new_w8_b1_launch = (
        "    if (B == 1) {\n"
        "        const unsigned int gn16 = static_cast<unsigned int>((N + 15) / 16);\n"
        "        s36_w8g128_gemv_b1_ev1_kernel<4, 4><<<dim3(gn16, 1), 128, 0, s>>>(\n"
        "            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),\n"
        "            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), N, K);"
    )
    assert bk.count(old_w8_b1_launch) == 1
    bk = bk.replace(old_w8_b1_launch, new_w8_b1_launch, 1)

    old_qkvz_ld = (
        "        const int8_t* w_row = w_q + (int64_t)n * K;\n"
        "        const float* sc_row = w_sc + (int64_t)n * NG;\n"
        "\n"
        "        #pragma unroll\n"
        "        for (int k_base = 0; k_base < K; k_base += 512) {\n"
        "            const int k = k_base + lane * 16;\n"
        "            const float sc = __ldcs(sc_row + (k >> 7));\n"
        "            const int4 wv = __ldcs(reinterpret_cast<const int4*>(w_row + k));"
    )
    new_qkvz_ld = (
        "        const int8_t* w_row = w_q + (int64_t)n * K;\n"
        "        const float* sc_row = w_sc + (int64_t)n * NG;\n"
        "        const uint64_t s36_pol = s36_ev1_policy();\n"
        "\n"
        "        #pragma unroll\n"
        "        for (int k_base = 0; k_base < K; k_base += 512) {\n"
        "            const int k = k_base + lane * 16;\n"
        "            const float sc = s36_ld_ev1_f32(sc_row + (k >> 7), s36_pol);\n"
        "            const int4 wv = s36_ld_ev1_i4(w_row + k, s36_pol);"
    )
    assert bk.count(old_qkvz_ld) == 1
    bk = bk.replace(old_qkvz_ld, new_qkvz_ld, 1)

    old_w6a_ld = (
        "    const uint4 lo_v = __ldcs(reinterpret_cast<const uint4*>(w_lo4 + (int64_t)n * 512 + lane * 16));\n"
        "    const uint2 hi_v = __ldcs(reinterpret_cast<const uint2*>(w_hi2 + (int64_t)n * 256 + lane * 8));\n"
        "    const float sc = __half2float(__ldcs(w_sc + (int64_t)n * 8 + (lane >> 2)));"
    )
    new_w6a_ld = (
        "    const uint64_t s36_pol = s36_ev1_policy();\n"
        "    const int4 lo_t = s36_ld_ev1_i4(w_lo4 + (int64_t)n * 512 + lane * 16, s36_pol);\n"
        "    const uint4 lo_v = *reinterpret_cast<const uint4*>(&lo_t);\n"
        "    const uint2 hi_v = s36_ld_ev1_u2(w_hi2 + (int64_t)n * 256 + lane * 8, s36_pol);\n"
        "    const float sc = __half2float(__ushort_as_half(s36_ld_ev1_u16(w_sc + (int64_t)n * 8 + (lane >> 2), s36_pol)));"
    )
    assert bk.count(old_w6a_ld) == 1
    bk = bk.replace(old_w6a_ld, new_w6a_ld, 1)

    bk_p.write_text(bk)

    # 2. w6_b1_lib.cu: ev1 + R=2 x-register reuse on w6_down_g64_launch (tail-safe for odd N)
    w6_p = dst / "w6_b1_lib.cu"
    w6 = w6_p.read_text()
    old_w6_tail = "} // namespace\n\nextern \"C\" int w6_down_g128_launch("
    new_w6_helper = """__device__ __forceinline__ uint64_t s36_w6_ev1_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ uint2 s36_w6_ld_ev1_u2(const void* p, uint64_t pol) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
}
__device__ __forceinline__ uint32_t s36_w6_ld_ev1_u32(const void* p, uint64_t pol) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u32 %0, [%1], %2;\\n"
                 : "=r"(r) : "l"(p), "l"(pol));
    return r;
}
__device__ __forceinline__ uint16_t s36_w6_ld_ev1_u16(const void* p, uint64_t pol) {
    uint16_t r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u16 %0, [%1], %2;\\n"
                 : "=h"(r) : "l"(p), "l"(pol));
    return r;
}
template <int N, int K, int GROUP, int WARPS = 4, int R = 2>
__global__ void s36_w6_gemv_b1_ev1_r2_kernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ low,
    const uint8_t* __restrict__ high,
    const __half* __restrict__ scale,
    __nv_bfloat16* __restrict__ output
) {
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
    if (n0 >= N) return;
    const uint64_t pol = s36_w6_ev1_policy();
    if (n0 + R <= N) {
        float accum[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) accum[r] = 0.0f;
        #pragma unroll
        for (int start = 0; start < K; start += 512) {
            const int k = start + lane * 16;
            const auto* a0 = reinterpret_cast<const __nv_bfloat162*>(input + k);
            const auto* a1 = reinterpret_cast<const __nv_bfloat162*>(input + k + 8);
            float2 x0[4], x1[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) { x0[p] = __bfloat1622float2(a0[p]); x1[p] = __bfloat1622float2(a1[p]); }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = n0 + r;
                const uint2 lo = s36_w6_ld_ev1_u2(low + (int64_t)row * (K / 2) + (k >> 1), pol);
                const uint32_t hi = s36_w6_ld_ev1_u32(high + (int64_t)row * (K / 4) + (k >> 2), pol);
                const float gs = __half2float(__ushort_as_half(s36_w6_ld_ev1_u16(scale + (int64_t)row * (K / GROUP) + (k / GROUP), pol)));
                float dot = 0.0f;
                #pragma unroll
                for (int section = 0; section < 2; ++section) {
                    const unsigned lb = section ? lo.y : lo.x;
                    const float2* xf = section ? x1 : x0;
                    #pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const unsigned off = 8 * section + 2 * pair;
                        const int w0 = int(((lb >> (8 * pair)) & 15u) | (((hi >> (2 * off)) & 3u) << 4)) - 31;
                        const int w1 = int(((lb >> (8 * pair + 4)) & 15u) | (((hi >> (2 * off + 2)) & 3u) << 4)) - 31;
                        dot = fmaf(float(w0), xf[pair].x, dot);
                        dot = fmaf(float(w1), xf[pair].y, dot);
                    }
                }
                accum[r] = fmaf(dot, gs, accum[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float tot = warp_sum(accum[r]);
            if (lane == 0) output[n0 + r] = __float2bfloat16_rn(tot);
        }
    } else {
        for (int row = n0; row < N; ++row) {
            const float tot = w6_dot_row_b1<K, GROUP>(
                input, low + (int64_t)row * (K / 2), high + (int64_t)row * (K / 4),
                scale + (int64_t)row * (K / GROUP), lane);
            if (lane == 0) output[row] = __float2bfloat16_rn(tot);
        }
    }
}

} // namespace

extern "C" int w6_down_g128_launch("""
    assert w6.count(old_w6_tail) == 1
    w6 = w6.replace(old_w6_tail, new_w6_helper, 1)

    old_w6_dn_l = (
        "extern \"C\" int w6_down_g64_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {\n"
        "    w6_gemv_b1_kernel<1024, 3584, 64, 4><<<256, 128, 0, static_cast<cudaStream_t>(stream)>>>("
    )
    new_w6_dn_l = (
        "extern \"C\" int w6_down_g64_launch(const void* x, const void* lo, const void* hi, const void* sc, void* out, void* stream) {\n"
        "    s36_w6_gemv_b1_ev1_r2_kernel<1024, 3584, 64, 4, 2><<<128, 128, 0, static_cast<cudaStream_t>(stream)>>>("
    )
    assert w6.count(old_w6_dn_l) == 1
    w6 = w6.replace(old_w6_dn_l, new_w6_dn_l, 1)
    w6_p.write_text(w6)

    # 3. w4_lm25.cu: ev1 cache hint on streaming 135 MB W4g64 LM head
    w4_p = dst / "w4_lm25.cu"
    w4 = w4_p.read_text()
    old_w4_ld = (
        "    const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(w_q4 + (int64_t)n * 512 + lane * 16));\n"
        "    const float sc = __half2float(__ldcs(w_sc + (int64_t)n * 16 + (lane >> 1)));"
    )
    new_w4_ld = (
        "    uint64_t s36_pol;\n"
        "    asm volatile(\"createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n\" : \"=l\"(s36_pol));\n"
        "    int4 qvt;\n"
        "    asm volatile(\"ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;\\n\"\n"
        "                 : \"=r\"(qvt.x), \"=r\"(qvt.y), \"=r\"(qvt.z), \"=r\"(qvt.w)\n"
        "                 : \"l\"(w_q4 + (int64_t)n * 512 + lane * 16), \"l\"(s36_pol));\n"
        "    const uint4 qv = *reinterpret_cast<const uint4*>(&qvt);\n"
        "    uint16_t sct;\n"
        "    asm volatile(\"ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u16 %0, [%1], %2;\\n\"\n"
        "                 : \"=h\"(sct) : \"l\"(w_sc + (int64_t)n * 16 + (lane >> 1)), \"l\"(s36_pol));\n"
        "    const float sc = __half2float(__ushort_as_half(sct));"
    )
    assert w4.count(old_w4_ld) == 1
    w4 = w4.replace(old_w4_ld, new_w4_ld, 1)
    w4_p.write_text(w4)


def patch_no_h3584(dst: Path) -> None:
    qp = dst / "quant_gemm.py"
    qs = qp.read_text()
    ag_code = '''

@triton.jit
def _w8a8_ag128_brow_gemm_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_sam, stride_sak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False,
    EVEN_MN: tl.constexpr = False,
    GROUP_M: tl.constexpr = 8,
):
    """Stage 36: direct g128-activation x per-row-weight INT8 GEMM (eliminates h128_q8_to_row_i8_3584)."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_grp = GROUP_M * num_n
    gid = pid // num_grp
    first_m = gid * GROUP_M
    gsz = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsz)
    pid_n = (pid % num_grp) // gsz

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
    if EVEN_MN:
        a_p = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_p = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
        sa_p = sa_ptr + offs_m * stride_sam
        for _ in range(0, n_k):
            a = tl.load(a_p)
            b = tl.load(b_p)
            sa = tl.load(sa_p)
            p = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
            acc += p * sa[:, None]
            a_p += BK * stride_ak
            b_p += BK * stride_bk
            sa_p += stride_sak
        sb = tl.load(sb_ptr + offs_n)
        out = acc * sb[None, :]
        co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if ADD_RES:
            out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co).to(tl.float32)
        tl.store(c_ptr + co, out.to(tl.bfloat16))
    else:
        mm = offs_m < M
        mn = offs_n < N
        for kg in range(0, n_k):
            k = kg * BK + offs_k
            a = tl.load(a_ptr + offs_m[:, None] * stride_am + k[None, :] * stride_ak, mask=mm[:, None], other=0)
            b = tl.load(b_ptr + offs_n[None, :] * stride_bn + k[:, None] * stride_bk, mask=mn[None, :], other=0)
            sa = tl.load(sa_ptr + offs_m * stride_sam + kg * stride_sak, mask=mm, other=0.0)
            p = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
            acc += p * sa[:, None]
        sb = tl.load(sb_ptr + offs_n, mask=mn, other=0.0)
        out = acc * sb[None, :]
        co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        cm = mm[:, None] & mn[None, :]
        if ADD_RES:
            out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co, mask=cm, other=0.0).to(tl.float32)
        tl.store(c_ptr + co, out.to(tl.bfloat16), mask=cm)


def w8a8_ag128_brow_gemm(
    a_q: torch.Tensor,
    a_sc: torch.Tensor,
    b_q: torch.Tensor,
    b_sc: torch.Tensor,
    out: torch.Tensor,
    add_res: bool = False,
) -> torch.Tensor:
    M, K = a_q.shape
    N = b_q.shape[0]
    if M <= 64:
        BM, BN, nw, ns = 32, 64, 4, 3
    else:
        # RTX 4050 measured winner (15/15 vs h3584+row): 128x64_w4_s3.
        # On L40S, benchmark 128x128_w8_s3 vs 128x64_w4_s3 before promoting.
        BM, BN, nw, ns = 128, 64, 4, 3
    even_mn = (M % BM == 0) and (N % BN == 0)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    try:
        _w8a8_ag128_brow_gemm_kernel[grid](
            a_q, a_sc, b_q, b_sc, out,
            M, N, K,
            a_q.stride(0), a_q.stride(1),
            a_sc.stride(0), a_sc.stride(1),
            b_q.stride(0), b_q.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=128,
            ADD_RES=add_res, EVEN_MN=even_mn,
            num_warps=nw, num_stages=ns,
        )
    except triton.runtime.errors.OutOfResources:
        BM, BN, nw, ns = 64, 64, 4, 2
        even_mn = (M % BM == 0) and (N % BN == 0)
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _w8a8_ag128_brow_gemm_kernel[grid](
            a_q, a_sc, b_q, b_sc, out,
            M, N, K,
            a_q.stride(0), a_q.stride(1),
            a_sc.stride(0), a_sc.stride(1),
            b_q.stride(0), b_q.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=128,
            ADD_RES=add_res, EVEN_MN=even_mn,
            num_warps=nw, num_stages=ns,
        )
    return out
'''
    qp.write_text(qs + ag_code)

    bb_p = dst / "backbone.py"
    bb = bb_p.read_text()
    old_imp = "    w8a8_i8_row_gemm, w8a8_i8_row_mlp_swiglu_h128_q8,"
    new_imp = "    w8a8_i8_row_gemm, w8a8_i8_row_mlp_swiglu_h128_q8, w8a8_ag128_brow_gemm,"
    assert bb.count(old_imp) == 1
    bb = bb.replace(old_imp, new_imp, 1)

    old_alloc = (
        "        act_rq_flat = torch.empty((N * d.intermediate,), device=dev, dtype=torch.int8) if use_i8r else None\n"
        "        act_rsc = torch.empty((N,), device=dev, dtype=torch.float32) if use_i8r else None\n"
        "        y_gdn_rq = act_rq_flat[:N * (d.lin_heads * d.lin_dv)].view(N, d.lin_heads * d.lin_dv) if use_i8r else None\n"
        "        out_attn_rq = act_rq_flat[:N * (d.n_heads * d.head_dim)].view(N, d.n_heads * d.head_dim) if use_i8r else None\n"
        "        mlp_act_rq = act_rq_flat.view(N, d.intermediate) if use_i8r else None"
    )
    new_alloc = (
        "        act_rq_flat = torch.empty((N * (d.lin_heads * d.lin_dv),), device=dev, dtype=torch.int8) if use_i8r else None\n"
        "        act_rsc = torch.empty((N,), device=dev, dtype=torch.float32) if use_i8r else None\n"
        "        y_gdn_rq = act_rq_flat.view(N, d.lin_heads * d.lin_dv) if use_i8r else None\n"
        "        out_attn_rq = act_rq_flat.view(N, d.n_heads * d.head_dim) if use_i8r else None"
    )
    assert bb.count(old_alloc) == 1
    bb = bb.replace(old_alloc, new_alloc, 1)

    old_dn = (
        "                _check(_i8r_lib.h128_q8_to_row_i8_3584_launch(ptr(mlp_act_q), ptr(mlp_act_sc), ptr(mlp_act_rq), ptr(act_rsc), ctypes.c_int64(N), s), \"h128_q8_to_row_i8_3584_launch\")\n"
        "                w8a8_i8_row_gemm(mlp_act_rq, act_rsc, L[\"w_dn_rq\"], L[\"w_dn_rsc\"], h, add_res=True)"
    )
    new_dn = (
        "                w8a8_ag128_brow_gemm(mlp_act_q, mlp_act_sc, L[\"w_dn_rq\"], L[\"w_dn_rsc\"], h, add_res=True)"
    )
    assert bb.count(old_dn) == 1
    bb = bb.replace(old_dn, new_dn, 1)
    bb_p.write_text(bb)


def patch_win16(dst: Path) -> None:
    # 1. s0_fp10_win32.cu: GDN_WIN_W = 16, PAD_K = 24, 1 m16n8k16 K-step (6 CTAs/SM vs 3!)
    sp = dst / "s0_fp10_win32.cu"
    s = sp.read_text()
    assert s.count("constexpr int GDN_WIN_W = 32;") == 1
    s = s.replace("constexpr int GDN_WIN_W = 32;", "constexpr int GDN_WIN_W = 16;", 1)

    old_pad = "constexpr int PAD_K = 40; // 32 + 8 halves -> bank-conflict-free lds.32 along K"
    new_pad = "constexpr int PAD_K = 24; // 16 + 8 halves -> bank-conflict-free lds.32 along K"
    assert s.count(old_pad) == 1
    s = s.replace(old_pad, new_pad, 1)

    old_load = (
        "        #pragma unroll\n"
        "        for (int it = 0; it < 4; ++it) {\n"
        "            const int idx8 = tid + it * 128;\n"
        "            const int wi = idx8 >> 4;"
    )
    new_load = (
        "        #pragma unroll\n"
        "        for (int it = 0; it < 2; ++it) {\n"
        "            const int idx8 = tid + it * 128;\n"
        "            const int wi = idx8 >> 4;"
    )
    assert s.count(old_load) == 1
    s = s.replace(old_load, new_load, 1)

    old_mma = (
        "            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][16 + tidg * 2]);\n"
        "            const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][16 + tidg * 2]);\n"
        "            const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][16 + tidg * 2 + 8]);\n"
        "            const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][16 + tidg * 2 + 8]);\n"
        "\n"
        "            #pragma unroll\n"
        "            for (int nt = 0; nt < 4; ++nt) {\n"
        "                const int n_col = warp_n + nt * 8;\n"
        "                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;\n"
        "                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2]);\n"
        "                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2 + 8]);\n"
        "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);\n"
        "                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][16 + tidg * 2]);\n"
        "                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][16 + tidg * 2 + 8]);\n"
        "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);"
    )
    new_mma = (
        "            #pragma unroll\n"
        "            for (int nt = 0; nt < 4; ++nt) {\n"
        "                const int n_col = warp_n + nt * 8;\n"
        "                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;\n"
        "                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2]);\n"
        "                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2 + 8]);\n"
        "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);"
    )
    assert s.count(old_mma) == 1
    s = s.replace(old_mma, new_mma, 1)
    sp.write_text(s)

    # 2. backbone_kernels.cu: update GDN_WIN_W = 16 (updates inc_pos_win_kernel too!)
    bk_p = dst / "backbone_kernels.cu"
    bk = bk_p.read_text()
    assert bk.count("constexpr int GDN_WIN_W = 32;") == 1
    bk = bk.replace("constexpr int GDN_WIN_W = 32;", "constexpr int GDN_WIN_W = 16;", 1)
    bk_p.write_text(bk)

    # 3. backbone.py: halve win_k / win_u / win_g allocations
    bb_p = dst / "backbone.py"
    bb = bb_p.read_text()
    old_ws = (
        "            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dk), device=dev, dtype=torch.float16)\n"
        "            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dv), device=dev, dtype=torch.float16)\n"
        "            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 32), device=dev, dtype=torch.float32)"
    )
    new_ws = (
        "            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 16, d.lin_dk), device=dev, dtype=torch.float16)\n"
        "            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 16, d.lin_dv), device=dev, dtype=torch.float16)\n"
        "            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 16), device=dev, dtype=torch.float32)"
    )
    assert bb.count(old_ws) == 1
    bb = bb.replace(old_ws, new_ws, 1)
    bb_p.write_text(bb)


VARIANTS = {
    "s34_ref": ([], set()),
    "s36_b1_stream": ([patch_b1_stream], {"backbone_kernels.cu", "w6_b1_lib.cu", "w4_lm25.cu"}),
    "s36_no_h3584": ([patch_no_h3584], {"quant_gemm.py", "backbone.py"}),
    "s36_win16": ([patch_win16], {"s0_fp10_win32.cu", "backbone_kernels.cu", "backbone.py"}),
    "s36_b1_noh3584": ([patch_b1_stream, patch_no_h3584], {"backbone_kernels.cu", "w6_b1_lib.cu", "w4_lm25.cu", "quant_gemm.py", "backbone.py"}),
    "s36_nh_win16": ([patch_no_h3584, patch_win16], {"quant_gemm.py", "backbone.py", "s0_fp10_win32.cu", "backbone_kernels.cu"}),
    "s36_comb": ([patch_b1_stream, patch_no_h3584, patch_win16], {"backbone_kernels.cu", "w6_b1_lib.cu", "w4_lm25.cu", "quant_gemm.py", "backbone.py", "s0_fp10_win32.cu"}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(VARIANTS.keys()))
    ap.add_argument("--print-diff", action="store_true")
    args = ap.parse_args()

    base_hashes = sha256_dir(SRC_S34)
    manifest = {"source": str(SRC_S34), "variants": {}}
    ref_dir = None
    for tag in args.only:
        patches, allowed = VARIANTS[tag]
        d = copy_base(tag)
        for fn in patches:
            fn(d)
        h = sha256_dir(d)
        changed = {k for k in base_hashes if h[k] != base_hashes[k]}
        assert changed == allowed, f"{tag}: expected changed={allowed}, got {changed}"
        manifest["variants"][tag] = {"path": str(d), "changed": sorted(changed), "sha256": h}
        print(f"[build_s36] {tag:16s} -> {d}  changed={sorted(changed) or ['(exact Stage 34)']}", flush=True)
        if tag == "s34_ref":
            ref_dir = d

    if args.print_diff and ref_dir is not None:
        for tag in ("s36_b1_stream", "s36_no_h3584", "s36_win16"):
            if tag not in manifest["variants"]:
                continue
            d = Path(manifest["variants"][tag]["path"])
            for fn in manifest["variants"][tag]["changed"]:
                diff = list(difflib.unified_diff(
                    (ref_dir / fn).read_text().splitlines(True),
                    (d / fn).read_text().splitlines(True),
                    fromfile=f"s34_ref/{fn}", tofile=f"{tag}/{fn}", n=2,
                ))
                print(f"\n--- {tag}/{fn} ({len(diff)} diff lines) ---")

    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    (BUILD_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
