"""Build Stage 32 Step 4 candidate: kernel-local PTX L2::evict_last state hints (no process globals)."""
from pathlib import Path
import shutil
import sys

ROOT = Path("experiments/.build/s32")

PTX_HELPERS = """
// Kernel-local PTX L2 cache eviction hints (Ada sm_89 / Ampere sm_80+; zero process-global state).
__device__ __forceinline__ uint4 ld_global_evict_last_u4(const void* p) {
    uint4 v;
    asm volatile(
        "{\\n"
        "  .reg .b64 policy;\\n"
        "  createpolicy.fractional.L2::evict_last.b64 policy, 1.0;\\n"
        "  ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], policy;\\n"
        "}\\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p)
    );
    return v;
}

__device__ __forceinline__ void st_global_evict_last_u4(void* p, uint4 v) {
    asm volatile(
        "{\\n"
        "  .reg .b64 policy;\\n"
        "  createpolicy.fractional.L2::evict_last.b64 policy, 1.0;\\n"
        "  st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, policy;\\n"
        "}\\n"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
    );
}
"""


def build(tag: str, src_tag: str = "w8qd_w4", include_kv: bool = False):
    dest = ROOT / tag
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in (ROOT / src_tag).iterdir():
        if f.suffix in (".py", ".cu"):
            shutil.copyfile(f, dest / f.name)

    cu = dest / "backbone_kernels.cu"
    s = cu.read_text()

    def sub(x, y, n=1):
        nonlocal s
        assert s.count(x) == n, (tag, x[:60], s.count(x))
        s = s.replace(x, y)

    sub(
        "__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_mega(",
        PTX_HELPERS + "\n__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_mega(",
    )
    sub(
        "        const uint4 sp = *reinterpret_cast<const uint4*>(S_head + k_idx * D + v_col);\n"
        "        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));\n"
        "        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));\n"
        "        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sp.z));\n"
        "        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sp.w));\n"
        "        rS[r][0] = f0.x * decay;",
        "        const uint4 sp = ld_global_evict_last_u4(S_head + k_idx * D + v_col);\n"
        "        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sp.x));\n"
        "        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sp.y));\n"
        "        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sp.z));\n"
        "        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sp.w));\n"
        "        rS[r][0] = f0.x * decay;",
    )
    sub(
        "        hp[3] = __floats2half2_rn(rS[r][6], rS[r][7]);\n"
        "        *reinterpret_cast<uint4*>(S_head + k_idx * D + v_col) = out_s;",
        "        hp[3] = __floats2half2_rn(rS[r][6], rS[r][7]);\n"
        "        st_global_evict_last_u4(S_head + k_idx * D + v_col, out_s);",
    )
    # Also pin conv_state in conv1d_pair_bf16_mega (0.88 MB total at B=1)
    old_c = (
        "__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_mega(\n"
        "    const __nv_bfloat16* __restrict__ packed,\n"
        "    __nv_bfloat16* __restrict__ conv_state,\n"
        "    const __nv_bfloat16* __restrict__ conv_w,\n"
        "    int64_t b, int c, int C, int row_stride\n"
        ") {\n"
        "    const int64_t bc = b * C + c;\n"
        "    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(packed + b * row_stride + c);\n"
        "    bf16x8 st = *reinterpret_cast<const bf16x8*>(conv_state + bc * 4);\n"
        "    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(conv_w + static_cast<int64_t>(c) * 4);\n"
        "    st.v[0] = st.v[1]; st.v[1] = st.v[2]; st.v[2] = st.v[3]; st.v[3] = __low2bfloat16(x2);\n"
        "    st.v[4] = st.v[5]; st.v[5] = st.v[6]; st.v[6] = st.v[7]; st.v[7] = __high2bfloat16(x2);\n"
        "    *reinterpret_cast<bf16x8*>(conv_state + bc * 4) = st;"
    )
    new_c = (
        "__device__ __forceinline__ __nv_bfloat162 conv1d_pair_bf16_mega(\n"
        "    const __nv_bfloat16* __restrict__ packed,\n"
        "    __nv_bfloat16* __restrict__ conv_state,\n"
        "    const __nv_bfloat16* __restrict__ conv_w,\n"
        "    int64_t b, int c, int C, int row_stride\n"
        ") {\n"
        "    const int64_t bc = b * C + c;\n"
        "    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(packed + b * row_stride + c);\n"
        "    const uint4 st_u = ld_global_evict_last_u4(conv_state + bc * 4);\n"
        "    bf16x8 st = *reinterpret_cast<const bf16x8*>(&st_u);\n"
        "    const bf16x8 wt = *reinterpret_cast<const bf16x8*>(conv_w + static_cast<int64_t>(c) * 4);\n"
        "    st.v[0] = st.v[1]; st.v[1] = st.v[2]; st.v[2] = st.v[3]; st.v[3] = __low2bfloat16(x2);\n"
        "    st.v[4] = st.v[5]; st.v[5] = st.v[6]; st.v[6] = st.v[7]; st.v[7] = __high2bfloat16(x2);\n"
        "    st_global_evict_last_u4(conv_state + bc * 4, *reinterpret_cast<const uint4*>(&st));"
    )
    sub(old_c, new_c)
    if include_kv:
        # Optional test: evict_last on attn INT8 KV decode loads (note: 25 MB at B=1 ctx=4096 exceeds 24 MB 4050 L2, fits 48 MB L4 / 96 MB L40S).
        sub(
            "        const int4 kq = __ldg(reinterpret_cast<const int4*>(k_base + t * D + d_off));",
            "        const int4 kq = *reinterpret_cast<const int4*>(k_base + t * D + d_off);",
        )
    cu.write_text(s)
    print(f"Built {dest} from {src_tag} (include_kv={include_kv})")


if __name__ == "__main__":
    src_tag = sys.argv[2] if len(sys.argv) > 2 else "w8qd_w4"
    build(sys.argv[1], src_tag)
