"""Combine a fixed high-precision prefix with row-projection prefill and W6 decode."""
from pathlib import Path
import shutil,sys,subprocess
root=Path('experiments/.build')
d=root/sys.argv[1]
first=int(sys.argv[2])
margin=float(sys.argv[3])
assert 0 < first <= 24
d.mkdir(exist_ok=True)
for f in (root/'mixed21').iterdir():
    if f.suffix in ('.cu','.py'):shutil.copyfile(f,d/f.name)
p=d/'backbone.py'
s=p.read_text()
s=s.replace('    row_mlp = True\n    first_row = 12\n    row_proj = True',f'    # Early blocks retain group-128 prefill. Later blocks accumulate full rows in INT32.\n    first_row = {first}')
s=s.replace('self.row_proj and ', '').replace('self.row_mlp and ', '')
s=s.replace('            gu_row, gu_scale = _prefill_row(w_gu_bf,h128)','            if i >= self.first_row:\n                gu_row, gu_scale = _prefill_row(w_gu_bf, h128)')
s=s.replace('            L["gu_row"] =','            if i >= self.first_row:\n                L["gu_row"] =')
for tag in ('qkv','qkvz'):
    line=f'                L["row_q"], L["row_s"] = _prefill_row(w_{tag}_bf,h128)'
    s=s.replace(line, f'''                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_{tag}_bf, h128)
                if i >= self.first_row:
                    L["row_q"], L["row_s"] = _prefill_row(w_{tag}_bf, h128)''')
s=s.replace('s_h = (wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 31.0).half()', 's_h = _refine_scale(wg, 31).unsqueeze(-1).half()')
s=s.replace('clamp(-31.0, 31.0)','clamp(-31.0, 32.0)').replace('lm_margin = 2.5',f'lm_margin = {margin}')
s=s.replace('    "w6a16_g128_lm_gemv_launch",\n    "gdn_mega','    "w6a16_g128_lm_gemv_launch",\n    "w6_qkvz_ba_launch",\n    "gdn_mega')
s=s.replace('                elif B <= 4:\n                    _check(\n                        _bk_lib.w8g128_qkvz','''                elif B == 1:
                    lo, hi, sc = L["proj6"]
                    _check(
                        _bk_lib.w6_qkvz_ba_launch(
                            ptr(norm_buf), ptr(lo), ptr(hi), ptr(sc), ptr(L["w_ba"]),
                            ptr(self.gdn_packed), ptr(self.ba_buf), s,
                        ),
                        "w6_qkvz_ba_launch",
                    )
                elif B <= 4:
                    _check(
                        _bk_lib.w8g128_qkvz''')
s=s.replace('                else:\n                    self._decode_lin(norm_buf, L["w_qkv_q"]','''                elif B == 1:
                    lo, hi, sc = L["proj6"]
                    _check(
                        _bk_lib.w6a16_g128_lm_gemv_launch(
                            ptr(norm_buf), ptr(lo), ptr(hi), ptr(sc), ptr(self.attn_packed),
                            ctypes.c_int(B), ctypes.c_int(_ATTN_QKV_STRIDE), s,
                        ),
                        "w6a16_g128_lm_gemv_launch",
                    )
                else:
                    self._decode_lin(norm_buf, L["w_qkv_q"]''')
p.write_text(s)
p=d/'backbone_kernels.cu'
s=p.read_text()
i=s.index('template <int BM, int WARPS_PER_BLK>\n__global__ void w6a16')
j=s.index('    const int b0 =',i)
x=s[i:j].replace('int WARPS_PER_BLK>', 'int WARPS_PER_BLK, bool FUSE_BA = false>').replace('    int V\n','''    int V,
    const __nv_bfloat16* w_ba = nullptr,
    __nv_bfloat16* out_ba = nullptr
''')
x=x.replace('    if (n >= V) return;', '''    // The final eight CTAs compute the 32 unquantized scalar gate rows.
    if constexpr (FUSE_BA) {
        if (n >= V) {
            const int gate = n - V;
            float sum = 0.0f;
            #pragma unroll
            for (int k = lane * 8; k < 1024; k += 256) {
                const bf16x8 w = *reinterpret_cast<const bf16x8*>(w_ba + gate * 1024 + k);
                const bf16x8 x = *reinterpret_cast<const bf16x8*>(x_rot + k);
                const auto* wp = reinterpret_cast<const __nv_bfloat162*>(w.v);
                const auto* xp = reinterpret_cast<const __nv_bfloat162*>(x.v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(wp[j]);
                    const float2 xf = __bfloat1622float2(xp[j]);
                    sum = fmaf(wf.x, xf.x, sum);
                    sum = fmaf(wf.y, xf.y, sum);
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) out_ba[gate] = __float2bfloat16_rn(sum);
            return;
        }
    }
    if (n >= V) return;''')
s=s[:i]+x+s[j:]
i=s.index('extern "C" int w6a16_g128_lm_gemv_launch')
s=s[:i]+'''extern "C" int w6_qkvz_ba_launch(
    const void* x, const void* lo, const void* hi, const void* sc, const void* ba,
    void* out, void* gates, void* stream
) {
    constexpr int rows = 8192;
    w6a16_g128_lm_gemv_kernel<1, 4, true>
        <<<(rows + 32) / 4, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(lo),
            static_cast<const uint8_t*>(hi), static_cast<const __half*>(sc),
            static_cast<__nv_bfloat16*>(out), 1, rows,
            static_cast<const __nv_bfloat16*>(ba), static_cast<__nv_bfloat16*>(gates));
    return static_cast<int>(cudaGetLastError());
}

'''+s[i:]
p.write_text(s)
patch=Path('experiments/warp.patch').read_text()
subprocess.run(['git','apply','--unidiff-zero','-p2','--directory='+str(d)],input=patch[patch.index('diff --git i/my_submission/backbone_kernels.cu'):],text=True,check=True)
