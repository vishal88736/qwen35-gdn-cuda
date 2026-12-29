"""Construct isolated W6 projection variants on top of fitted W8 with FP16 state."""
from pathlib import Path
import shutil
d=Path('experiments/.build/six21')
d.mkdir(exist_ok=True)
for f in Path('experiments/.build/stage20/my_submission').iterdir():
    if f.suffix in ('.cu','.py'):shutil.copyfile(f,d/f.name)
p=d/'backbone.py'
s=p.read_text().replace('class Backbone:', '''class Backbone:
    six_gu = False
    six_qkv = False
    six_margin = 2.5''')
s=s.replace('lm_margin = 2.5','lm_margin = self.six_margin')
s=s.replace('            del w_gu_bf','            gu6 = _rotate_and_quantize_w6_g128_split(w_gu_bf,h128)\n            del w_gu_bf').replace('            self.layers.append(L)','            L["gu6"] = gu6\n            self.layers.append(L)')
for tag in ('qkv','qkvz'):
    s=s.replace(f'                del w_{tag}_bf',f'                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_{tag}_bf,h128)\n                del w_{tag}_bf')
s=s.replace('s_h = (wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 31.0).half()', 's_h = _refine_scale(wg, 31).unsqueeze(-1).half()')
s=s.replace('clamp(-31.0, 31.0)','clamp(-31.0, 32.0)')
s=s.replace('                elif B <= 4:\n                    _check(\n                        _bk_lib.w8g128_qkvz','''                elif B == 1 and self.six_qkv:
                    lo,hi,sc = L["proj6"]
                    _check(_bk_lib.w6a16_g128_lm_gemv_launch(ptr(norm_buf),ptr(lo),ptr(hi),ptr(sc),ptr(self.gdn_packed),1,_GDN_QKVZ_STRIDE,s),"qkvz6")
                    torch.mm(norm_buf,L["w_ba_t"],out=self.ba_buf)
                elif B <= 4:
                    _check(
                        _bk_lib.w8g128_qkvz''')
s=s.replace('                else:\n                    self._decode_lin(norm_buf, L["w_qkv_q"]','''                elif B == 1 and self.six_qkv:
                    lo,hi,sc = L["proj6"]
                    _check(_bk_lib.w6a16_g128_lm_gemv_launch(ptr(norm_buf),ptr(lo),ptr(hi),ptr(sc),ptr(self.attn_packed),1,_ATTN_QKV_STRIDE,s),"qkv6")
                else:
                    self._decode_lin(norm_buf, L["w_qkv_q"]''')
line=next(t for t in s.splitlines() if 'self._decode_lin(norm_buf, L["w_gu_q"]' in t)
s=s.replace(line,'''                if B == 1 and self.six_gu:
                    lo,hi,sc = L["gu6"]
                    _check(_bk_lib.w6a16_g128_lm_gemv_launch(ptr(norm_buf),ptr(lo),ptr(hi),ptr(sc),ptr(self.mlp_gu),1,2*d.intermediate,s),"gate_up6")
                else:
    '''+line)
p.write_text(s)
