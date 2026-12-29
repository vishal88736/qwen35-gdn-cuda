"""Generate a trial from the fitted window and the earlier local row projection."""
from pathlib import Path
import shutil
d=Path("experiments/.build")
dest=d/"rows20"
dest.mkdir(exist_ok=True)
for f in (d/"stage20/my_submission").iterdir():
    if f.suffix in ('.py','.cu'):shutil.copyfile(f,dest/f.name)
prev=Path('../scratch_stage18/shared_fp8')
p=dest/'backbone_kernels.cu'
s=p.read_text()
old=(prev/p.name).read_text()
i=old.index("    // Mode 2 shares")
j=old.index("    const float sc =",i)
at=s.index("    const float sc =",s.index("    amax = halfwarp_max(amax);",s.index("void rmsnorm_1024_q8_g128_kernel")))
p.write_text(s[:at]+old[i:j]+s[at:])
p=dest/'backbone.py'
s=p.read_text()
i=s.index('def _rotate_and_quantize_i8')
s=s[:i]+'''def _prefill_row(w,h128):
    x = (w.float().view(-1,128) @ h128).view_as(w)
    scale = _refine_scale(x,127)[:,None].contiguous()
    return (x/scale).round_().clamp_(-127,127).to(torch.int8), scale


'''+s[i:]
for tag in ['qkvz','qkv']:
    line=f'                del w_{tag}_bf'
    s=s.replace(line,f'                L["row_q"], L["row_s"] = _prefill_row(w_{tag}_bf,h128)\n'+line)
    line=f'w8a8_g128_gemm(norm_q, norm_sc, L["w_{tag}_q"], L["w_{tag}_sc"],'
    s=s.replace(line,f'w8a8_g128_gemm(norm_q, norm_sc, L["row_q"] if self.row_proj else L["w_{tag}_q"], L["row_s"] if self.row_proj else L["w_{tag}_sc"],')
s=s.replace('class Backbone:', 'class Backbone:\n    row_mlp = True\n    row_proj = True')
s=s.replace('            del w_gu_bf','            gu_row, gu_scale = _prefill_row(w_gu_bf,h128)\n            del w_gu_bf').replace('            self.layers.append(L)','            L["gu_row"] = (*gu_row.chunk(2), *gu_scale.chunk(2))\n            self.layers.append(L)')
for phrase,mode in [('ptr(norm_bf) if l0_is_gdn','row_proj'),('ptr(norm_bf) if next_is_gdn','row_proj'),('ptr(L["post_norm_p1"]), ptr(norm_q)','row_mlp')]:
    i=s.index(phrase)
    s=s[:i]+s[i:].replace('ctypes.c_int(1), s',f'ctypes.c_int(2 if self.{mode} else 1), s',1)
s=s.replace('''            w8a8_g128_mlp_swiglu_h128_q8(
                norm_q, norm_sc, L["wg_q"], L["wg_sc_prefill"], L["wu_q"], L["wu_sc_prefill"],''','''            if self.row_mlp:
                g,u,gs,us = L["gu_row"]
            else:
                g,u,gs,us = L["wg_q"], L["wu_q"], L["wg_sc_prefill"], L["wu_sc_prefill"]
            w8a8_g128_mlp_swiglu_h128_q8(
                norm_q, norm_sc, g, gs, u, us,''')
p.write_text(s)
p=dest/'quant_gemm.py'
s=(prev/p.name).read_text()
i=s.index('def _w8a8_g128_mlp')
s=s[:i]+s[i:].replace('    ADD_RES: tl.constexpr = False,','    ROW: tl.constexpr = False,',1)
i=s.index('    acc_g = tl.zeros')
j=s.index('    val = acc_g',i)
s=s[:i]+'''    if ROW:
        ig = tl.zeros((BM, BN), dtype=tl.int32)
        iu = tl.zeros((BM, BN), dtype=tl.int32)
        for kg in range(0, K // BK):
            k = kg * BK + offs_k
            a = tl.load(a_ptr + offs_m[:,None]*stride_am + k[None,:],mask=mask_m[:,None],other=0)
            w = offs_n[None,:]*stride_wn + k[:,None]
            bg = tl.load(wg_ptr+w,mask=mask_n[None,:],other=0)
            bu = tl.load(wu_ptr+w,mask=mask_n[None,:],other=0)
            ig = tl.dot(a,bg,acc=ig,out_dtype=tl.int32)
            iu = tl.dot(a,bu,acc=iu,out_dtype=tl.int32)
        sa = tl.load(sa_ptr+offs_m*stride_sam,mask=mask_m,other=0.)
        sg = tl.load(sg_ptr+offs_n,mask=mask_n,other=0.)
        su = tl.load(su_ptr+offs_n,mask=mask_n,other=0.)
        acc_g = ig.to(tl.float32) * (sa[:,None]*sg[None,:])
        acc_u = iu.to(tl.float32) * (sa[:,None]*su[None,:])
    else:
'''+''.join('    '+line if line.strip() else line for line in s[i:j].splitlines(True))+s[j:]
i=s.index('def w8a8_g128_mlp')
s=s[:i]+s[i:].replace('BM=BM, BN=BN, BK=128,','BM=BM, BN=BN, BK=128, ROW=wg_sc.shape[1]==1,',1)
p.write_text(s)
