"""Emit a logical-traffic model, not profiler counters. Quantized matrix storage read once."""
import json
from pathlib import Path

D = Path("experiments/results")
d = json.loads((D/"frozen_profile.json").read_text())
h, v, m = 1024, d['dims']['vocab'], 3584
body = 24*(3*m*h + 2048*h) + 18*8192*h + 6*5120*h
assert body % 128 == 0
lm = v*h
# One step, complete group-128 scales. LM scales are half only on W6.
def ledger(b,t):
    ns=min(8 if b>=32 else 32,(20*24+2*b-1)//(2*b))
    window=b>=64
    q8=window
    # Most recent token included. Exclude rereads of tail fragments by individual warps.
    kv=6*b*(t+1)*2*2*256
    s0=18*b*16*128*128*2
    # Average of 0..31 prior entries, two 128-element FP16 vectors plus one FP32 decay per entry.
    win=18*b*16*(2*128*2+4) if window else 0
    logits=b*v*2
    read=dict(body=body,body_scales=body//32,ba=18*32*h*2,
              head=lm*3//4 if b<=2 else lm,head_scales=lm//64 if b<=2 else lm//32,
              embed=b*h*2,norm=(49*1024+6*2*256+18*128)*4,
              conv_weights=18*6144*4*2,conv_state=18*b*6144*4*2,decay_params=18*16*2*4,
              recurrent=s0,window_prior=win*15.5,flush_min=s0//32 if window else 0,
              window_flush_min=win,kv=kv,kv_scales=kv//32,
              partial_gqa=6*b*8*ns*257*4,logit_scan=logits*(1 if b>=8 else 2))
    write=dict(conv_state=18*b*6144*4*2,recurrent=s0//32 if window else s0,window_new=win,
               kv=6*b*1024,kv_scales=6*b*32,partial_gqa=read['partial_gqa'],logits=logits)
    # Logical producer -> consumer intermediates (once in each direction).
    links=dict(qkvz=18*8192*b*2,ba=18*32*b*2,qkv=6*5120*b*2,
               mlp_gate_up=0 if q8 else 24*7168*b*2,
               mlp_act=24*3584*b*(1+4/128 if q8 else 2),
               projected_residuals=48*h*b*2,
               gdn_y=18*2048*b*(1+4/128 if q8 else 2),attn_y=6*2048*b*2,
               residual_updates=48*h*b*2,
               normalized=49*h*b*(1+4/128 if q8 else 2),
               extra_rotated=18*h*b*2 if q8 else 0)
    total=sum(read.values())+sum(write.values())+2*sum(links.values())
    return dict(read=read,write=write,links_each_direction=links,logical_bytes=total,
                lm_candidate_additional_bytes_per_exact_row=2050,
                ideal_stream_ms={'4050':total/192e6,'L4':total/300e6},
                dense_ops_per_byte=2*b*(body+lm)/total)
out=dict(body_weights=body,lm_weights=lm,duplicate_prefill_scales=24*(3*m*h+2048*h)//32,
         decode={f'{b}x{t}':ledger(b,t) for b,t in [(1,512),(1,4096),(32,256),(64,1024)]},slots={})
for name,row in d['slots'].items():
    if row['logical_bytes']:
        out['slots'][name]=dict(logical_GBs=row['logical_bytes']/row['median']/1e6)
for name,row in d['scenarios'].items():
    eager=row['eager']
    out[name]={}
    for op,ms in eager['ms'].items():
        frac=ms/eager['wall']
        out[name][op]=dict(share=frac,if_twice_as_fast=1/(1-frac/2))
(D/'roofline.json').write_text(json.dumps(out,indent=2))
for key,r in out['decode'].items():print(key,r['logical_bytes'],r['dense_ops_per_byte'])
print(body,lm,out['duplicate_prefill_scales'])
