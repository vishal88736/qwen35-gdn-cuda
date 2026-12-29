import json, gc
from pathlib import Path
import torch
from gdnbench import baseline_slots,load_dims,load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import make_test_set,_compare
d=load_dims()
w=load_weights()
ref=SlotBackbone(w,d,baseline_slots())
m=load_submission("my_submission").backbone(dict(w),d)
tokens=json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
stats={}
def record(key,a,b):
    ok,_,kl,fin=_compare(a,b,d.vocab)
    assert fin
    v=stats.setdefault(key,[0,0,0.])
    v[0]+=len(ok)
    v[1]+=int((~ok).sum())
    v[2]+=float(kl.sum())
def summary():
    return {k:dict(n=n,misses=x,top1=1-x/n,kl=z/n,internal=(1-x/n>=.9854 and z/n<=.00174)) for k,(n,x,z) in stats.items()}
@torch.no_grad()
def test(seed,cfg):
    for bc in make_test_set([tokens],cfg,seed=seed)["batches"]:
        p,c=[torch.tensor(bc[k],device='cuda') for k in ('prompt','continuation')]
        B,T=p.shape
        tag=f"B{B}_{seed}"
        m._release_workspace()
        ref.cache=None
        gc.collect()
        torch.cuda.empty_cache()
        ref.prefill(p,T+c.shape[1])
        m.prefill(p,T+c.shape[1])
        for j,t in enumerate(c.T):
            a=ref.decode(t)
            b=m.decode(t)
            h=torch.nn.functional.linear(m.norm_buf,m.embed)
            for method,res in [('current',b),('bf16_head',h)]:
                record(tag+'/'+method,a,res)
                if B==1:
                    record(tag+f'/T{T}/'+method,a,res)
        print(tag,T,summary()[tag+'/current'],summary()[tag+'/bf16_head'],flush=True)
        Path(__file__).with_suffix('.json').write_text(json.dumps(summary(),indent=2))
test(4201,[(1,t,256) for t in (64,192,384,512)])
for seed in (810,1234,2025,31415):
    test(seed,[(32,256,96)])
print('peak allocated MiB',torch.cuda.max_memory_allocated()/2**20)
import ctypes,statistics,sys
from gdnbench.cuda import ptr,stream
lib=sys.modules[type(m).__module__]._w5_lib
x=torch.zeros_like(m.embed[:1])
def captest():
    logits=torch.full((1,d.vocab),-30.,device='cuda',dtype=x.dtype)
    logits[0,:1024]=1.
    hist=torch.empty((1,256),device='cuda',dtype=torch.int32)
    cnt=torch.empty((1,),device='cuda',dtype=torch.int32)
    chunks=torch.empty((1,32),device='cuda')
    assert lib.rerank_hist_cap_launch(ptr(x),ptr(m.embed),ptr(chunks),ptr(hist),ptr(cnt),ptr(logits),1,d.vocab,ctypes.c_float(12.),512,stream())==0
    return int((logits==0).sum())
print("Synthetic tied 1024 rescored rows",captest())
del ref,w
m._release_workspace()
gc.collect()
torch.cuda.empty_cache()
print('layer counts',len(m.layers),len(m._gdn_layer_ids),len(m._attn_layer_ids))
times={}
for B,T,D in [(1,4096,0),(8,512,0),(8,4096,0),(1,4096,32),(64,1024,32)]:
    ts=[]
    m._release_workspace()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for it in range(4):
        g=torch.Generator(device='cuda').manual_seed(5731+it)
        p=torch.randint(1000,150000,(B,T),generator=g,device='cuda')
        ids=torch.randint(1000,150000,(D,B),generator=g,device='cuda')
        if D: y=m.prefill(p,T+D)
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        torch.cuda.synchronize()
        a.record()
        if D:
            for tok in ids.unbind(): y=m.decode(tok)
        else: y=m.prefill(p,T)
        b.record()
        b.synchronize()
        assert y.shape==(B,d.vocab) and torch.isfinite(y).all()
        if it: ts.append(a.elapsed_time(b))
    times[f'{B}x{T}x{D}']=dict(ms=ts,median=statistics.median(ts),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    print(B,T,D,times[f'{B}x{T}x{D}'])
    Path(__file__).with_name('shapes.json').write_text(json.dumps(times,indent=2))

