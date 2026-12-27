"""CUDA-event medians, alternating order, identical prompts, 32-step decode intervals."""
import gc,json,statistics as st,sys
from pathlib import Path
import torch
from gdnbench import load_dims,load_submission
from gdnbench.weights import load_weights
root=Path("experiments/.build/s32")
label=sys.argv[1]
out=Path("experiments/results/stage32")/(label+"_pairs.json")
weights=load_weights()
def load(tag):
    path=(root/tag).resolve()
    model=load_submission(str(path)).backbone(dict(weights),load_dims())
    for key,mod in list(sys.modules.items()):
        f=getattr(mod,'__file__',None)
        if f and Path(f).resolve().is_relative_to(path): del sys.modules[key]
    return model
a,b=load("base"),load(label)
del weights
# Alias only byte-identical read-only weights to fit the pair in 6 GB.
def share(x,y):
    if isinstance(x,torch.Tensor) and isinstance(y,torch.Tensor) and x.dtype==y.dtype and x.stride()==y.stride() and torch.equal(x,y):
        return x
    if isinstance(x,tuple) and isinstance(y,tuple) and len(x)==len(y):
        return tuple(share(l,r) for l,r in zip(x,y))
    return y
for x,y in zip(a.layers,b.layers):
    for k in x.keys() & y.keys(): y[k]=share(x[k],y[k])
for k in ("lm_q","lm_sc","lm_w5_lo4","lm_w5_hi1","lm_w5_sc","embed"):
    if hasattr(b,k): setattr(b,k,share(getattr(a,k),getattr(b,k)))
gc.collect()
torch.cuda.empty_cache()
report={}
for B,T,D in [(1,4096,32),(64,1024,32),(1,4096,0),(8,512,0),(8,4096,0)]:
    name=f"{B}x{T}x{D}"
    if len(sys.argv)>2 and name not in sys.argv[2:]: continue
    ts=[[],[]]
    for i in range(5):
        g=torch.Generator(device="cuda").manual_seed(11382+i)
        p=torch.randint(1000,150000,(B,T),device="cuda",generator=g)
        ids=torch.randint(1000,150000,(D,B),device="cuda",generator=g).unbind()
        for k in [i%2,1-i%2]:
            m=(a,b)[k]
            if D:
                m.prefill(p,T+D)
                for t in ids[:2]: m.decode(t)
                m.prefill(p,T+D)
            t0,t1=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            t0.record()
            if D:
                for t in ids: y=m.decode(t)
            else: y=m.prefill(p,T)
            t1.record()
            t1.synchronize()
            if i: ts[k].append(t0.elapsed_time(t1))
            assert torch.isfinite(y).all()
            m._release_workspace()
            del y
    med=list(map(st.median,ts))
    report[name]=dict(times=ts,med=med,mad=[st.median(abs(x-v) for x in r) for v,r in zip(med,ts)],wins=sum(y<x for x,y in zip(*ts)))
    print(name,med,report[name]["wins"],flush=True)
    out.write_text(json.dumps(report,indent=2))
    torch.cuda.empty_cache()

