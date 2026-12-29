"""Replay identical token windows through both scale layouts, swapping the scale views only."""
import sys,json,statistics,torch
from pathlib import Path
from gdnbench import load_dims,load_submission
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import load_test_set
sub=load_submission('my_submission')
model=sub.backbone(load_weights(),load_dims())
entries=[(layer,k,layer[k],layer[k.removesuffix('_prefill')]) for layer in model.layers for k in layer if k.endswith('_prefill')]
assert len(entries)==96
def select(i):
    for layer,k,new,old in entries:layer[k]=new if i else old
report={}
for B,T in [(1,4096),(8,512),(8,4096)]:
    times=[[],[]]
    for rep in range(10):
        prompt=torch.randint(0,150000,(B,T),device='cuda',generator=torch.Generator(device='cuda').manual_seed(342+rep))
        ref=None
        for i in [rep%2,1-rep%2]:
            select(i)
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            a.record()
            logits=model.prefill(prompt,T)
            b.record();b.synchronize()
            if rep>1:times[i].append(a.elapsed_time(b))
            if ref is None:ref=logits.clone()
            else:assert torch.equal(ref,logits)
    print(B,T,[statistics.median(v) for v in times])
    report[f'{B}x{T}']=dict(base=times[0],transposed=times[1],logits_exact=True)
    model._release_workspace()
    torch.cuda.empty_cache()
Path('experiments/results/layout.json').write_text(json.dumps(report,indent=2))
