import json,torch,statistics,random
from gdnbench import load_submission,load_dims
from gdnbench.weights import load_weights
from pathlib import Path
m=load_submission('experiments/.build/rows20').backbone(load_weights(),load_dims())
res={}
order=['group','mlp','proj','both']
rng=random.Random(400)
for b,t in [(1,4096),(8,512),(8,4096)]:
    r={k:[] for k in order}
    for i in range(8):
        g=torch.Generator(device='cuda').manual_seed(456+i)
        x=torch.randint(0,150000,(b,t),device='cuda',generator=g)
        if i%2==0:rng.shuffle(order)
        else:order.reverse()
        for k in order:
            m.row_mlp=k in ('mlp','both')
            m.row_proj=k in ('proj','both')
            a,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            a.record()
            y=m.prefill(x,t)
            e.record()
            e.synchronize()
            assert torch.isfinite(y).all()
            if i>=2:r[k].append(a.elapsed_time(e))
    res[f'{b}x{t}']=r
    print(b,t,{k:statistics.median(v) for k,v in r.items()})
    Path('experiments/results/rowtime20.json').write_text(json.dumps(res,indent=2))
    m._release_workspace()
    torch.cuda.empty_cache()
