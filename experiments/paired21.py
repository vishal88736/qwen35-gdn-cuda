"""Compare two complete submissions on identical fresh prompts in alternating order."""
import sys, json, torch, statistics, gc
from pathlib import Path
from gdnbench import load_submission,load_dims
from gdnbench.weights import load_weights

def load(path,weights):
    before=set(sys.modules)
    sub=load_submission(str(path))
    model=sub.backbone(dict(weights),load_dims())
    for name in set(sys.modules)-before:
        f=getattr(sys.modules[name],'__file__',None)
        if f and Path(f).resolve().is_relative_to(path.resolve()):
            del sys.modules[name]
    return model

weights=load_weights()
models=[load(Path(sys.argv[1]),weights),load(Path(sys.argv[2]),weights)]
del weights
gc.collect()
torch.cuda.empty_cache()
report={}
with torch.no_grad():
    for b,t,steps in [(1,4096,0),(8,512,0),(1,512,32),(1,4096,32),(2,512,32),(32,256,32),(8,4096,0)]:
        order=[0,1]
        times=[[],[]]
        for i in range(8):
            g=torch.Generator(device='cuda').manual_seed(342+i)
            prompt=torch.randint(1000,150000,(b,t),generator=g,device='cuda')
            ids=torch.randint(1000,150000,(steps,b),generator=g,device='cuda').unbind()
            for k in order:
                m=models[k]
                if steps:
                    m.prefill(prompt,t+steps)
                    if i==0:
                        m.decode(ids[0]);m.decode(ids[1])
                        m.prefill(prompt,t+steps)
                a,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                a.record()
                if steps:
                    for tok in ids:y=m.decode(tok)
                else:y=m.prefill(prompt,t)
                e.record()
                e.synchronize()
                if i>=2:times[k].append(a.elapsed_time(e))
                assert torch.isfinite(y).all()
                del y
            order.reverse()
        label=f'{b}x{t}x{steps}'
        report[label]=dict(base=times[0],candidate=times[1])
        print(label,*map(statistics.median,times))
        Path('experiments/results/'+sys.argv[3]+'.json').write_text(json.dumps(report,indent=2))
        for m in models:m._release_workspace()
        torch.cuda.empty_cache()
