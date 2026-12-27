import sys,json,statistics,random
from pathlib import Path
import torch
from gdnbench import load_submission,load_dims
from gdnbench.weights import load_weights
from gdnbench.cuda import load_cuda
D=Path('experiments')
sub=load_submission('my_submission')
bb=sys.modules['backbone']
orig=load_cuda([str(D/'.build/frozen.cu')],name='frozen')
new=bb._bk_lib
# Each capture calls the same real model, changing only the batch threshold, margin and kernel.
torch.manual_seed(339)
m=sub.backbone(load_weights(),load_dims())
src=Path('my_submission/backbone.py').read_text()
ns=vars(bb).copy()
exec(src[src.index('class Backbone:'):].replace('B >= 32','B >= self.threshold').replace('lm_margin = 5.5','lm_margin = self.margin'),ns)
m.__class__=ns['Backbone']
report={}
def trial(B,T):
    pr=torch.randint(1000,150000,(B,T),device='cuda')
    ids=torch.randint(1000,150000,(32,B),device='cuda').unbind()
    names=['original','warp','oldwide','newwide'] if B==1 else ['original','newwide']
    samples={k:[] for k in names}
    refs={}
    for r in range(8):
        if r%2==0:random.Random(100+r).shuffle(names)
        else:names.reverse()
        for k in names:
            m._release_workspace()
            ns['_bk_lib']=orig if k in ('original','oldwide') else new
            m.threshold=32 if k=='newwide' else 64
            m.margin=5.5 if k.endswith('wide') else 2.5
            m.prefill(pr,T+32);m.decode(ids[0]);m.decode(ids[1])
            m.prefill(pr,T+32)
            if r==0 and B==1:
                ys=torch.stack([m.decode(x).clone() for x in ids])
                if m.margin in refs:
                    ref=refs[m.margin]
                    print(k,m.margin,"different",int((ys!=ref).sum()),"max_abs",float((ys-ref).abs().max()),"top1 changes",int((ys.argmax(-1)!=ref.argmax(-1)).sum()))
                    assert torch.isfinite(ys).all()
                else:refs[m.margin]=ys
                m.prefill(pr,T+32)
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            a.record()
            for x in ids:m.decode(x)
            b.record();b.synchronize()
            samples[k].append(a.elapsed_time(b))
    print(B,T,{k:statistics.median(v) for k,v in samples.items()})
    report[str((B,T))]=samples
    (D/'results/rerank.json').write_text(json.dumps(report,indent=2))
with torch.no_grad():
    trial(1,4096)
    trial(1,512)
    trial(32,256)
