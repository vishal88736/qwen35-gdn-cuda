"""Compare precision policies against the same held CPU references, including 3 window flushes."""
from pathlib import Path
import sys,json,torch,gc
from gdnbench import load_dims,load_submission,baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import load_test_set,_compare,make_test_set
path=Path(sys.argv[1])
sub=load_submission(str(path))
bb=sys.modules['backbone']
dims=load_dims()
weights=load_weights()
base=SlotBackbone(weights,dims,baseline_slots())
tests=load_test_set()
tokens=json.load(open('data/eval_tokens.json'))['token_ids']
stress=make_test_set([tokens],[(32,256,96)],seed=810)['batches'][0]
pr,ids=[torch.tensor(stress[k],device='cuda') for k in ('prompt','continuation')]
tests=list(tests)+[(pr,ids)]
refs=[]
for i,(pr,ids) in enumerate(tests):
    steps=ids.T if i==len(tests)-1 else ids.T[:-1]
    refs.append([base.prefill(pr,pr.size(1)+ids.size(1)).cpu()]+[base.decode(t).cpu() for t in steps])
    base.cache=None
del base
gc.collect()
torch.cuda.empty_cache()
print('references ready')
m=sub.backbone(dict(weights),dims)
del weights
torch.cuda.empty_cache()
src=(path/'backbone.py').read_text()
src=src[src.index('class Backbone:'):].replace('elif B <= 2:', 'elif B <= self.max6:').replace('lm_margin = 1.0','lm_margin = self.margin if B < 64 else 1.0')
ns=vars(bb).copy()
exec(src,ns)
m.__class__=ns['Backbone']
report={}
policies = [(False,False,1.,2),(False,False,1.,1),(False,False,1.5,1)]
if sys.argv[2]=='rows20':
    policies = [(True,False,1.,2),(False,True,1.,2),(True,True,1.,2)]
for mlp,proj,margin,max6 in policies:
    m._release_workspace()
    m.row_mlp, m.row_proj = mlp,proj
    m.max6,m.margin=max6,margin
    rows=[]
    for i,((pr,ids),ref) in enumerate(zip(tests,refs)):
        long=i==len(tests)-1
        if rows and long and margin==1. and max6==1:
            rows.append(report['1.0-2']['rows'][-1])
            continue
        v=[]
        for j,r in enumerate(ref):
            y=m.prefill(pr,pr.size(1)+ids.size(1)) if j==0 else m.decode(ids[:,j-1])
            if not j and long:continue
            ok,_,kl,finite=_compare(r.cuda(),y,dims.vocab)
            assert finite
            v.append((int((~ok).sum()),float(kl.sum())))
        rows.append([ids.numel(),sum(e[0] for e in v),sum(e[1] for e in v)])
    def metrics(rs):
        n,miss,k=[sum(x) for x in zip(*rs)]
        return [1-miss/n,k/n]
    key=f'{margin}-{max6}'
    if mlp or proj:key=f'mlp={mlp},proj={proj}'
    report[key]=dict(dev=metrics(rows[:-1]),stress=metrics(rows[-1:]),rows=rows)
    print(key,report[key]['dev'],report[key]['stress'])
    Path(f'experiments/results/{sys.argv[2]}.json').write_text(json.dumps(report,indent=2))
