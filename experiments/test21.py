import json,statistics,torch,random
from pathlib import Path
from gdnbench import load_dims,load_submission,baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import load_test_set,_compare
sub=load_submission('experiments/.build/six21')
dims=load_dims()
weights=load_weights()
base=SlotBackbone(weights,dims,baseline_slots())
tests=load_test_set()
refs=[]
for pr,ids in tests:
    refs.append([base.prefill(pr,pr.size(1)+ids.size(1)).cpu()]+[base.decode(t).cpu() for t in ids.T[:-1]])
    base.cache=None
del base
torch.cuda.empty_cache()
print('references ready')
m=sub.backbone(dict(weights),dims)
del weights
torch.cuda.empty_cache()
report={}
def save():
    Path('experiments/results/six21.json').write_text(json.dumps(report,indent=2))
def select(gu,proj,margin):
    m._release_workspace()
    m.six_gu,m.six_qkv,m.six_margin=gu,proj,margin
cache={}
for margin in [2.5,4.5,6.]:
    for gu,proj in [(False,False),(True,False),(False,True),(True,True)]:
        select(gu,proj,margin)
        rows=[]
        for i,((pr,ids),ref) in enumerate(zip(tests,refs)):
            # Larger batches have identical kernels across these policies.
            key=(i,margin if len(pr)<=2 else 0,gu if len(pr)==1 else False,proj if len(pr)==1 else False)
            if key not in cache:
                v=[]
                for j,r in enumerate(ref):
                    y=m.prefill(pr,pr.size(1)+ids.size(1)) if j==0 else m.decode(ids[:,j-1])
                    ok,_,kl,finite=_compare(r.cuda(),y,dims.vocab)
                    assert finite
                    v.append((int((~ok).sum()),float(kl.sum())))
                cache[key]=[ids.numel(),sum(e[0] for e in v),sum(e[1] for e in v)]
            rows.append(cache[key])
        n,miss,k=[sum(x) for x in zip(*rows)]
        label=f'{int(gu)}{int(proj)}-{margin}'
        report[label]=dict(config=[gu,proj,margin],top1=1-miss/n,kl=k/n,rows=rows)
        print(label,1-miss/n,k/n)
        save()
gen=torch.Generator(device='cuda').manual_seed(753)
order=[k for k,r in report.items() if (r['top1']>=.9854 and r['kl']<=.00174 and any(r['config'][:2])) or k=='00-2.5']
rng=random.Random(838)
for t in (512,4096):
    prompt=torch.randint(1000,150000,(1,t),generator=gen,device='cuda')
    ids=torch.randint(1000,150000,(32,1),generator=gen,device='cuda').unbind()
    for i in range(6):
        if i%2==0:rng.shuffle(order)
        else:order.reverse()
        for k in order:
            select(*report[k]['config'])
            m.prefill(prompt,t+32)
            m.decode(ids[0]);m.decode(ids[1])
            m.prefill(prompt,t+32)
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            a.record()
            for tok in ids:m.decode(tok)
            b.record();b.synchronize()
            report[k].setdefault(str(t),[]).append(a.elapsed_time(b))
    print(t,{k:statistics.median(report[k][str(t)]) for k in order})
    save()
