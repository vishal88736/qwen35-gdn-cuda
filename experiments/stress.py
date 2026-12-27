import sys,torch,json
from pathlib import Path
from gdnbench import baseline_slots,load_submission,load_dims
from gdnbench.e2e_bench import make_test_set,_compare
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
d=Path('experiments/results')
name=sys.argv[1]
dims=load_dims()
weights=load_weights()
base=SlotBackbone(weights,dims,baseline_slots())
model=load_submission(sys.argv[2]).backbone(dict(weights),dims)
tokens=json.load(open('data/eval_tokens.json'))['token_ids']
test=make_test_set([tokens],[(32,256,96)],seed=810)['batches'][0]
pr,ids=[torch.tensor(test[k],device='cuda') for k in ('prompt','continuation')]
out=[]
with torch.no_grad():
    for j in range(97):
        a=base.prefill(pr,352) if j==0 else base.decode(ids[:,j-1])
        b=model.prefill(pr,352) if j==0 else model.decode(ids[:,j-1])
        ok,_,kl,finite=_compare(a,b,dims.vocab)
        assert finite
        if j:out.append([int((~ok).sum()),float(kl.mean())])
        if j and j%32==0:
            print(j,1-sum(r[0] for r in out[-32:])/1024,sum(r[1] for r in out[-32:])/32)
print('total',1-sum(r[0] for r in out)/3072,sum(r[1] for r in out)/96)
(d/(name+'_stress.json')).write_text(json.dumps(out))
