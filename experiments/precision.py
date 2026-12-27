"""Evaluate mixed decode precision and BF16 rescoring windows offline; no evaluator changes."""
import sys,json,torch,statistics,random
from pathlib import Path
from gdnbench import load_dims,load_submission,baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import load_test_set,_compare
from gdnbench.cuda import ptr
import ctypes

D=Path('experiments/results')
sub=load_submission('my_submission')
bb=sys.modules['backbone']
dims=load_dims()
weights=load_weights()
base=SlotBackbone(weights,dims,baseline_slots())
tests=load_test_set()
rng=random.Random(19)
# Keep all reference logits outside device memory, for this comparison only.
refs=[]
for pr,ids in tests:
    refs.append([base.prefill(pr,pr.size(1)+ids.size(1)).cpu()]+[base.decode(t).cpu() for t in ids.T[:-1]])
    base.cache=None
del base
torch.cuda.empty_cache()
model=sub.backbone(dict(weights),dims)
h=bb._make_hadamard_128(model.device)
for i,L in enumerate(model.layers):
    w=torch.cat([weights[f'layers.{i}.mlp.{k}_proj.weight'] for k in ('gate','up')])
    L['gu6']=bb._rotate_and_quantize_w6_g128_split(w,h)
del weights,w
torch.cuda.empty_cache()
src=Path('my_submission/backbone.py').read_text()
a=src.index('class Backbone:')
src=src[a:].replace('B >= 64','B >= self.threshold').replace('lm_margin = 2.5','lm_margin = self.margin').replace('lm_margin = 1.0','lm_margin = self.other_margin')
line=next(t for t in src.splitlines() if 'self._decode_lin(norm_buf, L["w_gu_q"]' in t)
src=src.replace(line,'''                if B==1 and i>=self.first6:
                    lo,hi,sc=L['gu6']
                    _check(_bk_lib.w6a16_g128_lm_gemv_launch(ptr(norm_buf),ptr(lo),ptr(hi),ptr(sc),ptr(self.mlp_gu),1,2*d.intermediate,s),'W6')
                else:
    '''+line)
ns=vars(bb).copy()
exec(src,ns)
model.__class__=ns['Backbone']
def select(cfg):
    model._release_workspace()
    model.threshold,model.margin,model.other_margin,model.first6=cfg
configs={'base':(64,2.5,1.,24),'wide':(32,6.,1.,24),'balanced':(32,6.,2.,16),
         'w6':(32,6.,2.,0),'precise':(32,8.,3.,24),'single':(64,6.,1.,16)}
results={}
def save(): (D/'precision.json').write_text(json.dumps(results,indent=2))
for label,cfg in configs.items():
    select(cfg)
    rows=[]
    for (pr,ids),seq in zip(tests,refs):
        values=[]
        for j,lb in enumerate(seq):
            y=model.decode(ids[:,j-1]) if j else model.prefill(pr,pr.size(1)+ids.size(1))
            ok,_,kl,finite=_compare(lb.cuda(),y,dims.vocab)
            assert finite
            values.append((int((~ok).sum()),float(kl.sum())))
        rows.append(dict(batch=len(pr),positions=ids.numel(),miss=sum(v[0] for v in values),kl_sum=sum(v[1] for v in values)))
    n=sum(v['positions'] for v in rows)
    top=1-sum(v['miss'] for v in rows)/n
    kl=sum(v['kl_sum'] for v in rows)/n
    results[label]=dict(config=cfg,top1=top,kl=kl,rows=rows)
    print(label,top,kl)
    save()
# Time only viable candidates, using paired GPU graphs and the same random token inputs.
for B,T in [(1,4096),(32,256),(64,1024)]:
    gen=torch.Generator(device='cuda').manual_seed(190)
    pr=torch.randint(1000,150000,(B,T),device='cuda',generator=gen)
    ids=torch.randint(1000,150000,(32,B),device='cuda',generator=gen)
    keys=[k for k,v in results.items() if k=='base' or (v['top1']>=.9854 and v['kl']<=.00174)]
    signatures=set()
    def distinct(k):
        t,margin,other,first=configs[k]
        sig=(margin,first) if B==1 else (B>=t,other)
        if sig in signatures:return False
        signatures.add(sig)
        return True
    keys=[k for k in keys if distinct(k)]
    if len(keys)<2:continue
    # Recapture and reset outside each timed interval.
    for r in range(6):
        if r%2==0:rng.shuffle(keys)
        else:keys.reverse()
        for key in keys:
            select(configs[key])
            model.prefill(pr,T+32);model.decode(ids[0]);model.decode(ids[1])
            model.prefill(pr,T+32)
            torch.cuda.synchronize()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for x in ids.unbind():model.decode(x)
            b.record();b.synchronize()
            results[key].setdefault(str(B),[]).append(a.elapsed_time(b))
    print(B,{k:statistics.median(results[k][str(B)]) for k in keys})
    save()
