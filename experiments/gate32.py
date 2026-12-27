"""Build reference cache locally then score each candidate against identical teacher tokens."""
from pathlib import Path
import json,sys,torch,gc
from gdnbench import load_dims,load_submission,baseline_slots
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import make_test_set,load_test_set,_compare
root=Path("experiments/.build/s32")
out=Path("experiments/results/stage32")
d=load_dims()
def cases():
    tokens=json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    for p,c in load_test_set(): yield "dev",p,c[:,:-1],True
    def emit(name,batches):
        for bc in batches:
            yield name,torch.tensor(bc["prompt"],device="cuda"),torch.tensor(bc["continuation"],device="cuda"),False
    yield from emit("b1_stress",make_test_set([tokens],[(1,t,256) for t in (64,192,384,512)],seed=4201)["batches"])
    yield from emit("b1_stress_2",json.loads(Path("experiments/heldout32.json").read_text())["batches"])
    for seed in (810,1234,2025,31415):
        yield from emit(f"s32_{seed}",make_test_set([tokens],[(32,256,96)],seed=seed)["batches"])
@torch.no_grad()
def test(label):
    base=label=="reference"
    weights=load_weights()
    m=SlotBackbone(weights,d,baseline_slots()) if base else load_submission(str(root/label)).backbone(weights,d)
    del weights
    stats={}
    last=None
    for i,(name,p,c,pre) in enumerate(cases()):
        fp=root/f"ref{i}.pt"
        if not base: m._release_workspace()
        y=m.prefill(p,p.shape[1]+c.shape[1]+int(pre))
        if base:
            data=torch.empty((c.shape[1]+int(pre),len(p),d.vocab),dtype=y.dtype,device='cpu')
        else:
            data=torch.load(fp,map_location='cpu',weights_only=True,mmap=True)
        for j in range(len(data)):
            if j>=int(pre): y=m.decode(c[:,j-int(pre)])
            if base:
                data[j].copy_(y)
            else:
                ok,_,kl,fin=_compare(data[j].cuda(),y,d.vocab)
                assert fin
                r=stats.setdefault(name,[0,0,0.])
                r[0]+=len(ok);r[1]+=int((~ok).sum());r[2]+=float(kl.sum())
        if base: torch.save(data,fp)
        del data,y
        if last!=name: print(label,name,flush=True)
        last=name
    if base: return
    assert len(stats)==7
    report={}
    for name,(n,e,k) in stats.items():
        assert n==dict(dev=1712,b1_stress=1024,b1_stress_2=1024).get(name,3072)
        report[name]=dict(n=n,misses=e,top1=1-e/n,kl=k/n,passed=1-e/n>=.984 and k/n<=.005)
    (out/f"{label}_gate.json").write_text(json.dumps(report,indent=2))
    print(label,report,flush=True)
test(sys.argv[1])

