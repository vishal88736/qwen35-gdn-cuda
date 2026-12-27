"""Check all six accuracy groups independently. Run from ada-lab with PYTHONPATH=."""
import json, sys
from pathlib import Path
import torch
from gdnbench import load_dims, load_submission, baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import _compare, make_test_set, load_test_set

@torch.no_grad()
def main(path, dest):
    d=load_dims()
    w=load_weights()
    ref=SlotBackbone(w,d,baseline_slots())
    m=load_submission(path).backbone(dict(w),d)
    tokens=json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    def cases(cfg,seed):
        for bc in make_test_set([tokens],cfg,seed=seed)["batches"]:
            yield tuple(torch.tensor(bc[k],device='cuda') for k in ('prompt','continuation'))
    groups={"dev":load_test_set(),"b1_stress":cases([(1,t,256) for t in (64,192,384,512)],4201)}
    for seed in (810,1234,2025,31415):
        groups[f"s32_{seed}"]=cases([(32,256,96)],seed)
    report={}
    for name,batches in groups.items():
        n=miss=0
        kl=0.
        for p,c in batches:
            ref.cache=None
            m._release_workspace()
            steps=c.T[:-1] if name=="dev" else c.T
            for j in range(-1,len(steps)):
                if j==-1:
                    a=ref.prefill(p,p.size(1)+c.size(1))
                    b=m.prefill(p,p.size(1)+c.size(1))
                    if name!="dev": continue
                else:
                    a=ref.decode(steps[j])
                    b=m.decode(steps[j])
                ok,_,div,finite=_compare(a,b,d.vocab)
                assert finite
                n+=len(ok)
                miss+=int((~ok).sum())
                kl+=float(div.sum())
        assert n==dict(dev=1712,b1_stress=1024).get(name,3072)
        score=1-miss/n
        passed=score>=.984 and kl/n<=.005 and (name!="b1_stress" or score>.985)
        report[name]=dict(n=n,misses=miss,top1=score,kl=kl/n,passed=passed)
        print(name,report[name],flush=True)
        Path(dest).write_text(json.dumps(report,indent=2))
    return all(r["passed"] for r in report.values())

if __name__=="__main__":
    sys.exit(0 if main(*sys.argv[1:]) else 1)

