"""Interleaved end-to-end GDN prefill sweep, including KKT and solve."""
import itertools,json,random,statistics,sys
from pathlib import Path
import torch
from gdnbench import load_submission,load_dims,baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.kernel_bench import LayerParams, make_inputs, compare, reference_outputs
from gdnbench.weights import load_weights
from gdnbench.timing import Spin,L2Flush
from triton.runtime.errors import OutOfResources
load_submission('my_submission')
import gdn_prefill as g
from gdn_prefill import gdn_prefill_fast as run

class Meta:
    def __init__(self,k):self.kernel=k
    def __getitem__(self,grid):
        def launch(*args,**kw):
            self.compiled=self.kernel[grid](*args,**kw)
            return self.compiled
        return launch

scan=g._gdn_scan_out_kernel=Meta(g._gdn_scan_out_kernel)
params=LayerParams(SlotBackbone(load_weights(),load_dims(),baseline_slots()).model)
torch.cuda.empty_cache()
rng=random.Random(218)
flush=L2Flush()
spin=Spin(.45)
def inputs(b,t):
    return make_inputs('gdn_prefill',(b,t),params,182)
def step(cfg,args):
    bt,bv,nw,ns=cfg
    return run(*args,bt=bt,bv=bv,nw3=nw,ns3=ns)
def configs():
    yield from itertools.product((32,64),(16,32,64),(4,8),(2,3,4))
    yield (64,64,4,1)
    yield (64,32,4,1)

data={}
dest=Path('experiments/results/scan.json')
small=inputs(2,137)
refs=reference_outputs('gdn_prefill',small)
valid=[]
for c in configs():
    try:
        ok,errors=compare('gdn_prefill',step(c,small),refs)
        ck=scan.compiled
        data[str(c)]=dict(regs=ck.n_regs,spills=ck.n_spills,shared=ck.metadata.shared,
            async_copies=ck.asm['ptx'].count('cp.async.'),
            mma=ck.asm['ptx'].count('mma.sync'),ok=ok,errors=errors)
        if ok:valid.append(c)
    except (OutOfResources,RuntimeError,ValueError) as e:
        data[str(c)]=dict(error=str(e)[:200])
    dest.write_text(json.dumps(data,indent=2))
print('compiled',len(valid))
for b,t in ((64,512),(1,16384),(1,4096),(2,512),(8,512),(1,137)):
    args=inputs(b,t)
    label=f'{b}x{t}'
    cand=valid.copy()
    for c in cand:step(c,args)
    for rep in range(6):
        if rep%2==0:rng.shuffle(cand)
        else:cand.reverse()
        for c in cand:
            flush();spin()
            a,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            result=step(c,args)
            z.record();z.synchronize()
            data[str(c)].setdefault(label,[]).append(a.elapsed_time(z))
            del result
    print(label,sorted((round(statistics.median(data[str(c)][label]),5),c) for c in cand)[:4])
    dest.write_text(json.dumps(data,indent=2))
    del args
    torch.cuda.empty_cache()
