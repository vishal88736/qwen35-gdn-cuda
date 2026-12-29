"""Interleaved cold-cache Part 1 GDN audit. Bandwidth counts useful FP32 state R+W only."""
from pathlib import Path
import ctypes,json,statistics,subprocess
import torch
from gdnbench import load_dims,baseline_slots
from gdnbench.cuda import load_cuda,ptr,stream
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
from gdnbench.kernel_bench import LayerParams,make_inputs,compare,reference_outputs
out=Path("experiments/results/p0")
src=out/"before.cu"
src.write_bytes(subprocess.check_output(["git","show","a4c01dc:my_submission/gdn_decode.cu"]))
alt=Path("my_submission/gdn_decode.cu")
P=LayerParams(SlotBackbone(load_weights(),load_dims(),baseline_slots()).model)
torch.cuda.empty_cache()
libs=[load_cuda([str(p)],name="audit31",extra_flags=("-Xptxas=-v",),build_dir=str(out/".build"),verbose=True) for p in (src,alt)]
flush=torch.empty(32*1024**2,device="cuda",dtype=torch.uint8)
report={}
for B in [1,2,3,4,8,16,32,63,64,65,128,256,512]:
    args=make_inputs("gdn_decode",B,P,991+B)
    original=args[-1]
    state=torch.empty_like(original)
    y=torch.empty((B,16,128),device="cuda",dtype=torch.bfloat16)
    call=(*map(ptr,args[:-1]),ptr(state),ptr(y),ctypes.c_int(B),stream())
    # Each reference batch is independent. Bound scratch space on 6 GiB.
    refs=[]
    for i in range(0,B,32):
        part=tuple(t[i:i+32] if t.ndim>1 else t for t in args)
        refs.append(reference_outputs("gdn_decode",part))
    def validate():
        for i,r in enumerate(refs):
            ok,metrics=compare("gdn_decode",[t[i*32:(i+1)*32] for t in (y,state)],r)
            assert ok, metrics
    data=[[],[]]
    for it in range(33):
        for k in (it%2,1-it%2):
            state.copy_(original)
            flush.fill_(it)
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            err=libs[k].gdn_decode_launch(*call)
            b.record()
            b.synchronize()
            assert not err
            if it==0: validate()
            if it>=2: data[k].append(a.elapsed_time(b))
    med=list(map(statistics.median,data))
    mad=[statistics.median(abs(v-m) for v in row) for row,m in zip(data,med)]
    report[B]=dict(ms=data,med=med,mad=mad,state_GBs=[B*2**21/m/1e6 for m in med],warp_wins=sum(a>b for a,b in zip(*data)))
    print(B,{k:v for k,v in report[B].items() if k!="ms"},flush=True)
    (out/"dispatch.json").write_text(json.dumps(report,indent=2))
    del original,state,refs,args,part,y

