"""Compare prefill projection strategies with identical shapes and interleaved cold runs."""
import torch,sys,statistics,json
from pathlib import Path
from gdnbench import load_submission
load_submission('../scratch_stage18/shared_fp8')
from quant_gemm import w8a8_g128_gemm as gemm
out={}
flush=torch.empty(48*1024*1024,dtype=torch.uint8,device='cuda')
for m in [4096,32768]:
    for n in [8192,5120,7168]:
        x=torch.randn(m,1024,device='cuda',dtype=torch.bfloat16)
        w=torch.randn(n,1024,device='cuda',dtype=torch.bfloat16)
        y=x.new_empty(m,n)
        a=x.to(torch.int8)
        b=w.to(torch.int8)
        sa=torch.ones((m,8),device='cuda')
        sb=torch.ones((n,8),device='cuda')
        sr=sb[:,:1].contiguous()
        methods={'group':lambda:gemm(a,sa,b,sb,y),'row':lambda:gemm(a,sa,b,sr,y),
                 'bf16':lambda:torch.mm(x,w.T,out=y)}
        times={k:[] for k in methods}
        for i in range(12):
            for k in list(methods)[::1 if i%2 else -1]:
                flush.zero_()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                methods[k]()
                end.record()
                end.synchronize()
                if i>=2:times[k].append(start.elapsed_time(end))
        print(m,n,{k:statistics.median(v) for k,v in times.items()})
        out[str((m,n))]=times
        Path("experiments/results/projection20.json").write_text(json.dumps(out,indent=2))
