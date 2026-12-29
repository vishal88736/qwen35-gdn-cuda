"""Stage 15/19. Compare the same paired W8A8 weights and input, outside packing time."""
import json,random,statistics,sys
from pathlib import Path
import torch,triton
import triton.language as tl
sys.path.insert(0,'my_submission')
import quant_gemm as q
from backbone import _make_hadamard_128
from gdnbench.timing import Spin,L2Flush
from gdnbench.cuda import ptr,stream
from backbone import _bk_lib

@triton.jit
def finish(gu,h,o,sc,N:tl.constexpr):
    m=tl.program_id(0)*32+tl.arange(0,32)
    j=tl.program_id(1)
    n=tl.arange(0,128)
    idx=m[:,None]*2*N+j*128+n[None,:]
    g=tl.load(gu+idx).to(tl.float32)
    u=tl.load(gu+idx+N).to(tl.float32)
    v=(g*tl.sigmoid(g)*u).to(tl.bfloat16)
    r=tl.dot(v,tl.load(h+n[:,None]*128+n[None,:]))
    a=tl.maximum(tl.max(tl.abs(r),axis=1),1.e-12)
    y=tl.clamp(tl.extra.cuda.libdevice.rint(r*(127./a)[:,None]),-127.,127.)
    tl.store(o+m[:,None]*N+j*128+n[None,:],y.to(tl.int8))
    tl.store(sc+m*(N//128)+j,a*(0.08838834764831845/127.))

torch.manual_seed(15)
rng=random.Random(15)
spin=Spin(.5)
flush=L2Flush()
results={}
def bench(M,N,K,mlp):
    dev='cuda'
    def inp(n):return torch.randint(-127,128,(n,K),device=dev,dtype=torch.int8),torch.rand((n,K//128),device=dev)*.002
    a,sa=inp(M)
    w,sw=inp(N*2 if mlp else N)
    def tr(s):return s.T.contiguous().T
    st=tr(sw)
    sat=tr(sa)
    y=torch.empty((M,N),device=dev,dtype=torch.int8 if mlp else torch.bfloat16)
    sc=torch.empty((M,N//128),device=dev)
    outs=[y,sc] if mlp else [y]
    if mlp:
        h=(_make_hadamard_128('cuda')*(128**.5)).bfloat16()
        wi=w.view(2,N,K).transpose(0,1).contiguous()
        si=sw.view(2,N,K//128).transpose(0,1).contiguous()
        gu=torch.empty((M,N*2),device=dev,dtype=torch.bfloat16)
        def fused(s=sw,act=sa):
            q.w8a8_g128_mlp_swiglu_h128_q8(a,act,w[:N],s[:N],w[N:],s[N:],h,y,sc)
        def paired():
            q.w8a8_g128_gemm(a,sa,w,sw,gu)
        def staged():
            paired()
            finish[M//32,N//128](gu,h,y,sc,N)
        def interleaved():
            q.w8a8_g128_mlp_swiglu_h128_q8(a,sa,wi[:,0],si[:,0],wi[:,1],si[:,1],h,y,sc)
        ops={'base':fused,'interleaved':interleaved,'scaleT':lambda:fused(st),'bothT':lambda:fused(st,sat),'staged':staged,'paired_only':paired}
        probe=q._w8a8_g128_mlp_swiglu_h128_q8_kernel
    else:
        def mat(s=sw,act=sa):q.w8a8_g128_gemm(a,act,w,s,y)
        ops={'base':mat,'scaleT':lambda:mat(st),'bothT':lambda:mat(st,sat)}
        probe=q._w8a8_g128_gemm_kernel
    class Recorder:
        def __getitem__(self,grid):
            def call(*args,**kw):
                self.ck=probe[grid](*args,**kw)
            return call
    rec=Recorder()
    setattr(q,probe.__name__,rec)
    rows={}
    for k,fn in ops.items():
        fn()
        if k=='base':ref=[x.clone() for x in outs]
        row={'ms':[]}
        if k!='paired_only':
            row.update(exact=all(torch.equal(v,r) for v,r in zip(outs,ref)),max_error=[float((v.float()-r.float()).abs().max()) for v,r in zip(outs,ref)])
        if k not in ('paired_only','staged'):
            ck=rec.ck
            row.update(reg=ck.n_regs,spill=ck.n_spills,smem=ck.metadata.shared,async_count=ck.asm['ptx'].count('cp.async.'))
        rows[k]=row
    setattr(q,probe.__name__,probe)
    keys=list(ops)
    for rep in range(10):
        if rep%2==0:rng.shuffle(keys)
        else:keys.reverse()
        for k in keys:
            flush();spin()
            x,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            x.record();ops[k]();z.record();z.synchronize()
            rows[k]['ms'].append(x.elapsed_time(z))
    label=str((M,N,K,mlp))
    print(label,{k:round(statistics.median(v['ms']),5) for k,v in rows.items()})
    results[label]=rows
    Path('experiments/results/mlp.json').write_text(json.dumps(results,indent=2))
for M in (64,4096,32768):
    bench(M,3584,1024,True)
    for n,k in [(8192,1024),(1024,2048),(1024,3584)]:
        bench(M,n,k,False)
