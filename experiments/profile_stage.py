"""Offline Stage 14 component profiling and scoring shape checks."""
import json, sys, statistics, time, collections
from pathlib import Path
import torch
import local_4050_probe as probe
from gdnbench.kernel_bench import make_inputs, check_case, LayerParams
from gdnbench import load_submission, load_dims, baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights

D = Path('experiments/results')
tag = sys.argv[1]
sub = load_submission('my_submission')
bb = sys.modules['backbone']
dims = load_dims()
report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
              dims=vars(dims), slots={}, scenarios={})

def save():
    (D/f'{tag}_profile.json').write_text(json.dumps(report, indent=2))

def event():
    return torch.cuda.Event(enable_timing=True)

def measure(fn, n=5, flush=None, restore=None):
    fn()
    torch.cuda.synchronize()
    t=[]
    for _ in range(n):
        if restore:restore()
        if flush is not None:
            flush.zero_()
        a,b=event(),event()
        a.record()
        fn()
        b.record()
        b.synchronize()
        t.append(a.elapsed_time(b))
    return dict(samples=t,median=statistics.median(t),range=max(t)-min(t))

def part1():
    base=SlotBackbone(load_weights(),dims,baseline_slots())
    params=LayerParams(base.model)
    del base
    probe._clear_gpu()
    flush=torch.empty(48*1024*1024,device='cuda',dtype=torch.uint8)
    for name,shapes in probe.PART1_SHAPES.items():
        for j,shape in enumerate(shapes):
            fn=getattr(sub.slots,name)
            args=make_inputs(name,shape,params,2000+j)
            if (name, j) in [('gdn_prefill',0),('gdn_decode',0),('gated_rmsnorm',0)]:
                # Slice only independent batch rows in the reference to fit 6 GB.
                from gdnbench.kernel_bench import compare,reference_outputs,run_slot,clone_args
                ix={'gdn_prefill':[0,1,2],'gdn_decode':[0,1,2,5],'gated_rmsnorm':[0,1]}[name]
                parts=[reference_outputs(name,tuple(x.chunk(8)[k] if i in ix else x for i,x in enumerate(args))) for k in range(8)]
                refs=[torch.cat(v) for v in zip(*parts)]
                del parts
                ok,errors=compare(name,run_slot(fn,name,clone_args(args)),refs)
                del refs
            else:
                ok,errors=check_case(fn,name,args)
            assert ok,errors
            probe._clear_gpu()
            torch.cuda.reset_peak_memory_stats()
            before=args[-1].clone() if name=="gdn_decode" else args[1].clone() if name=="conv1d_decode" else None
            def step():
                fn(*args)
            row=measure(step,9,flush, (lambda: args[-1 if name=="gdn_decode" else 1].copy_(before)) if before is not None else None)
            row.update(errors=errors,logical_bytes=probe.logical_io_bytes(name,shape,params),
                       peak_mib=torch.cuda.max_memory_allocated()/2**20)
            report['slots'][str((name,shape))]=row
            print(name,shape,row['median'])
            save()
            del args,before
            probe._clear_gpu()

def breakdown(model,fn):
    records=[]
    def wrap(label,f):
        def call(*args,**kw):
            a,b=event(),event()
            a.record()
            r=f(*args,**kw)
            b.record()
            records.append((label,a,b))
            return r
        return call
    lib=bb._bk_lib
    class Proxy:
        def __getattr__(self,name):
            return wrap(name, getattr(lib,name))
    names=['gdn_prefill_fast','gdn_prefill_fused_gated_q8','sage_attn_prefill_gqa',
           'w8a8_g128_mlp_swiglu_h128_q8','w8a8_g128_gemm','w8a16_g128_gemm']
    orig={k:getattr(bb,k) for k in names}
    try:
        bb._bk_lib=Proxy()
        for k,v in orig.items():setattr(bb,k,wrap(k,v))
        a,b=event(),event()
        a.record()
        fn()
        b.record()
        b.synchronize()
    finally:
        bb._bk_lib=lib
        for k,v in orig.items():setattr(bb,k,v)
    ms=collections.Counter()
    for k,start,end in records:ms[k]+=start.elapsed_time(end)
    return dict(wall=a.elapsed_time(b),ms=ms,calls=collections.Counter(x[0] for x in records))

@torch.no_grad()
def main():
    part1()
    probe._clear_gpu()
    model=sub.backbone(load_weights(),dims)
    probe._clear_gpu()
    report['weights_mib']=torch.cuda.memory_allocated()/2**20
    for sc in probe.PART2_SCENARIOS+[dict(name='decode_b32_ctx256',batch=32,prompt=256,steps=32),dict(name='decode_b1_ctx512',batch=1,prompt=512,steps=32)]:
        B,T=sc['batch'],sc['prompt']
        steps=sc.get('steps',0)
        def make(seed):
            gen=torch.Generator(device='cuda').manual_seed(seed)
            return [torch.randint(1000,150000,shape,device='cuda',generator=gen) for shape in [(B,T),(steps,B)]]
        def run():
            if not steps:return model.prefill(pr,T)
            for token in nxt.unbind(0): y=model.decode(token)
            return y
        ts=[]
        torch.cuda.reset_peak_memory_stats()
        for i in range(4):
            pr,nxt=make(i)
            if steps:model.prefill(pr,T+steps)
            a,b=event(),event()
            torch.cuda.synchronize()
            a.record()
            y=run()
            b.record()
            b.synchronize()
            assert torch.isfinite(y).all()
            if i:ts.append(a.elapsed_time(b))
        row=dict(ms=ts,median=statistics.median(ts),peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if steps:
            model.prefill(pr,T+steps)
            model.decode_ids_buf.copy_(nxt[0])
        row['eager']=breakdown(model,model._decode_step_body if steps else run)
        report['scenarios'][sc['name']]=row
        print(sc['name'],row['median'],collections.Counter(row['eager']['ms']).most_common(3))
        save()
        del y
        model._release_workspace()
        probe._clear_gpu()
    x=torch.zeros(1,device='cuda')
    ev=event()
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(2000):x.zero_()
    host=(time.perf_counter()-start)*500
    ev.record();ev.synchronize()
    report['host_enqueue_us_per_zero']=host
    save()

main()
