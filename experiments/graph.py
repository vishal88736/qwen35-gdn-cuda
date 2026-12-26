"""Stage 16/17 graph capture with independently restored state and interleaved replay."""
import sys, json, statistics, random, ctypes
from pathlib import Path
import torch
from gdnbench import load_submission, load_dims
from gdnbench.weights import load_weights
from gdnbench.cuda import load_cuda,ptr

D=Path('experiments')
src=Path('my_submission/backbone_kernels.cu').read_text()
def extract(key):
    start=src.index(key)
    return src[start:src.index('\n}',start)+2]
name='gdn_decode_strided_fp16'
body=extract('__global__ void '+name+'_kernel')
launch=extract('extern "C" int '+name+'_launch')
extra=[]
for tiles in (2,4,8):
    width=128//tiles
    lanes=width//4
    krows=128//lanes
    kernel=body.replace(name,'tile'+str(tiles))
    for old,new in [('blockIdx.x & 3',f'blockIdx.x % {tiles}'),('blockIdx.x >> 2',f'blockIdx.x / {tiles}'),
                    ('s_red[4][8]',f's_red[4][{lanes}]'),('lane & 7',f'lane % {lanes}'),
                    ('tid >> 3',f'tid / {lanes}'),('v_tile * 32',f'v_tile * {width}'),
                    ('rS[8]',f'rS[{lanes}]'),('r < 8;',f'r < {lanes};'),('ky + r * 16',f'ky + r * {krows}'),
                    ('lane < 8)',f'lane < {lanes})'),('tid < 8)',f'tid < {lanes})')]:
        assert old in kernel,old
        kernel=kernel.replace(old,new)
    for v in ['kv_part','o_part']:
        line=lambda n:f'    {v} = add4({v}, shfl_xor4({v}, {n}));'
        kernel=kernel.replace(line(8),'\n'.join(line(i) for i in [8,4] if i>=lanes))
    extra.append(kernel+'\n'+launch.replace(name,'tile'+str(tiles)).replace('B * 16 * 4',f'B * 16 * {tiles}'))
build=D/'.build'
build.mkdir(exist_ok=True)
cu=build/'tile.cu'
cu.write_text(src+'\n'+'\n'.join(extra))
lib=load_cuda([str(cu)],name='tile',extra_flags=['-Xptxas=-v'],verbose=True)
torch.manual_seed(150)
random.seed(150)
sub=load_submission('my_submission')
bb=sys.modules['backbone']
native=bb._bk_lib
m=sub.backbone(load_weights(),load_dims())
choose=bb._choose_num_splits
class Variant:
    def __init__(self,n):self.fn=getattr(lib,f'tile{n}_launch')
    def __getattr__(self,name):return getattr(native,name)
    def gdn_mega_fp16_b1_launch(self,pack,state,w,ba,al,db,norm,ssm,y,b,stride,z,eps,s):
        a=ptr(m.q1_buf)
        o=ptr(m.gdn_o)
        return (native.conv1d_decode_strided_launch(pack,state,w,a,b,6144,stride,s)
            or self.fn(a,None,ba,al,db,ssm,o,b,0,0,0,s)
            or native.gated_rmsnorm_strided_launch(o,pack,norm,y,ctypes.c_int64(16),stride,z,eps,s))
def test(B,T,opts):
    pr=torch.randint(1000,150000,(B,T),device='cuda')
    ids=torch.randint(1000,150000,(32,B),device='cuda').unbind()
    ns=choose(B,m.num_sms)
    m._release_workspace()
    bb._choose_num_splits=lambda *args:max([ns]+opts)
    bb._bk_lib=native
    m.prefill(pr,T+32)
    bb._choose_num_splits=choose
    torch.cuda.empty_cache()
    states=[*m.conv_states,*m.ssm_states,m.pos_buf]
    if m.win_pos is not None:states.append(m.win_pos)
    saved=[x.clone() for x in states]
    def reset():
        for dst,x in zip(states,saved):dst.copy_(x)
    graphs={}
    report={}
    refs=[]
    variants=[('base',0,ns)]+[(f'split{x}',0,x) for x in opts]
    if B==1: variants.extend((f'cta{16*t}',t,ns) for t in (2,4,8))
    for label,tiles,count in variants:
        bb._bk_lib=native if not tiles else Variant(tiles)
        m._num_splits=count
        m._graph=None
        m._decode_warm=False
        reset()
        m.decode(ids[0]);m.decode(ids[1])
        graphs[label]=m._graph
        reset()
        change=0
        exact=0
        for j,token in enumerate(ids):
            logits=m.decode(token)
            assert torch.isfinite(logits).all()
            if label=='base':refs.append(logits.cpu())
            ref=refs[j].cuda()
            exact+=int(torch.equal(ref,logits))
            change+=int((ref.argmax(1)!=logits.argmax(1)).sum())
        report[label]=dict(exact=exact,changed=change,ms=[],splits=count)
    keys=list(graphs)
    for i in range(6):
        if i%2==0:random.shuffle(keys)
        else:keys.reverse()
        for k in keys:
            reset()
            m._graph=graphs[k]
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for token in ids:m.decode(token)
            b.record();b.synchronize()
            report[k]['ms'].append(a.elapsed_time(b))
    for k,v in report.items(): print(B,T,k,v['changed'],statistics.median(v['ms']))
    (D/f'results/graph_{B}_{T}.json').write_text(json.dumps(report,indent=2))

with torch.no_grad():
    test(1,4096,[16,24,40,64])
    test(32,256,[1,2,4,6])
    test(64,1024,[1,2,3,6])
