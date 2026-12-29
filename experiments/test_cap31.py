"""Exercise the actual W5 reranker. A zero input makes every rescore observable."""
from pathlib import Path
import ctypes
import torch
from gdnbench.cuda import load_cuda, ptr, stream
lib = load_cuda([str(Path('my_submission/w5_lm25.cu').resolve())], name='w5_lm25_k')
V = 248320
def zeros(*shape, dtype=torch.bfloat16):
    return torch.zeros(shape, device='cuda', dtype=dtype)
x, embed = zeros(2,1024), zeros(V,1024)
chunks, hist, count = zeros(2,32,dtype=torch.float32), zeros(2,256,dtype=torch.int32), zeros(2,dtype=torch.int32)
for batch, tied, higher, cap in [(1,V,0,512),(2,V,0,512),(1,1024,0,512),(2,1024,17,512),(1,512,0,512),(1,13,1,512),(2,V,5,32),(1,V,0,0)]:
    y = zeros(batch,V).fill_(-30)
    y[:,:tied] = 1
    y[:,:higher] = 2
    if batch == 2:
        y[1] = y[1].flip(0)
    original = y.clone()
    assert lib.rerank_hist_cap_launch(ptr(x),ptr(embed),ptr(chunks),ptr(hist),ptr(count),ptr(y),batch,V,ctypes.c_float(12),cap,stream()) == 0
    assert ((y == 0).sum(1) == min(tied,cap)).all()
    assert (y[original == 2] == 0).all() and (y[original == -30] == -30).all()
    print('PASS',batch,tied,higher,cap)
