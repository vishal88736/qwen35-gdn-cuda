"""Shared Triton implementation for the packed W6 diagnostic."""
import sys
import triton
import triton.language as tl

@triton.jit
def packed_head(
    x, low, high, scales, out, batch: tl.constexpr, rows: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, APPLY_SCALE_TO_WEIGHTS: tl.constexpr, DEINTERLEAVE: tl.constexpr,
):
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, 128)
    accum = tl.zeros((BM, BN), dtype=tl.float32)
    for group in range(8):
        kk = group * 128 + k
        a = tl.load(x + m[:, None] * 1024 + kk[None, :], m[:, None] < batch, 0)
        if DEINTERLEAVE:
            j4 = group * 64 + tl.arange(0,64)
            j2 = group * 32 + tl.arange(0,32)
            l = tl.load(low + n[:,None] * 512 + j4[None,:],n[:,None] < rows,0).to(tl.int32)
            h = tl.load(high + n[:,None] * 256 + j2[None,:],n[:,None] < rows,0).to(tl.int32)
            lo = tl.interleave(l & 15, l >> 4)
            hi = tl.interleave(tl.interleave(h & 3, (h >> 4) & 3),
                               tl.interleave((h >> 2) & 3, h >> 6))
            w = tl.trans(lo | (hi << 4)) - 31
        else:
            lo = tl.load(low + n[None, :] * 512 + kk[:, None] // 2, n[None, :] < rows, 0).to(tl.int32)
            hi = tl.load(high + n[None, :] * 256 + kk[:, None] // 4, n[None, :] < rows, 0).to(tl.int32)
            w = (((lo >> ((kk[:, None] % 2) * 4)) & 15)
                 | (((hi >> ((kk[:, None] % 4) * 2)) & 3) << 4)) - 31
        scale = tl.load(scales + n * 8 + group, n < rows, 0).to(tl.float32)
        if APPLY_SCALE_TO_WEIGHTS:
            bf = (w.to(tl.float32) * scale[None,:]).to(tl.bfloat16)
            accum = tl.dot(a, bf, acc=accum, out_dtype=tl.float32)
        else:
            accum += tl.dot(a, w.to(tl.bfloat16), out_dtype=tl.float32) * scale[None,:]
    tl.store(out + m[:, None] * rows + n[None, :], accum.to(tl.bfloat16),
             (m[:, None] < batch) & (n[None, :] < rows))

extra_margin = "--margin6" in sys.argv
deinterleave = "--deinterleave" in sys.argv or extra_margin

def launch(x, low, high, scales, output, bm=32, bn=64, stages=2, warps=4, weights_scale=False):
    batch,rows = output.shape
    return packed_head[(triton.cdiv(rows,bn),triton.cdiv(batch,bm))](
        x,low,high,scales,output,batch,rows,bm,bn,weights_scale,deinterleave,num_stages=stages,num_warps=warps,
    )
