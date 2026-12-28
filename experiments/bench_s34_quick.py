"""Quick Stage 34 microbench:
1) SDPA BF16 vs SageAttention2 at (32,256), (8,512), (1,4096)
2) torch._int_mm + fused SwiGLU + H512/H128 epilogue vs w8a8_g128_mlp_swiglu_h128_q8 at M=4096
3) B=1 w8g128_gemm_a16 WARPS=2/4/8 on N=1024/7168/8192
"""
import json
import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, str(Path.cwd() / "experiments/.build/s32/s32_cand_e8_nt"))
from quant_gemm import w8a8_g128_mlp_swiglu_h128_q8, _w8a8_g128_gemm_kernel
from sage_attn import sage_attn_prefill_gqa


def bench(fn, warmup=5, reps=15, flush_l2=False):
    flush = torch.empty((64 * 1024 * 1024,), device="cuda", dtype=torch.int8) if flush_l2 else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        if flush is not None:
            flush.zero_()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return median(ts)


@triton.jit
def _i32_swiglu_h128_q8_kernel(
    gu_ptr, sa_ptr, sg_ptr, su_ptr, hsign_ptr, oq_ptr, os_ptr,
    M, N,  # N = 3584, gu has 2*N = 7168 cols
    BM: tl.constexpr, BN: tl.constexpr,  # BN = 128
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    mm = om < M
    mn = on < N
    sa = tl.load(sa_ptr + om, mask=mm, other=0.0)
    sg = tl.load(sg_ptr + on, mask=mn, other=0.0)
    su = tl.load(su_ptr + on, mask=mn, other=0.0)
    row_off = om[:, None].to(tl.int64) * (2 * N)
    gi = tl.load(gu_ptr + row_off + on[None, :], mask=mm[:, None] & mn[None, :], other=0).to(tl.float32)
    ui = tl.load(gu_ptr + row_off + N + on[None, :], mask=mm[:, None] & mn[None, :], other=0).to(tl.float32)
    g = gi * (sa[:, None] * sg[None, :])
    u = ui * (sa[:, None] * su[None, :])
    y = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    hi = tl.arange(0, BN)
    hs = tl.load(hsign_ptr + hi[:, None] * BN + hi[None, :])
    yr = tl.dot(y, hs, out_dtype=tl.float32)
    amax = tl.maximum(tl.max(tl.abs(yr), axis=1), 1e-12)
    sc = amax * (0.08838834764831845 / 127.0)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(yr * (127.0 / amax)[:, None]), -127.0, 127.0).to(tl.int8)
    tl.store(oq_ptr + om[:, None].to(tl.int64) * N + on[None, :], q, mask=mm[:, None] & mn[None, :])
    tl.store(os_ptr + om * (N // 128) + pn, sc, mask=mm)


def main():
    out = {"attn": {}, "mlp_int_mm": {}, "mlp_int_mm_c": {}}
    print("=== 1) BF16 SDPA vs SageAttention2 (6x layers total) ===")
    for B, T in [(32, 256), (8, 512), (1, 4096)]:
        q = torch.randn((B, 8, T, 256), device="cuda", dtype=torch.bfloat16) * 0.2
        k = torch.randn((B, 2, T, 256), device="cuda", dtype=torch.bfloat16) * 0.2
        v = torch.randn((B, 2, T, 256), device="cuda", dtype=torch.bfloat16) * 0.2
        t_sdpa = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=0.0625))
        t_sage = bench(lambda: sage_attn_prefill_gqa(q, k, v))
        out["attn"][f"{B}x{T}"] = dict(sdpa_ms=round(t_sdpa, 4), sage_ms=round(t_sage, 4), x6_delta=round((t_sdpa - t_sage) * 6, 3))
        print(f"  {B}x{T:4d}: sdpa={t_sdpa:.4f} ms  sage={t_sage:.4f} ms  6L_delta={((t_sdpa - t_sage)*6):+.3f} ms", flush=True)
        del q, k, v
        torch.cuda.empty_cache()

    print("\n=== 2) MLP gate+up (M=4096, 7168x1024): g128 fused vs int_mm + epilogue ===")
    M, K, N = 4096, 1024, 3584
    aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    sa_g = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
    wgq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wuq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wguq = torch.cat([wgq, wuq], dim=0).contiguous()
    wgu_t = wguq.t()
    sg_p = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
    su_p = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    hsign = h.to(torch.bfloat16).contiguous()
    oq = torch.empty((M, N), device="cuda", dtype=torch.int8)
    osc = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
    sar = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
    sgr = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
    sur = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01

    t_fused = bench(lambda: w8a8_g128_mlp_swiglu_h128_q8(aq, sa_g, wgq, sg_p, wuq, su_p, hsign, oq, osc))
    out["mlp_int_mm"]["fused_g128"] = round(t_fused, 4)
    print(f"  fused_g128: {t_fused:.4f} ms", flush=True)
    for ch in (256, 512, 1024):
        tmp = torch.empty((ch, 2 * N), device="cuda", dtype=torch.int32)
        t_mm = bench(lambda: [torch._int_mm(aq[i:i+ch], wgu_t, out=tmp) for i in range(0, M, ch)])
        t_tot = bench(lambda: [
            (torch._int_mm(aq[i:i+ch], wgu_t, out=tmp),
             _i32_swiglu_h128_q8_kernel[(triton.cdiv(ch, 32), N // 128)](
                 tmp, sar[i:i+ch], sgr, sur, hsign, oq[i:i+ch], osc[i:i+ch], ch, N, BM=32, BN=128, num_warps=4, num_stages=2
             ))
            for i in range(0, M, ch)
        ])
        out["mlp_int_mm_c"][f"c{ch}"] = dict(mm_only=round(t_mm, 4), mm_plus_ep=round(t_tot, 4))
        print(f"  int_mm c={ch:4d}: mm_only={t_mm:.4f} ms  mm+ep={t_tot:.4f} ms", flush=True)

    # Also test split gate/up _int_mm (writes [ch, 3584] instead of [ch, 7168] -> half L2!)
    tmp1 = torch.empty((512, 2 * N), device="cuda", dtype=torch.int32)
    t_ep_only = bench(lambda: _i32_swiglu_h128_q8_kernel[(512 // 32, N // 128)](tmp1, sar[:512], sgr, sur, hsign, oq[:512], osc[:512], 512, N, BM=32, BN=128, num_warps=4, num_stages=2))
    print(f"  ep_only c=512 (x8={t_ep_only*8:.4f}): {t_ep_only:.4f} ms", flush=True)
    out["mlp_int_mm"]["ep_c512_x8"] = round(t_ep_only * 8, 4)

    Path("experiments/results/stage34/bench_s34_quick.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
