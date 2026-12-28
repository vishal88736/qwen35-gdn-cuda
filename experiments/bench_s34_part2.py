"""Microbench Stage 34 Part 2 (exact model shapes!):
1) M=4096 body GEMMs: cur_g128 vs g128_128x64_even vs i8_row_triton vs torch._int_mm (c=256/512/1024/4096)
2) M=4096 MLP gate+up fused (7168x1024): g128_fused vs i8_row_fused (pure int32 acc!)
3) M=4096 gdn_prefill 8x512 config sweep (orig bt32 w8 s3 vs w4 s3 / w8 s2 / bt64 / bv32)
"""
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path.cwd() / "experiments/.build/s32/s32_cand_e8_nt"))
from quant_gemm import w8a8_g128_gemm, w8a8_g128_mlp_swiglu_h128_q8
from gdn_prefill import _gdn_kkt_kernel, _solve_lib
from gdn_fused_epilogue import _gdn_scan_gated_q8_bt16_kernel, make_h64_sign_bf16
import ctypes
from gdnbench.cuda import ptr, stream


def bench(fn, warmup=5, reps=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return median(ts)


@triton.jit
def _i8_row_gemm_even_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak, stride_bn, stride_bk, stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ADD_RES: tl.constexpr = False, GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_grp = GROUP_M * num_n
    gid = pid // num_grp
    first_m = gid * GROUP_M
    gsz = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsz)
    pid_n = (pid % num_grp) // gsz
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    a_p = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_p = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
    for _ in range(0, K // BK):
        a = tl.load(a_p)
        b = tl.load(b_p)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
        a_p += BK * stride_ak
        b_p += BK * stride_bk
    sa = tl.load(sa_ptr + offs_m)
    sb = tl.load(sb_ptr + offs_n)
    out = acc.to(tl.float32) * (sa[:, None] * sb[None, :])
    co = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if ADD_RES:
        out = out.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co).to(tl.float32)
    tl.store(c_ptr + co, out.to(tl.bfloat16))


@triton.jit
def _i8_row_mlp_swiglu_h128_q8_kernel(
    a_ptr, sa_ptr, wg_ptr, sg_ptr, wu_ptr, su_ptr, hsign_ptr, oq_ptr, os_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_grp = GROUP_M * num_n
    gid = pid // num_grp
    first_m = gid * GROUP_M
    gsz = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsz)
    pid_n = (pid % num_grp) // gsz
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc_g = tl.zeros((BM, BN), dtype=tl.int32)
    acc_u = tl.zeros((BM, BN), dtype=tl.int32)
    a_p = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    wg_p = wg_ptr + offs_n[None, :] * K + offs_k[:, None]
    wu_p = wu_ptr + offs_n[None, :] * K + offs_k[:, None]
    for _ in range(0, K // BK):
        a = tl.load(a_p)
        acc_g = tl.dot(a, tl.load(wg_p), acc=acc_g, out_dtype=tl.int32)
        acc_u = tl.dot(a, tl.load(wu_p), acc=acc_u, out_dtype=tl.int32)
        a_p += BK
        wg_p += BK
        wu_p += BK
    sa = tl.load(sa_ptr + offs_m)
    sg = tl.load(sg_ptr + offs_n)
    su = tl.load(su_ptr + offs_n)
    g = acc_g.to(tl.float32) * (sa[:, None] * sg[None, :])
    u = acc_u.to(tl.float32) * (sa[:, None] * su[None, :])
    val_bf = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    hi = tl.arange(0, BN)
    hs = tl.load(hsign_ptr + hi[:, None] * BN + hi[None, :])
    vr = tl.dot(val_bf, hs, out_dtype=tl.float32)
    amax = tl.maximum(tl.max(tl.abs(vr), axis=1), 1e-12)
    sc = amax * (0.08838834764831845 / 127.0)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(vr * (127.0 / amax)[:, None]), -127.0, 127.0).to(tl.int8)
    tl.store(oq_ptr + offs_m[:, None] * N + offs_n[None, :], q)
    tl.store(os_ptr + offs_m * (N // 128) + pid_n, sc)


@triton.jit
def _scale_res_i32_bf16_vec(x_ptr, sa_ptr, sb_ptr, out_ptr, M, N, ADD_RES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    sa = tl.load(sa_ptr + om)
    sb = tl.load(sb_ptr + on)
    off = om[:, None].to(tl.int64) * N + on[None, :]
    x = tl.load(x_ptr + off).to(tl.float32)
    y = x * (sa[:, None] * sb[None, :])
    if ADD_RES:
        y = y.to(tl.bfloat16).to(tl.float32) + tl.load(out_ptr + off).to(tl.float32)
    tl.store(out_ptr + off, y.to(tl.bfloat16))


def main():
    out = {"gemm_m4096": {}, "mlp_m4096": {}, "gdn_8x512": {}}
    M = 4096
    for N, K, r in [(8192, 1024, False), (5120, 1024, False), (1024, 2048, True), (1024, 3584, True)]:
        aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        sa_g = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
        sb_g = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
        sa_r = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
        sb_r = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
        c = torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
        row = {"cur_g128": round(bench(lambda: w8a8_g128_gemm(aq, sa_g, bq, sb_g, c, add_res=r)), 4)}
        for bm, bn, bk, nw, ns in [(128, 64, 128, 4, 3), (64, 128, 128, 4, 3), (128, 128, 64, 8, 3), (128, 128, 128, 8, 3), (64, 128, 64, 4, 4)]:
            g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
            try:
                t = bench(lambda: _i8_row_gemm_even_kernel[g](
                    aq, sa_r, bq, sb_r, c, M, N, K, K, 1, K, 1, N, 1,
                    BM=bm, BN=bn, BK=bk, ADD_RES=r, num_warps=nw, num_stages=ns,
                ), warmup=3, reps=10)
                row[f"i8r_{bm}x{bn}x{bk}_w{nw}s{ns}"] = round(t, 4)
            except Exception:
                pass
        # torch._int_mm with single call when N<=2048
        ch = 512 if N >= 5120 else 4096
        tmp = torch.empty((ch, N), device="cuda", dtype=torch.int32)
        bt = bq.t()
        row[f"imm_c{ch}_only"] = round(bench(lambda: [torch._int_mm(aq[i:i+ch], bt, out=tmp) for i in range(0, M, ch)]), 4)
        row[f"imm_c{ch}_ep"] = round(bench(lambda: [
            (torch._int_mm(aq[i:i+ch], bt, out=tmp),
             _scale_res_i32_bf16_vec[(ch // 8, N // 128)](tmp, sa_r[i:i+ch], sb_r, c[i:i+ch], ch, N, ADD_RES=r, BM=8, BN=128, num_warps=4))
            for i in range(0, M, ch)
        ]), 4)
        out["gemm_m4096"][f"{N}x{K}_r{int(r)}"] = row
        best_tr = min((v, k) for k, v in row.items() if k.startswith("i8r_"))
        print(f"GEMM {N}x{K} r={int(r)}: cur_g128={row['cur_g128']:.4f}  best_i8r={best_tr[1]}:{best_tr[0]:.4f}  imm_only={row[f'imm_c{ch}_only']:.4f}  imm+ep={row[f'imm_c{ch}_ep']:.4f}", flush=True)

    # MLP gate+up fused (M=4096, N=3584, K=1024)
    K, N = 1024, 3584
    aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    wg = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wu = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    sa_g = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
    sg_p = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
    su_p = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
    sa_r = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
    sg_r = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
    su_r = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    hsign = h.to(torch.bfloat16).contiguous()
    oq = torch.empty((M, N), device="cuda", dtype=torch.int8)
    osc = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
    mrow = {"cur_g128_fused": round(bench(lambda: w8a8_g128_mlp_swiglu_h128_q8(aq, sa_g, wg, sg_p, wu, su_p, hsign, oq, osc)), 4)}
    for bm, bk, nw, ns in [(64, 128, 8, 2), (64, 128, 8, 3), (64, 128, 4, 3), (64, 64, 4, 4), (64, 64, 8, 3), (128, 64, 8, 2)]:
        g = (triton.cdiv(M, bm) * (N // 128),)
        try:
            t = bench(lambda: _i8_row_mlp_swiglu_h128_q8_kernel[g](
                aq, sa_r, wg, sg_r, wu, su_r, hsign, oq, osc, M, N, K,
                BM=bm, BN=128, BK=bk, num_warps=nw, num_stages=ns,
            ), warmup=3, reps=10)
            mrow[f"i8r_{bm}x128x{bk}_w{nw}s{ns}"] = round(t, 4)
        except Exception as e:
            mrow[f"i8r_{bm}x128x{bk}_w{nw}s{ns}"] = str(e)[:40]
    out["mlp_m4096"] = mrow
    print(f"MLP 3584x1024: {mrow}", flush=True)

    # GDN 8x512 config sweep
    B, T = 8, 512
    qkv = torch.randn((B, T, 6144), device="cuda", dtype=torch.bfloat16) * 0.2
    a = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16) * 0.5
    b = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16) * 0.5
    al = -torch.ones((16,), device="cuda", dtype=torch.float32)
    dt = torch.zeros((16,), device="cuda", dtype=torch.float32)
    pk = torch.randn((B * T, 8192), device="cuda", dtype=torch.bfloat16) * 0.2
    nw_t = torch.ones((128,), device="cuda", dtype=torch.float32)
    h64 = make_h64_sign_bf16(torch.device("cuda"), torch.bfloat16)
    oq2 = torch.empty((B * T, 2048), device="cuda", dtype=torch.int8)
    osc2 = torch.empty((B * T, 16), device="cuda", dtype=torch.float32)
    S = torch.empty((B, 16, 128, 128), device="cuda", dtype=torch.float16)
    for BT, nw, ns in [(32, 8, 3), (32, 8, 2), (32, 4, 3), (32, 4, 2), (16, 4, 2)]:
        NT = triton.cdiv(T, BT)
        nc = B * 16 * NT
        A = torch.empty((nc, BT, BT), device="cuda", dtype=torch.bfloat16)
        gc = torch.empty((nc, BT), device="cuda", dtype=torch.float32)
        beta = torch.empty((nc, BT), device="cuda", dtype=torch.float32)
        _gdn_kkt_kernel[(NT, B * 16)](qkv, a, b, al, dt, A, gc, beta, T, NT, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1), H=16, D=128, BT=BT, num_warps=2, num_stages=2)
        if BT == 32:
            _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
        else:
            _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
        t = bench(lambda: _gdn_scan_gated_q8_bt16_kernel[(B * 16,)](
            qkv, A, gc, beta, pk, nw_t, h64, oq2, osc2, S, T, NT,
            qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16,
            z_off=6144, eps=1e-6, H=16, D=128, BT=BT, BV=64, num_warps=nw, num_stages=ns,
        ))
        out["gdn_8x512"][f"bt{BT}_w{nw}_s{ns}"] = round(t, 4)
    print(f"GDN 8x512 scan: {out['gdn_8x512']}", flush=True)
    Path("experiments/results/stage34/bench_s34_part2.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
