"""Compare accuracy (single-quant, NO double-quant!) of:
  1) g128 + no_sage_512 (exact nt B1)
  2) i8_g512 + no_sage_512 (H_512 on K=1024/2048/3584, prefill only!)
  3) i8_row_h1024 + no_sage_512 (H_1024 on K=1024, H_2048 on K=2048, H_512/H_128 on K=3584, prefill only!)
  4) i8_g512 speed vs i8_row speed vs g128 speed at M=4096
Also test improved _refine_scale delta grid on g128!
"""
import json
import sys
from pathlib import Path
from statistics import median
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = Path("experiments/.build/s32")
CAND = ROOT / "s32_cand_nt"  # W8 everywhere on B1 (strongest B1 margin on L40S!)
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(CAND))

from gdnbench import load_dims, load_submission
from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
from gdnbench.weights import load_weights
from quant_gemm import w8a8_g128_gemm, w8a8_g128_mlp_swiglu_h128_q8


def make_h(n, device):
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    k = 1
    while k < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        k *= 2
    return (h * (n ** -0.5)).contiguous()


def bench(fn, warmup=4, reps=12):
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
def _w8a8_g512_gemm_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    NG_PER_S: tl.constexpr,  # 4 for g512 with BK=128, 2 for g256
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
    acc_f = tl.zeros((BM, BN), dtype=tl.float32)
    n_k = K // BK
    n_s = K // (BK * NG_PER_S)
    a_p = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_p = b_ptr + offs_n[None, :] * K + offs_k[:, None]
    acc_i = tl.zeros((BM, BN), dtype=tl.int32)
    for kg in range(0, n_k):
        a = tl.load(a_p)
        b = tl.load(b_p)
        acc_i = tl.dot(a, b, acc=acc_i, out_dtype=tl.int32)
        a_p += BK
        b_p += BK
        if (kg & (NG_PER_S - 1)) == (NG_PER_S - 1):
            sg = kg // NG_PER_S
            sa = tl.load(sa_ptr + offs_m * n_s + sg)
            sb = tl.load(sb_ptr + offs_n * n_s + sg)
            acc_f += acc_i.to(tl.float32) * (sa[:, None] * sb[None, :])
            acc_i = tl.zeros((BM, BN), dtype=tl.int32)
    co = offs_m[:, None] * N + offs_n[None, :]
    if ADD_RES:
        acc_f = acc_f.to(tl.bfloat16).to(tl.float32) + tl.load(c_ptr + co).to(tl.float32)
    tl.store(c_ptr + co, acc_f.to(tl.bfloat16))


@triton.jit
def _w8a8_g512_mlp_fused_kernel(
    a_ptr, sa_ptr, wg_ptr, sg_ptr, wu_ptr, su_ptr, hsign_ptr, oq_ptr, os_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NG_PER_S: tl.constexpr,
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
    n_k = K // BK
    n_s = K // (BK * NG_PER_S)
    fg = tl.zeros((BM, BN), dtype=tl.float32)
    fu = tl.zeros((BM, BN), dtype=tl.float32)
    ig = tl.zeros((BM, BN), dtype=tl.int32)
    iu = tl.zeros((BM, BN), dtype=tl.int32)
    a_p = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    wg_p = wg_ptr + offs_n[None, :] * K + offs_k[:, None]
    wu_p = wu_ptr + offs_n[None, :] * K + offs_k[:, None]
    for kg in range(0, n_k):
        a = tl.load(a_p)
        ig = tl.dot(a, tl.load(wg_p), acc=ig, out_dtype=tl.int32)
        iu = tl.dot(a, tl.load(wu_p), acc=iu, out_dtype=tl.int32)
        a_p += BK
        wg_p += BK
        wu_p += BK
        if (kg & (NG_PER_S - 1)) == (NG_PER_S - 1):
            sg_i = kg // NG_PER_S
            sa = tl.load(sa_ptr + offs_m * n_s + sg_i)
            sg = tl.load(sg_ptr + offs_n * n_s + sg_i)
            su = tl.load(su_ptr + offs_n * n_s + sg_i)
            fg += ig.to(tl.float32) * (sa[:, None] * sg[None, :])
            fu += iu.to(tl.float32) * (sa[:, None] * su[None, :])
            ig = tl.zeros((BM, BN), dtype=tl.int32)
            iu = tl.zeros((BM, BN), dtype=tl.int32)
    val_bf = (fg * tl.sigmoid(fg) * fu).to(tl.bfloat16)
    hi = tl.arange(0, BN)
    hs = tl.load(hsign_ptr + hi[:, None] * BN + hi[None, :])
    vr = tl.dot(val_bf, hs, out_dtype=tl.float32)
    amax = tl.maximum(tl.max(tl.abs(vr), axis=1), 1e-12)
    sc = amax * (0.08838834764831845 / 127.0)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(vr * (127.0 / amax)[:, None]), -127.0, 127.0).to(tl.int8)
    tl.store(oq_ptr + offs_m[:, None] * N + offs_n[None, :], q)
    tl.store(os_ptr + offs_m * (N // 128) + pid_n, sc)


def bench_g512():
    M = 4096
    print("=== M=4096 g128 vs g256 vs g512 vs i8_row (Triton pure int32 inner loops) ===")
    for N, K, r in [(8192, 1024, False), (5120, 1024, False), (1024, 2048, True), (1024, 3584, True)]:
        aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        c = torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
        sa128 = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
        sb128 = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
        t_128 = bench(lambda: w8a8_g128_gemm(aq, sa128, bq, sb128, c, add_res=r))
        res = {"g128": round(t_128, 4)}
        for grp in (256, 512):
            if K % grp != 0:
                continue
            ng = grp // 128
            sa = torch.rand((M, K // grp), device="cuda", dtype=torch.float32) * 0.01
            sb = torch.rand((N, K // grp), device="cuda", dtype=torch.float32) * 0.01
            bm, bn, nw, ns = (64, 128, 4, 3) if N >= 5120 else (128, 64, 4, 3)
            g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
            t = bench(lambda: _w8a8_g512_gemm_kernel[g](aq, sa, bq, sb, c, M, N, K, BM=bm, BN=bn, BK=128, NG_PER_S=ng, ADD_RES=r, num_warps=nw, num_stages=ns))
            res[f"g{grp}"] = round(t, 4)
        print(f"  {N}x{K} r={int(r)}: {res}", flush=True)

    # MLP 3584x1024
    K, N = 1024, 3584
    aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    wg = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    wu = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    sa128 = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
    sg128 = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
    su128 = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    hsign = h.to(torch.bfloat16).contiguous()
    oq = torch.empty((M, N), device="cuda", dtype=torch.int8)
    osc = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
    mres = {"g128_w8s2": round(bench(lambda: w8a8_g128_mlp_swiglu_h128_q8(aq, sa128, wg, sg128, wu, su128, hsign, oq, osc)), 4)}
    for grp in (256, 512, 1024):
        ng = grp // 128
        sa = torch.rand((M, K // grp), device="cuda", dtype=torch.float32) * 0.01
        sg = torch.rand((N, K // grp), device="cuda", dtype=torch.float32) * 0.01
        su = torch.rand((N, K // grp), device="cuda", dtype=torch.float32) * 0.01
        g = (triton.cdiv(M, 64) * (N // 128),)
        t2 = bench(lambda: _w8a8_g512_mlp_fused_kernel[g](aq, sa, wg, sg, wu, su, hsign, oq, osc, M, N, K, BM=64, BN=128, BK=128, NG_PER_S=ng, num_warps=8, num_stages=2))
        t3 = bench(lambda: _w8a8_g512_mlp_fused_kernel[g](aq, sa, wg, sg, wu, su, hsign, oq, osc, M, N, K, BM=64, BN=128, BK=128, NG_PER_S=ng, num_warps=8, num_stages=3))
        mres[f"g{grp}_w8s2"] = round(t2, 4)
        mres[f"g{grp}_w8s3"] = round(t3, 4)
    print(f"  MLP 3584x1024: {mres}", flush=True)


def iter_s32_and_dev():
    tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    for i, (p, c) in enumerate(load_test_set()):
        yield i, "dev", p, c[:, :-1], True
    idx = len(load_test_set())
    for bc in make_test_set([tokens], [(1, t, 256) for t in (64, 192, 384, 512)], seed=4201)["batches"]:
        yield idx, "b1_stress", torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False
        idx += 1
    for bc in json.loads(Path("experiments/heldout32.json").read_text())["batches"]:
        yield idx, "b1_stress_2", torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False
        idx += 1
    for seed in (810, 1234, 2025, 31415):
        for bc in make_test_set([tokens], [(32, 256, 96)], seed=seed)["batches"]:
            yield idx, f"s32_{seed}", torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False
            idx += 1


@torch.no_grad()
def test_acc():
    dims = load_dims()
    weights = load_weights()
    cases = list(iter_s32_and_dev())
    sub = load_submission(str(CAND))
    bb_mod = sys.modules[sub.backbone.__module__]
    h128 = make_h(128, torch.device("cuda"))
    h512 = make_h(512, torch.device("cuda"))
    h1024 = make_h(1024, torch.device("cuda"))
    h2048 = make_h(2048, torch.device("cuda"))

    def run_cfg(label, grp_mode, refine_wide=False):
        src = (CAND / "backbone.py").read_text()
        src = src.replace("use_sage = T >= 128", "use_sage = T > 512", 1)
        if refine_wide:
            src = src.replace(
                "for delta in (-1., -0.5, 0., 0.5, 1., 1.5, 2.):",
                "for delta in (-2., -1.5, -1., -0.5, 0., 0.5, 1., 1.5, 2., 3., 4., 5., 6., 8.):",
            )
        ns = dict(bb_mod.__dict__)
        exec(src, ns)
        bb = ns["Backbone"](weights, dims)
        refine = ns["_refine_scale"]

        if grp_mode != "g128":
            w_map = {}
            def pack_w(raw_w):
                N, K = raw_w.shape
                if grp_mode == "g512":
                    bh, grp = 512, 512
                elif grp_mode == "g256":
                    bh, grp = 256 if K % 256 == 0 else 128, 256 if K % 256 == 0 else 128
                else:  # "row_h1024"
                    bh = 1024 if K == 1024 else (2048 if K == 2048 else 512)
                    grp = K
                h = {128: h128, 256: make_h(256, bb.device) if bh == 256 else None, 512: h512, 1024: h1024, 2048: h2048}[bh]
                wr = (raw_w.float().view(N, K // bh, bh) @ h).view(N, K // grp, grp)
                sc = refine(wr, 127)
                q = (wr / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(N, K)
                return (q, sc, bh, grp)
            for i, L in enumerate(bb.layers):
                p = f"layers.{i}."
                w_map[L["wg_q"].data_ptr()] = pack_w(weights[p + "mlp.gate_proj.weight"])
                w_map[L["wu_q"].data_ptr()] = pack_w(weights[p + "mlp.up_proj.weight"])
                w_map[L["w_dn_q"].data_ptr()] = pack_w(weights[p + "mlp.down_proj.weight"])
                if L["type"] == "linear_attention":
                    q = p + "linear_attn."
                    w_map[L["w_qkvz_q"].data_ptr()] = pack_w(torch.cat([weights[q + "in_proj_qkv.weight"], weights[q + "in_proj_z.weight"]], 0))
                    w_map[L["w_out_q"].data_ptr()] = pack_w(weights[q + "out_proj.weight"])
                else:
                    q = p + "self_attn."
                    w_map[L["w_qkv_q"].data_ptr()] = pack_w(torch.cat([weights[q + "q_proj.weight"], weights[q + "k_proj.weight"], weights[q + "v_proj.weight"]], 0))
                    w_map[L["w_o_q"].data_ptr()] = pack_w(weights[q + "o_proj.weight"])

            h256 = make_h(256, bb.device) if grp_mode == "g256" else None
            hdict = {128: h128, 256: h256, 512: h512, 1024: h1024, 2048: h2048}

            def quant_act_single(aq, asc, bh, grp):
                # Reconstruct from g128 only as proxy; note slightly pessimistic on g512/row!
                M, K = aq.shape
                h = hdict[bh]
                # Chunk along M to stay well inside 6GB VRAM on RTX 4050
                qr_out = torch.empty((M, K), device=aq.device, dtype=torch.int8)
                sc_out = torch.empty((M, K // grp), device=aq.device, dtype=torch.float32)
                for s0 in range(0, M, 512):
                    s1 = min(s0 + 512, M)
                    m = s1 - s0
                    af = aq[s0:s1].float().view(m, K // 128, 128) * asc[s0:s1].unsqueeze(-1)
                    if bh != 128:
                        af = (af @ h128).view(m, K // bh, bh) @ h
                    ag = af.view(m, K // grp, grp)
                    sc = ag.abs().amax(-1).clamp_min(1e-12) / 127.0
                    qr_out[s0:s1] = (ag / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(m, K)
                    sc_out[s0:s1] = sc
                return qr_out, sc_out

            def _gemm(aq, asc, bq, bsc, out, add_res=False):
                qr, wsc, bh, grp = w_map[bq.data_ptr()]
                aqr, sa = quant_act_single(aq, asc, bh, grp)
                M, K = aqr.shape
                N = qr.shape[0]
                if grp == K:
                    for s0 in range(0, M, 512):
                        s1 = min(s0 + 512, M)
                        mm = torch._int_mm(aqr[s0:s1], qr.t()).float() if (s1 - s0) > 16 else (aqr[s0:s1].float() @ qr.float().t())
                        y = mm * (sa[s0:s1] * wsc.t())
                        if add_res:
                            y = y.to(torch.bfloat16).float() + out[s0:s1].float()
                        out[s0:s1].copy_(y.to(torch.bfloat16))
                else:
                    ng = grp // 128
                    bm, bn, nw, ns = (64, 128, 4, 3) if N >= 5120 else (128, 64, 4, 3)
                    g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                    _w8a8_g512_gemm_kernel[g](aqr, sa, qr, wsc, out, M, N, K, BM=bm, BN=bn, BK=128, NG_PER_S=ng, ADD_RES=add_res, num_warps=nw, num_stages=ns)
                return out

            def _mlp(aq, asc, wgq, wgsc, wuq, wusc, hsign, oq, osc):
                gr, gsc, bh, grp = w_map[wgq.data_ptr()]
                ur, usc, _, _ = w_map[wuq.data_ptr()]
                aqr, sa = quant_act_single(aq, asc, bh, grp)
                M, K = aqr.shape
                N = gr.shape[0]
                for s0 in range(0, M, 512):
                    s1 = min(s0 + 512, M)
                    m = s1 - s0
                    if grp == K:
                        mg = torch._int_mm(aqr[s0:s1], gr.t()).float() if m > 16 else (aqr[s0:s1].float() @ gr.float().t())
                        mu = torch._int_mm(aqr[s0:s1], ur.t()).float() if m > 16 else (aqr[s0:s1].float() @ ur.float().t())
                        g = mg * (sa[s0:s1] * gsc.t())
                        u = mu * (sa[s0:s1] * usc.t())
                    else:
                        a_f = aqr[s0:s1].float().view(m, K // grp, grp) * sa[s0:s1].unsqueeze(-1)
                        gf = gr.float().view(N, K // grp, grp) * gsc.unsqueeze(-1)
                        uf = ur.float().view(N, K // grp, grp) * usc.unsqueeze(-1)
                        g = a_f.view(m, K) @ gf.view(N, K).t()
                        u = a_f.view(m, K) @ uf.view(N, K).t()
                    y = F.silu(g) * u
                    yr = (y.view(m, -1, 128) @ h128)
                    sc = yr.abs().amax(-1).clamp_min(1e-12) / 127.0
                    oq[s0:s1].copy_((yr / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(m, N))
                    osc[s0:s1].copy_(sc)
                return oq, osc

            bb._prefill_chunk.__globals__["w8a8_g128_gemm"] = _gemm
            bb._prefill_chunk.__globals__["w8a8_g128_mlp_swiglu_h128_q8"] = _mlp

        stats = {}
        for i, name, p, c, pre in cases:
            bb._release_workspace()
            data = torch.load(ROOT / f"ref{i}.pt", map_location="cpu", weights_only=True, mmap=True)
            y = bb.prefill(p, p.shape[1] + c.shape[1] + int(pre))
            for j in range(len(data)):
                if j >= int(pre):
                    y = bb.decode(c[:, j - int(pre)])
                ok, _, kl, fin = _compare(data[j].cuda(), y, dims.vocab)
                assert fin
                r = stats.setdefault(name, [0, 0, 0.0])
                r[0] += len(ok)
                r[1] += int((~ok).sum())
                r[2] += float(kl.sum())
            del data, y
        bb._release_workspace()
        del bb
        torch.cuda.empty_cache()
        rep = {k: dict(n=n, misses=e, top1=1.0 - e / n, kl=kls / n, passed=(1.0 - e / n >= 0.984 and kls / n <= 0.005)) for k, (n, e, kls) in stats.items()}
        all_ok = all(v["passed"] for v in rep.values())
        print(f"{label:24s} {'PASS' if all_ok else 'FAIL'}  " + " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in rep.items()), flush=True)
        return dict(all_passed=all_ok, groups=rep)

    res = {}
    res["g128_nt_ns"] = run_cfg("g128_nt_ns", "g128", False)
    res["g128_nt_ns_refwide"] = run_cfg("g128_nt_ns_refwide", "g128", True)
    res["g512_nt_ns"] = run_cfg("g512_nt_ns", "g512", False)
    res["row_h1024_nt_ns"] = run_cfg("row_h1024_nt_ns", "row_h1024", False)
    Path("experiments/results/stage34/g512_vs_row_acc.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    bench_g512()
    test_acc()
