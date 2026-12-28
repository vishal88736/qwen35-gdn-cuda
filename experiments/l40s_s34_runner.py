"""Single-session Modal L40S Stage 34 runner (executes inside /root/handout).

Strictly labels all results as NVIDIA L40S (never L4). Preserves partial results after every step.
Runs:
1. GPU/toolchain verification (asserts NVIDIA L40S >= 40 GB, prints torch/cuda/nvcc/triton).
2. Full private-weight evaluate.py (58/58 kernel checks + 4 dev E2E scenarios) for all 4 builds.
3. 7-group accuracy gate (dev, b1_stress, b1_stress_2 [heldout32.json], s32_810/1234/2025/31415)
   checkpointed BEFORE paired timing so L40S gate truth is guaranteed on all candidates.
4. Paired interleaved timing on all 5 final scored shapes + 1x512x32 + 32x256x32.
5. Focused L40S microbenches (i8_row vs g128 M=4096/32768, SDPA vs Sage, flush grid 256 vs 512,
   d1 WARPS=8 vs 4 for N=1024) + long 1x4096+32 & 8x512+8 parity vs BF16 reference.
"""
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

HERE = Path("/root/handout")
CAND_ROOT = Path("/root/candidates")
OUT_PATH = Path("/tmp/l40s_stage34.json")


def save_partial(report):
    report["wall_seconds"] = round(time.time() - report["_t0"], 1)
    clean = {k: v for k, v in report.items() if k != "_t0"}
    OUT_PATH.write_text(json.dumps(clean, indent=2, default=str))


def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)


def verify_l40s():
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[env] nvidia-smi: {info}", flush=True)
    name_part = info.split(",")[0].strip().upper()
    mem_mib = int(info.split(",")[2].strip().split()[0])
    if "L40S" not in name_part or mem_mib < 40000:
        raise RuntimeError(f"Expected NVIDIA L40S >= 40GB, got: {info!r}")
    nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True).strip().splitlines()[-1]
    p = torch.cuda.get_device_properties(0)
    import triton
    return dict(
        label="NVIDIA L40S (NOT L4)",
        nvidia_smi=info,
        nvcc=nvcc_out,
        gpu=p.name,
        sms=p.multi_processor_count,
        vram_mb=round(p.total_memory / 1048576, 1),
        l2_mb=round(p.L2_cache_size / 1048576, 1),
        cc=f"{p.major}.{p.minor}",
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
    )


def unload_cand_modules(sub_dir: Path):
    resolved = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(resolved):
            del sys.modules[k]


def iter_cases():
    from gdnbench.e2e_bench import load_test_set, make_test_set
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text())["token_ids"]
    for p, c in load_test_set():
        yield "dev", p, c[:, :-1], True

    def emit(name, batches):
        for bc in batches:
            yield name, torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False

    yield from emit("b1_stress", make_test_set([tokens], [(1, t, 256) for t in (64, 192, 384, 512)], seed=4201)["batches"])
    yield from emit("b1_stress_2", json.loads((HERE / "experiments/heldout32.json").read_text())["batches"])
    for seed in (810, 1234, 2025, 31415):
        yield from emit(f"s32_{seed}", make_test_set([tokens], [(32, 256, 96)], seed=seed)["batches"])


@torch.no_grad()
def run_gate_all(cands: list[str], report):
    from gdnbench import baseline_slots, load_dims, load_submission
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    cases = list(iter_cases())
    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    refs = []
    for name, p, c, pre in cases:
        y = ref_bb.prefill(p, p.shape[1] + c.shape[1] + int(pre))
        buf = torch.empty((c.shape[1] + int(pre), len(p), dims.vocab), dtype=y.dtype, device="cpu")
        for j in range(len(buf)):
            if j >= int(pre):
                y = ref_bb.decode(c[:, j - int(pre)])
            buf[j].copy_(y)
        refs.append(buf)
        ref_bb.cache = None
    del ref_bb
    gc.collect()
    torch.cuda.empty_cache()

    for nm in cands:
        if time.time() - report["_t0"] > 840:
            report["errors"][f"gate_{nm}"] = "skipped_time_budget"
            break
        try:
            sub_dir = CAND_ROOT / nm
            m = load_submission(str(sub_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
            meta = dict(has_i8r=("w_qkvz_rq" in m.layers[0]), has_proj6=("proj6" in m.layers[12]))
            print(f"[gate] loaded {nm} {meta}", flush=True)
            stats = {}
            for (name, p, c, pre), rbuf in zip(cases, refs):
                m._release_workspace()
                y = m.prefill(p, p.shape[1] + c.shape[1] + int(pre))
                for j in range(len(rbuf)):
                    if j >= int(pre):
                        y = m.decode(c[:, j - int(pre)])
                    ok, _, kl, fin = _compare(rbuf[j].cuda(), y, dims.vocab)
                    assert fin, f"non-finite logits on {nm} {name} j={j}"
                    r = stats.setdefault(name, [0, 0, 0.0])
                    r[0] += len(ok)
                    r[1] += int((~ok).sum())
                    r[2] += float(kl.sum())
            m._release_workspace()
            del m
            unload_cand_modules(sub_dir)
            gc.collect()
            torch.cuda.empty_cache()
            rep = {}
            for name, (n, e, k) in stats.items():
                rep[name] = dict(n=n, misses=e, top1=1.0 - e / n, kl=k / n, passed=(1.0 - e / n >= 0.984 and k / n <= 0.005))
            all_ok = all(v["passed"] for v in rep.values())
            report["gate"][nm] = dict(all_passed=all_ok, meta=meta, groups=rep)
            save_partial(report)
            summary = " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in rep.items())
            print(f"[gate] {nm:24s} {'PASS' if all_ok else 'FAIL'}  {summary}", flush=True)
        except Exception as e:
            report["errors"][f"gate_{nm}"] = repr(e)
            print(f"[ERROR] gate {nm}: {e}", flush=True)
            save_partial(report)
    del refs, weights
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_paired_pairs(pairs: list[tuple[str, str]], report):
    from gdnbench import load_dims, load_submission
    from gdnbench.weights import load_weights

    dims = load_dims()
    weights = load_weights()
    shapes = [
        ("1x4096x0", 1, 4096, 0, 2, 5),
        ("8x512x0", 8, 512, 0, 2, 5),
        ("8x4096x0", 8, 4096, 0, 2, 4),
        ("1x512x32", 1, 512, 32, 2, 5),
        ("1x4096x32", 1, 4096, 32, 2, 5),
        ("32x256x32", 32, 256, 32, 2, 5),
        ("64x1024x32", 64, 1024, 32, 2, 5),
    ]
    for b_nm, c_nm in pairs:
        if time.time() - report["_t0"] > 1030:
            report["errors"][f"paired_{b_nm}_vs_{c_nm}"] = "skipped_time_budget"
            break
        key = f"{b_nm}_vs_{c_nm}"
        report["paired"][key] = {}
        try:
            b_dir, c_dir = CAND_ROOT / b_nm, CAND_ROOT / c_nm
            bm = load_submission(str(b_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
            b_meta = dict(has_i8r=("w_qkvz_rq" in bm.layers[0]), has_proj6=("proj6" in bm.layers[12]))
            unload_cand_modules(b_dir)
            cm = load_submission(str(c_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
            c_meta = dict(has_i8r=("w_qkvz_rq" in cm.layers[0]), has_proj6=("proj6" in cm.layers[12]))
            unload_cand_modules(c_dir)
            print(f"\n[paired L40S] {key}  b={b_meta} c={c_meta}", flush=True)
            for lbl, B, T, steps, warmup, nreps in shapes:
                t_b, t_c = [], []
                for it in range(warmup + nreps):
                    g = torch.Generator(device="cuda").manual_seed(11400 + B + T + it)
                    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
                    ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
                    order = ("b", "c") if it % 2 == 0 else ("c", "b")
                    for who in order:
                        m = bm if who == "b" else cm
                        m._release_workspace()
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        if steps == 0:
                            torch.cuda.synchronize()
                            e0.record()
                            o = m.prefill(prompt, T)
                            e1.record()
                            e1.synchronize()
                        else:
                            m.prefill(prompt, T + steps)
                            m.decode(ids[0])
                            m.decode(ids[1])
                            m.prefill(prompt, T + steps)
                            torch.cuda.synchronize()
                            e0.record()
                            for tok in ids:
                                o = m.decode(tok)
                            e1.record()
                            e1.synchronize()
                        assert torch.isfinite(o).all()
                        if it >= warmup:
                            (t_b if who == "b" else t_c).append(e0.elapsed_time(e1))
                        m._release_workspace()
                mb, mc = median(t_b), median(t_c)
                report["paired"][key][lbl] = dict(
                    base_med=mb, base_mad=mad(t_b), cand_med=mc, cand_mad=mad(t_c),
                    speedup=mb / mc, wins=sum(c < b for b, c in zip(t_b, t_c)), reps=nreps,
                    base_times=t_b, cand_times=t_c,
                )
                print(f"  {lbl:12s} {mb:8.3f}±{mad(t_b):.3f} -> {mc:8.3f}±{mad(t_c):.3f}  sp={mb/mc:.4f}x  wins={sum(c < b for b, c in zip(t_b, t_c))}/{nreps}", flush=True)
                torch.cuda.empty_cache()
            del bm, cm
            gc.collect()
            torch.cuda.empty_cache()
            save_partial(report)
        except Exception as e:
            report["errors"][f"paired_{key}"] = repr(e)
            print(f"[ERROR] paired {key}: {e}", flush=True)
            save_partial(report)
    del weights
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_microbenches(cands: list[str], report):
    import triton
    from gdnbench.cuda import load_cuda, ptr, stream
    from gdnbench import baseline_slots, load_dims, load_submission
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from gdnbench.weights import load_weights

    cand_dir = CAND_ROOT / "s34_i8r_nt_ns_n1024"
    sys.path.insert(0, str(cand_dir))
    from quant_gemm import (
        _w8a8_g128_gemm_kernel,
        _w8a8_i8_row_gemm_kernel,
        w8a8_g128_mlp_swiglu_h128_q8,
        w8a8_i8_row_mlp_swiglu_h128_q8,
    )
    from sage_attn import sage_attn_prefill_gqa

    def tbench(fn, warmup=4, reps=15, flush_l2=False):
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

    micro = {"prefill_gemm": {}, "prefill_mlp": {}, "attn_sdpa_vs_sage": {}, "flush_grid": {}, "d1_n1024_warps": {}, "long_parity": {}}

    # 1) g128 vs i8_row prefill GEMMs on L40S (M=4096 and M=32768)
    for M in (4096, 32768):
        for N, K, ar in [(8192, 1024, False), (5120, 1024, False), (1024, 2048, True), (1024, 3584, True)]:
            aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
            bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
            sa_g = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
            sb_g = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
            sa_r = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
            sb_r = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
            c = torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
            row = {}
            for bm, bn, nw, ns in [(64, 128, 4, 3), (128, 64, 4, 3)]:
                g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                row[f"g128_{bm}x{bn}"] = round(tbench(lambda: _w8a8_g128_gemm_kernel[g](
                    aq, sa_g, bq, sb_g, c, M, N, K, aq.stride(0), aq.stride(1), sa_g.stride(0), sa_g.stride(1),
                    bq.stride(0), bq.stride(1), sb_g.stride(0), sb_g.stride(1), c.stride(0), c.stride(1),
                    BM=bm, BN=bn, BK=128, ADD_RES=ar, EVEN_MN=True, num_warps=nw, num_stages=ns,
                ), 3, 10), 4)
            for bm, bn, nw, ns in [(64, 128, 4, 3), (128, 64, 4, 3), (128, 128, 8, 3)]:
                g = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                try:
                    row[f"i8r_{bm}x{bn}_w{nw}"] = round(tbench(lambda: _w8a8_i8_row_gemm_kernel[g](
                        aq, sa_r, bq, sb_r, c, M, N, K, aq.stride(0), aq.stride(1), bq.stride(0), bq.stride(1),
                        c.stride(0), c.stride(1), BM=bm, BN=bn, BK=128, ADD_RES=ar, EVEN_MN=True, num_warps=nw, num_stages=ns,
                    ), 3, 10), 4)
                except Exception as ex:
                    row[f"i8r_{bm}x{bn}_w{nw}"] = f"ERR:{ex}"
            micro["prefill_gemm"][f"M{M}_{N}x{K}_r{int(ar)}"] = row
            print(f"[micro gemm] M{M}_{N}x{K}_r{int(ar)}: {row}", flush=True)
            del aq, bq, sa_g, sb_g, sa_r, sb_r, c

        # MLP fused
        N, K = 3584, 1024
        aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        wg = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        wu = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        sa_g = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
        sg_g = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
        su_g = (torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01).t().contiguous().t()
        sa_r = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
        sg_r = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
        su_r = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
        h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        for _ in range(7):
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        hsign = h.to(torch.bfloat16).contiguous()
        oq = torch.empty((M, N), device="cuda", dtype=torch.int8)
        osc = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
        tg = tbench(lambda: w8a8_g128_mlp_swiglu_h128_q8(aq, sa_g, wg, sg_g, wu, su_g, hsign, oq, osc), 3, 10)
        tr_ = tbench(lambda: w8a8_i8_row_mlp_swiglu_h128_q8(aq, sa_r, wg, sg_r, wu, su_r, hsign, oq, osc), 3, 10)
        micro["prefill_mlp"][f"M{M}"] = dict(g128_fused=round(tg, 4), i8r_fused=round(tr_, 4), sp=round(tg / tr_, 4))
        print(f"[micro mlp] M{M}: {micro['prefill_mlp'][f'M{M}']}", flush=True)
        del aq, wg, wu, sa_g, sg_g, su_g, sa_r, sg_r, su_r, oq, osc
        torch.cuda.empty_cache()

    # 2) SDPA vs Sage on L40S
    for B, T in [(32, 256), (8, 512), (1, 4096)]:
        q = torch.randn((B, 8, T, 256), device="cuda", dtype=torch.bfloat16) * 0.2
        k = torch.randn((B, 2, T, 256), device="cuda", dtype=torch.bfloat16) * 0.2
        v = torch.randn((B, 2, T, 256), device="cuda", dtype=torch.bfloat16) * 0.2
        ts = tbench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=0.0625), 3, 12)
        tg = tbench(lambda: sage_attn_prefill_gqa(q, k, v), 3, 12)
        micro["attn_sdpa_vs_sage"][f"{B}x{T}"] = dict(sdpa_ms=round(ts, 4), sage_ms=round(tg, 4), x6_delta=round((ts - tg) * 6, 3))
        print(f"[micro attn] {B}x{T}: {micro['attn_sdpa_vs_sage'][f'{B}x{T}']}", flush=True)
        del q, k, v
        torch.cuda.empty_cache()

    # 3) flush grid 256 vs 512 (B=32 & B=64)
    sf256 = load_cuda([str(CAND_ROOT / "s33_fla16_e8_fp16" / "s0_fp10_win32.cu")], name="s34_m_sf256")
    sf512 = load_cuda([str(cand_dir / "s0_fp10_win32.cu")], name="s34_m_sf512")
    for lib in (sf256, sf512):
        lib.pack_s0_fp12_launch.restype = ctypes.c_int
        lib.gdn_win32_flush_all18_fp12_launch.restype = ctypes.c_int
    for B in (32, 64):
        n_gdn, H, D = 18, 16, 128
        s0 = torch.randn((n_gdn, B, H, D, D), device="cuda", dtype=torch.float16) * 0.1
        wk = torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16) * 0.1
        wu = torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16) * 0.1
        wg = -torch.rand((n_gdn, B, H, 32), device="cuda", dtype=torch.float32).cumsum(-1) * 0.05
        wp = torch.tensor([31], device="cuda", dtype=torch.int32)
        hi = torch.empty((n_gdn, B, H, D, D), device="cuda", dtype=torch.uint8)
        lo = torch.empty((n_gdn, B, H, D, 64), device="cuda", dtype=torch.uint8)
        eb = torch.empty((n_gdn, B, H), device="cuda", dtype=torch.uint8)
        sf256.pack_s0_fp12_launch(ptr(s0), ptr(hi), ptr(lo), ptr(eb), n_gdn * B * H, stream())
        t256 = tbench(lambda: sf256.gdn_win32_flush_all18_fp12_launch(ptr(hi), ptr(lo), ptr(eb), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()), 3, 12, flush_l2=True)
        t512 = tbench(lambda: sf512.gdn_win32_flush_all18_fp12_launch(ptr(hi), ptr(lo), ptr(eb), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()), 3, 12, flush_l2=True)
        micro["flush_grid"][f"B{B}"] = dict(grid256_ms=round(t256, 4), grid512_ms=round(t512, 4), sp=round(t256 / t512, 4))
        print(f"[micro flush] B{B}: {micro['flush_grid'][f'B{B}']}", flush=True)
        del s0, wk, wu, wg, hi, lo, eb
        torch.cuda.empty_cache()

    # 4) d1 B=1 w8g128_gemm_a16 WARPS=8 (orig) vs WARPS=4 (256 CTAs on 142-SM L40S) for N=1024
    bk_orig = load_cuda([str(cand_dir / "backbone_kernels.cu")], name="s34_m_bk8")
    bk_orig.w8g128_gemm_a16_launch.restype = ctypes.c_int
    w4_src = Path("/tmp/bk_w4_s34.cu")
    s_txt = (cand_dir / "backbone_kernels.cu").read_text()
    old_l = (
        "    if (B == 1) {\n"
        "        const unsigned int gn8 = static_cast<unsigned int>((N + 7) / 8);\n"
        "        w8g128_gemm_a16_kernel<1, 8><<<dim3(gn8, 1), 256, 0, s>>>(\n"
        "            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),\n"
        "            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);\n"
        "    }"
    )
    new_l = (
        "    if (B == 1) {\n"
        "        w8g128_gemm_a16_kernel<1, 4><<<dim3(gn, 1), 128, 0, s>>>(\n"
        "            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const int8_t*>(w_q),\n"
        "            reinterpret_cast<const float*>(w_sc), reinterpret_cast<__nv_bfloat16*>(out), B, N, K);\n"
        "    }"
    )
    if s_txt.count(old_l) == 1:
        w4_src.write_text(s_txt.replace(old_l, new_l, 1))
        bk_w4 = load_cuda([str(w4_src)], name="s34_m_bk4")
        bk_w4.w8g128_gemm_a16_launch.restype = ctypes.c_int
        for N, K in [(1024, 3584), (1024, 2048), (7168, 1024), (8192, 1024)]:
            x = torch.randn((1, K), device="cuda", dtype=torch.bfloat16)
            wq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
            ws = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
            o = torch.empty((1, N), device="cuda", dtype=torch.bfloat16)
            t8 = tbench(lambda: bk_orig.w8g128_gemm_a16_launch(ptr(x), ptr(wq), ptr(ws), ptr(o), 1, N, K, stream()), 5, 25, flush_l2=True)
            t4 = tbench(lambda: bk_w4.w8g128_gemm_a16_launch(ptr(x), ptr(wq), ptr(ws), ptr(o), 1, N, K, stream()), 5, 25, flush_l2=True)
            micro["d1_n1024_warps"][f"1x{N}x{K}"] = dict(w8_ms=round(t8, 4), w4_ms=round(t4, 4), sp=round(t8 / t4, 4))
            print(f"[micro d1] 1x{N}x{K}: {micro['d1_n1024_warps'][f'1x{N}x{K}']}", flush=True)

    unload_cand_modules(cand_dir)

    # 5) Long context parity vs BF16 reference: 1x4096+32 and 8x512+8
    dims = load_dims()
    weights = load_weights()
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text())["token_ids"]
    seq = (tokens * ((4200 // len(tokens)) + 1))[:4128]
    long_cases = [
        ("1x4096+32", torch.tensor([seq[:4096]], device="cuda"), torch.tensor([seq[4096:4128]], device="cuda")),
        ("8x512+8", torch.tensor([seq[i * 512:(i + 1) * 512] for i in range(8)], device="cuda"),
         torch.tensor([seq[(i + 1) * 512:(i + 1) * 512 + 8] for i in range(8)], device="cuda")),
    ]
    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    refs = {}
    for lnm, p, c in long_cases:
        y = ref_bb.prefill(p, p.shape[1] + c.shape[1])
        buf = [y.cpu()]
        for j in range(c.shape[1]):
            buf.append(ref_bb.decode(c[:, j]).cpu())
        refs[lnm] = buf
        ref_bb.cache = None
    del ref_bb
    gc.collect()
    torch.cuda.empty_cache()

    for nm in cands:
        if time.time() - report["_t0"] > 1150:
            break
        sd = CAND_ROOT / nm
        m = load_submission(str(sd)).backbone({k: v.clone() for k, v in weights.items()}, dims)
        micro["long_parity"][nm] = {}
        for lnm, p, c in long_cases:
            m._release_workspace()
            y = m.prefill(p, p.shape[1] + c.shape[1])
            n = e = 0
            kls = 0.0
            for j in range(len(refs[lnm])):
                if j > 0:
                    y = m.decode(c[:, j - 1])
                ok, _, kl, fin = _compare(refs[lnm][j].cuda(), y, dims.vocab)
                assert fin
                n += len(ok)
                e += int((~ok).sum())
                kls += float(kl.sum())
            micro["long_parity"][nm][lnm] = dict(n=n, misses=e, top1=1.0 - e / n, kl=kls / n)
        print(f"[long] {nm:24s} " + " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.6f})" for k, v in micro["long_parity"][nm].items()), flush=True)
        m._release_workspace()
        del m
        unload_cand_modules(sd)
        gc.collect()
        torch.cuda.empty_cache()

    report["microbenches"] = micro
    save_partial(report)


def main():
    t0 = time.time()
    sys.path.insert(0, str(HERE))
    cands = json.loads(os.environ["S34_CANDS"])
    pairs = [tuple(x) for x in json.loads(os.environ["S34_PAIRS"])]
    report = {"_t0": t0, "env": verify_l40s(), "cands": cands, "eval": {}, "gate": {}, "paired": {}, "microbenches": {}, "errors": {}}
    save_partial(report)

    print("\n=== [1/4] Full evaluate.py (private weights, 58/58 kernels + E2E) ===", flush=True)
    for nm in cands:
        if time.time() - t0 > 620:
            report["errors"][f"eval_{nm}"] = "skipped_time_budget"
            break
        out_f = f"/tmp/eval_{nm}.json"
        try:
            subprocess.run(["python", "evaluate.py", str(CAND_ROOT / nm), "--out", out_f], cwd=str(HERE), check=True)
            data = json.loads(Path(out_f).read_text())
            report["eval"][nm] = data
            e = data["e2e"]
            t = {x["scenario"]: f"{x['submission_ms']}ms ({x['speedup']}x)" for x in e["timing"]}
            print(f"[eval] {nm:24s} geomean={e['speedup']:.4f}x  {t}  dev={e['correctness']['mismatches']}({e['correctness']['kl_mean']:.5f})", flush=True)
            save_partial(report)
        except Exception as ex:
            report["errors"][f"eval_{nm}"] = repr(ex)
            print(f"[ERROR] eval {nm}: {ex}", flush=True)
            save_partial(report)

    print("\n=== [2/4] 7-Group Correctness Gate (L40S, Torch 2.14.0) ===", flush=True)
    try:
        run_gate_all(cands, report)
    except Exception as ex:
        report["errors"]["gate"] = repr(ex)
        print(f"[ERROR] gate: {ex}", flush=True)
        save_partial(report)

    print("\n=== [3/4] Paired Interleaved Timing (L40S, 5 scored shapes + dev decode) ===", flush=True)
    try:
        run_paired_pairs(pairs, report)
    except Exception as ex:
        report["errors"]["paired"] = repr(ex)
        print(f"[ERROR] paired: {ex}", flush=True)
        save_partial(report)

    if time.time() - t0 < 1080:
        print("\n=== [4/4] Focused L40S Microbenches & Long Parity ===", flush=True)
        try:
            run_microbenches(cands, report)
        except Exception as ex:
            report["errors"]["microbenches"] = repr(ex)
            print(f"[ERROR] microbenches: {ex}", flush=True)
            save_partial(report)

    save_partial(report)
    print(f"\n[done] Stage 34 L40S sweep finished in {report['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
