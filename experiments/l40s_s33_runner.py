"""Single-session Modal L40S Stage 33 runner (executes inside /root/handout).

Strictly labels all results as NVIDIA L40S (never L4). Preserves partial results after every stage.
Runs:
1. GPU environment verification (asserts NVIDIA L40S >= 40 GB, prints torch/cuda/triton).
2. Full private-weight evaluate.py (58/58 kernel checks + 4 dev E2E scenarios) for all 4 builds.
3. Paired interleaved timing on all 5 final scored shapes + 1x512x32 + 32x256x32.
4. 7-group accuracy gate (dev, b1_stress, b1_stress_2 [heldout32.json], s32_810/1234/2025/31415).
5. Quick L40S microbenches (GDN prefill modes, d32 w8a16 tiles, win32 flush fp12 vs fp16_mma,
   long 1x4096 parity vs BF16 reference).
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

HERE = Path("/root/handout")
CAND_ROOT = Path("/root/candidates")
OUT_PATH = Path("/tmp/l40s_stage33.json")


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
    p = torch.cuda.get_device_properties(0)
    import triton
    return dict(
        label="NVIDIA L40S (NOT L4)",
        nvidia_smi=info,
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

    out = {}
    for nm in cands:
        if time.time() - report["_t0"] > 1060:
            report["errors"][f"gate_{nm}"] = "skipped_time_budget"
            break
        try:
            sub_dir = CAND_ROOT / nm
            m = load_submission(str(sub_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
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
            out[nm] = dict(all_passed=all_ok, groups=rep)
            report["gate"][nm] = out[nm]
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
        if time.time() - report["_t0"] > 960:
            report["errors"][f"paired_{b_nm}_vs_{c_nm}"] = "skipped_time_budget"
            break
        key = f"{b_nm}_vs_{c_nm}"
        report["paired"][key] = {}
        try:
            b_dir, c_dir = CAND_ROOT / b_nm, CAND_ROOT / c_nm
            bm = load_submission(str(b_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
            unload_cand_modules(b_dir)
            cm = load_submission(str(c_dir)).backbone({k: v.clone() for k, v in weights.items()}, dims)
            unload_cand_modules(c_dir)
            print(f"\n[paired L40S] {key}", flush=True)
            for lbl, B, T, steps, warmup, nreps in shapes:
                t_b, t_c = [], []
                for it in range(warmup + nreps):
                    g = torch.Generator(device="cuda").manual_seed(11382 + B + T + it)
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
def run_microbenches(report):
    import triton
    cand_dir = CAND_ROOT / "s33_fla16_e8_fp16"
    sys.path.insert(0, str(cand_dir))
    import gdn_fused_epilogue as gfe
    from quant_gemm import _w8a16_g128_rowmaj_kernel
    from gdnbench.cuda import load_cuda, ptr, stream
    from gdnbench import baseline_slots, load_dims, load_submission
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from gdnbench.weights import load_weights

    def tbench(fn, warmup=4, reps=15):
        flush = torch.empty((64 * 1024 * 1024,), device="cuda", dtype=torch.int8)
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            flush.zero_()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        return median(ts)

    micro = {"gdn_prefill": {}, "d32_w8a16": {}, "flush_18l_b32": {}, "long_1x4096_d32": {}}
    # 1) GDN prefill modes on L40S
    h64 = gfe.make_h64_sign_bf16(torch.device("cuda"), torch.bfloat16)
    for B, T in [(1, 4096), (2, 4096), (1, 16384), (8, 512)]:
        qkv = torch.randn((B, T, 6144), device="cuda", dtype=torch.bfloat16) * 0.2
        a = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16) * 0.5
        b = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16) * 0.5
        al = -torch.ones((16,), device="cuda", dtype=torch.float32)
        dt = torch.zeros((16,), device="cuda", dtype=torch.float32)
        pk = torch.randn((B * T, 8192), device="cuda", dtype=torch.bfloat16) * 0.2
        nw = torch.ones((128,), device="cuda", dtype=torch.float32)
        oq = torch.empty((B * T, 2048), device="cuda", dtype=torch.int8)
        osc = torch.empty((B * T, 16), device="cuda", dtype=torch.float32)
        S = torch.empty((B, 16, 128, 128), device="cuda", dtype=torch.float16)
        row = {}
        modes = ["orig", "splitt_p4", "splitt_p8", "fla_vn_bv32", "fla_vn_bv16"]
        for m in modes:
            if (B, T) == (8, 512) and m != "orig":
                continue
            gfe._S33_MODE = m
            gfe._S33_FORCE_LOCAL = (m in ("fla_vn_bv32", "fla_vn_bv16"))
            ms = tbench(lambda: gfe.gdn_prefill_fused_gated_q8(qkv, a, b, al, dt, pk, nw, h64, oq, osc, S, 6144, 1e-6), warmup=3, reps=12)
            row[m] = round(ms, 4)
        micro["gdn_prefill"][f"{B}x{T}"] = row
        print(f"[micro gdn] {B}x{T}: {row}", flush=True)
        del qkv, a, b, pk, oq, osc, S
        torch.cuda.empty_cache()

    # 2) d32 w8a16 tile check on L40S
    for M, N, K in [(32, 1024, 3584), (32, 1024, 2048), (32, 8192, 1024), (32, 7168, 1024)]:
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        w = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        ws = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
        o = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        row = {}
        for lbl, bn, nw, ns in [("32x64_w4s3", 64, 4, 3), ("32x32_w4s3", 32, 4, 3), ("32x16_w2s3", 16, 2, 3)]:
            grid = (triton.cdiv(N, bn), triton.cdiv(M, 32))
            ms = tbench(lambda: _w8a16_g128_rowmaj_kernel[grid](
                x, w, ws, o, M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                ws.stride(0), ws.stride(1), o.stride(0), o.stride(1),
                BM=32, BN=bn, BK=128, num_warps=nw, num_stages=ns,
            ), warmup=5, reps=25)
            row[lbl] = round(ms, 4)
        micro["d32_w8a16"][f"{M}x{N}x{K}"] = row
        print(f"[micro d32] {M}x{N}x{K}: {row}", flush=True)

    # 3) flush 18L B=32 fp16_orig vs fp12_mma vs fp16_mma
    bk = load_cuda([str(cand_dir / "backbone_kernels.cu")], name="s33_m_bk")
    f16m = load_cuda([str(cand_dir / "fp16_mma_win32_s33.cu")], name="s33_m_f16m")
    sf = load_cuda([str(cand_dir / "s0_fp10_win32.cu")], name="s33_m_sf")
    for lib, fn in [(bk, "gdn_win32_flush_all18_launch"), (f16m, "gdn_win32_flush_all18_fp16_mma_launch"), (sf, "pack_s0_fp12_launch"), (sf, "gdn_win32_flush_all18_fp12_launch")]:
        getattr(lib, fn).restype = ctypes.c_int
    n_gdn, B, H, D = 18, 32, 16, 128
    s0 = torch.randn((n_gdn, B, H, D, D), device="cuda", dtype=torch.float16) * 0.1
    wk = torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16) * 0.1
    wu = torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16) * 0.1
    wg = -torch.rand((n_gdn, B, H, 32), device="cuda", dtype=torch.float32).cumsum(-1) * 0.05
    wp = torch.tensor([31], device="cuda", dtype=torch.int32)
    hi = torch.empty((n_gdn, B, H, D, D), device="cuda", dtype=torch.uint8)
    lo = torch.empty((n_gdn, B, H, D, 64), device="cuda", dtype=torch.uint8)
    eb = torch.empty((n_gdn, B, H), device="cuda", dtype=torch.uint8)
    sf.pack_s0_fp12_launch(ptr(s0), ptr(hi), ptr(lo), ptr(eb), n_gdn * B * H, stream())
    micro["flush_18l_b32"] = {
        "fp16_orig_ms": round(tbench(lambda: bk.gdn_win32_flush_all18_launch(ptr(s0), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()), 3, 12), 4),
        "fp12_mma_ms": round(tbench(lambda: sf.gdn_win32_flush_all18_fp12_launch(ptr(hi), ptr(lo), ptr(eb), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()), 3, 12), 4),
        "fp16_mma_ms": round(tbench(lambda: f16m.gdn_win32_flush_all18_fp16_mma_launch(ptr(s0), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()), 3, 12), 4),
    }
    print(f"[micro flush] {micro['flush_18l_b32']}", flush=True)
    unload_cand_modules(cand_dir)

    # 4) Long B=1 T=4096 + 32 decode accuracy check for FLA vn-in-place vs Split-T vs Stage 29
    dims = load_dims()
    weights = load_weights()
    tokens = json.loads((HERE / "data/eval_tokens.json").read_text())["token_ids"]
    seq = (tokens * ((4200 // len(tokens)) + 1))[:4128]
    p = torch.tensor([seq[:4096]], device="cuda")
    c = torch.tensor([seq[4096:4128]], device="cuda")
    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    y = ref_bb.prefill(p, 4128)
    refs = [y.cpu()]
    for j in range(32):
        refs.append(ref_bb.decode(c[:, j]).cpu())
    ref_bb.cache = None
    del ref_bb
    gc.collect()
    torch.cuda.empty_cache()
    for nm in ["stage29_w5_k512_dn_fp12", "s33_fla16_e8_fp16", "s33_fla16_nt_fp16", "s33_splitt8_e8_fp16"]:
        sd = CAND_ROOT / nm
        m = load_submission(str(sd)).backbone({k: v.clone() for k, v in weights.items()}, dims)
        m._release_workspace()
        y = m.prefill(p, 4128)
        n = e = 0
        kls = 0.0
        for j in range(33):
            if j > 0:
                y = m.decode(c[:, j - 1])
            ok, _, kl, fin = _compare(refs[j].cuda(), y, dims.vocab)
            assert fin
            n += len(ok)
            e += int((~ok).sum())
            kls += float(kl.sum())
        micro["long_1x4096_d32"][nm] = dict(n=n, misses=e, top1=1.0 - e / n, kl=kls / n)
        print(f"[long 1x4096+32] {nm:24s} misses={e}/{n} kl={kls/n:.6f}", flush=True)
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
    cands = json.loads(os.environ["S33_CANDS"])
    pairs = [tuple(x) for x in json.loads(os.environ["S33_PAIRS"])]
    report = {"_t0": t0, "env": verify_l40s(), "cands": cands, "eval": {}, "paired": {}, "gate": {}, "microbenches": {}, "errors": {}}
    save_partial(report)

    print("\n=== [1/4] Full evaluate.py (private weights, 58/58 kernels + E2E) ===", flush=True)
    for nm in cands:
        if time.time() - t0 > 600:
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

    print("\n=== [2/4] Paired Interleaved Timing (L40S, 5 scored shapes + dev decode) ===", flush=True)
    try:
        run_paired_pairs(pairs, report)
    except Exception as ex:
        report["errors"]["paired"] = repr(ex)
        print(f"[ERROR] paired: {ex}", flush=True)
        save_partial(report)

    print("\n=== [3/4] 7-Group Correctness Gate (L40S, Torch 2.14.0) ===", flush=True)
    try:
        run_gate_all(cands, report)
    except Exception as ex:
        report["errors"]["gate"] = repr(ex)
        print(f"[ERROR] gate: {ex}", flush=True)
        save_partial(report)

    if time.time() - t0 < 1080:
        print("\n=== [4/4] Quick L40S Microbenches & Long 1x4096 Parity ===", flush=True)
        try:
            run_microbenches(report)
        except Exception as ex:
            report["errors"]["microbenches"] = repr(ex)
            print(f"[ERROR] microbenches: {ex}", flush=True)
            save_partial(report)

    save_partial(report)
    print(f"\n[done] Stage 33 L40S sweep finished in {report['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
