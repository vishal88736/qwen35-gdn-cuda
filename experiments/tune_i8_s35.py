"""Bounded offline shape-based Triton INT8 GEMM tile tuning (Stage 35).

Inspired by Asaria, Salomone, and Gandhi (2026), "Realizing Native INT8 Compute
for Diffusion Transformers on Consumer GPUs: A Fused INT8 GEMM Kernel for
Ideogram 4.0", arXiv:2606.14598. Stage 34 already uses fused INT8 tensor-core
GEMMs (_w8a8_i8_row_gemm_kernel); this script sweeps a small bounded set of
tile/warp/stage schedules per (M, N, K, ADD_RES) on synthetic random tensors
(no evaluation tokens or inputs) to build a measured shape-based schedule.
"""
import json
import sys
import time
from pathlib import Path
from statistics import median

import torch
import triton

sys.path.insert(0, str(Path.cwd() / "experiments" / "stage34_candidate"))
from quant_gemm import _w8a8_i8_row_gemm_kernel

OUT_PATH = Path("experiments/results/stage35/i8_tile_tune_4050.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)


def stage34_config(M: int, N: int, K: int):
    if M <= 64:
        return (32, 64, 4, 3)
    if N >= 5120:
        return (64, 128, 4, 3)
    if M >= 8192 and N >= 2048:
        return (128, 128, 8, 3)
    return (128, 64, 4, 3)


def bench_cfg(a_q, a_sc, b_q, b_sc, c_init, M, N, K, add_res, cfg, warmup=5, reps=15):
    bm, bn, nw, ns = cfg
    even_mn = (M % bm == 0) and (N % bn == 0)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    c = c_init.clone()

    def run():
        _w8a8_i8_row_gemm_kernel[grid](
            a_q, a_sc, b_q, b_sc, c,
            M, N, K,
            a_q.stride(0), a_q.stride(1),
            b_q.stride(0), b_q.stride(1),
            c.stride(0), c.stride(1),
            BM=bm, BN=bn, BK=128,
            ADD_RES=add_res, EVEN_MN=even_mn,
            num_warps=nw, num_stages=ns,
        )

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        if add_res:
            c.copy_(c_init)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        run()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1))
    return times, c


@torch.no_grad()
def main():
    t0 = time.time()
    p = torch.cuda.get_device_properties(0)
    env = dict(
        gpu=p.name,
        sms=p.multi_processor_count,
        vram_mb=round(p.total_memory / 1048576, 1),
        l2_mb=round(p.L2_cache_size / 1048576, 1),
        smem_per_sm_kb=round(p.shared_memory_per_multiprocessor / 1024, 1),
        smem_per_block_optin_kb=round(p.shared_memory_per_block_optin / 1024, 1),
        cc=f"{p.major}.{p.minor}",
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
    )
    print(f"[env] {env}", flush=True)

    # All 4 production i8_row GEMMs (including ADD_RES=True residual projections)
    # across M buckets covering i8_row threshold (1024) up to max prefill chunk (32768).
    # Synthetic inputs only; never touches evaluation tokens.
    gemms = [
        (8192, 1024, False),
        (5120, 1024, False),
        (1024, 2048, True),
        (1024, 3584, True),
    ]
    m_vals = [1024, 4096, 8192, 32768]

    # Bounded credible schedule set: Stage 34 configs + 128x128_w8_s3 + credible alternatives.
    configs = [
        (64, 128, 4, 3),
        (128, 64, 4, 3),
        (128, 128, 8, 3),
        (128, 128, 8, 2),
        (128, 128, 4, 3),
        (64, 128, 4, 4),
        (128, 64, 4, 4),
        (64, 64, 4, 3),
    ]

    results = {}
    summary_rows = []
    for M in m_vals:
        for N, K, add_res in gemms:
            key = f"M{M}_N{N}_K{K}_r{int(add_res)}"
            g = torch.Generator(device="cuda").manual_seed(35000 + M + N + K + int(add_res))
            a_q = torch.randint(-64, 64, (M, K), device="cuda", dtype=torch.int8, generator=g)
            b_q = torch.randint(-64, 64, (N, K), device="cuda", dtype=torch.int8, generator=g)
            a_sc = torch.rand((M,), device="cuda", dtype=torch.float32, generator=g) * 0.01
            b_sc = torch.rand((N,), device="cuda", dtype=torch.float32, generator=g) * 0.01
            c_init = (
                torch.randn((M, N), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
                if add_res else torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
            )
            s34_cfg = stage34_config(M, N, K)
            ref_out = None
            cfgs_out = {}
            reps = 10 if M >= 32768 else 15
            for cfg in configs:
                cname = f"{cfg[0]}x{cfg[1]}_w{cfg[2]}_s{cfg[3]}"
                try:
                    ts, out_c = bench_cfg(a_q, a_sc, b_q, b_sc, c_init, M, N, K, add_res, cfg, warmup=4, reps=reps)
                    if cfg == s34_cfg:
                        ref_out = out_c.clone()
                        max_diff = 0.0
                    elif ref_out is not None:
                        max_diff = float((out_c.float() - ref_out.float()).abs().max().item())
                    else:
                        max_diff = None
                    cfgs_out[cname] = dict(
                        cfg=list(cfg),
                        med_ms=round(median(ts), 5),
                        mad_ms=round(mad(ts), 5),
                        times_ms=[round(x, 5) for x in ts],
                        max_abs_diff_vs_s34=max_diff,
                    )
                except triton.runtime.errors.OutOfResources as ex:
                    cfgs_out[cname] = dict(cfg=list(cfg), error=f"OutOfResources: {ex}")
                except Exception as ex:
                    cfgs_out[cname] = dict(cfg=list(cfg), error=repr(ex))

            # Fill max_abs_diff if s34_cfg appeared after another cfg
            if ref_out is not None:
                for cname, info in cfgs_out.items():
                    if "cfg" in info and "error" not in info and info["max_abs_diff_vs_s34"] is None:
                        bm, bn, nw, ns = info["cfg"]
                        c_chk = c_init.clone()
                        grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                        _w8a8_i8_row_gemm_kernel[grid](
                            a_q, a_sc, b_q, b_sc, c_chk, M, N, K,
                            a_q.stride(0), a_q.stride(1), b_q.stride(0), b_q.stride(1),
                            c_chk.stride(0), c_chk.stride(1),
                            BM=bm, BN=bn, BK=128, ADD_RES=add_res, EVEN_MN=True,
                            num_warps=nw, num_stages=ns,
                        )
                        info["max_abs_diff_vs_s34"] = float((c_chk.float() - ref_out.float()).abs().max().item())

            valid = {k: v for k, v in cfgs_out.items() if "med_ms" in v}
            s34_name = f"{s34_cfg[0]}x{s34_cfg[1]}_w{s34_cfg[2]}_s{s34_cfg[3]}"
            best_name = min(valid, key=lambda k: valid[k]["med_ms"])
            s34_ms = valid[s34_name]["med_ms"]
            best_ms = valid[best_name]["med_ms"]
            c128_name = "128x128_w8_s3"
            c128_ms = valid[c128_name]["med_ms"] if c128_name in valid else None

            # Paired interleaved verification: Stage 34 vs Best (and vs 128x128_w8_s3 if distinct)
            def pair_check(other_name):
                other_cfg = tuple(valid[other_name]["cfg"])
                if other_cfg == s34_cfg:
                    return dict(same_cfg=True, sp=1.0, wins=0, reps=0)
                t_s34, t_oth = [], []
                n_pair = 9 if M >= 32768 else 15
                for it in range(3 + n_pair):
                    order = ("s34", "oth") if it % 2 == 0 else ("oth", "s34")
                    for who in order:
                        cfg = s34_cfg if who == "s34" else other_cfg
                        bm, bn, nw, ns = cfg
                        c_p = c_init.clone()
                        grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                        torch.cuda.synchronize()
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                        _w8a8_i8_row_gemm_kernel[grid](
                            a_q, a_sc, b_q, b_sc, c_p, M, N, K,
                            a_q.stride(0), a_q.stride(1), b_q.stride(0), b_q.stride(1),
                            c_p.stride(0), c_p.stride(1),
                            BM=bm, BN=bn, BK=128, ADD_RES=add_res, EVEN_MN=True,
                            num_warps=nw, num_stages=ns,
                        )
                        e1.record()
                        e1.synchronize()
                        if it >= 3:
                            (t_s34 if who == "s34" else t_oth).append(e0.elapsed_time(e1))
                mb, mc = median(t_s34), median(t_oth)
                wins = sum(c < b for b, c in zip(t_s34, t_oth))
                return dict(
                    same_cfg=False,
                    s34_med_ms=round(mb, 5), s34_mad_ms=round(mad(t_s34), 5),
                    cand_med_ms=round(mc, 5), cand_mad_ms=round(mad(t_oth), 5),
                    sp=round(mb / mc, 4), wins=wins, reps=n_pair,
                )

            p_best = pair_check(best_name)
            p_128 = pair_check(c128_name) if c128_name in valid else {"error": cfgs_out[c128_name].get("error")}

            results[key] = dict(
                M=M, N=N, K=K, add_res=add_res,
                stage34_cfg=s34_name, stage34_ms=s34_ms,
                c128x128_w8_s3_ms=c128_ms,
                best_cfg=best_name, best_ms=best_ms,
                screen_sp_best_vs_s34=round(s34_ms / best_ms, 4),
                paired_best_vs_s34=p_best,
                paired_128x128w8s3_vs_s34=p_128,
                configs=cfgs_out,
            )
            c128_str = f"{c128_ms:.4f}" if c128_ms is not None else "OOR"
            print(
                f"[tune] {key:22s} s34={s34_name}({s34_ms:.4f}) "
                f"128w8s3=({c128_str}) best={best_name}({best_ms:.4f}) "
                f"pair_best={p_best['sp']:.4f}x({p_best['wins']}/{p_best['reps']}) "
                f"pair_128={p_128.get('sp', 'ERR')}",
                flush=True,
            )
            summary_rows.append(dict(
                shape=key, M=M, N=N, K=K, add_res=add_res,
                s34_cfg=s34_name, best_cfg=best_name,
                paired_best_sp=p_best["sp"], paired_best_wins=f"{p_best['wins']}/{p_best['reps']}",
                paired_128_sp=p_128.get("sp"),
            ))
            del a_q, b_q, a_sc, b_sc, c_init, ref_out
            torch.cuda.empty_cache()

    # Check exact parity on an odd shape for every valid config too (synthetic)
    M_odd, N_odd, K_odd = 259, 1025, 2048
    g = torch.Generator(device="cuda").manual_seed(35999)
    a_q = torch.randint(-64, 64, (M_odd, K_odd), device="cuda", dtype=torch.int8, generator=g)
    b_q = torch.randint(-64, 64, (N_odd, K_odd), device="cuda", dtype=torch.int8, generator=g)
    a_sc = torch.rand((M_odd,), device="cuda", dtype=torch.float32, generator=g) * 0.01
    b_sc = torch.rand((N_odd,), device="cuda", dtype=torch.float32, generator=g) * 0.01
    c_init = torch.randn((M_odd, N_odd), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
    ref_fp32 = ((a_q.float() @ b_q.float().t()) * (a_sc[:, None] * b_sc[None, :])).to(torch.bfloat16).float() + c_init.float()
    odd_parity = {}
    for cfg in configs:
        cname = f"{cfg[0]}x{cfg[1]}_w{cfg[2]}_s{cfg[3]}"
        bm, bn, nw, ns = cfg
        c_o = c_init.clone()
        try:
            grid = (triton.cdiv(M_odd, bm) * triton.cdiv(N_odd, bn),)
            _w8a8_i8_row_gemm_kernel[grid](
                a_q, a_sc, b_q, b_sc, c_o, M_odd, N_odd, K_odd,
                a_q.stride(0), a_q.stride(1), b_q.stride(0), b_q.stride(1),
                c_o.stride(0), c_o.stride(1),
                BM=bm, BN=bn, BK=128, ADD_RES=True, EVEN_MN=False,
                num_warps=nw, num_stages=ns,
            )
            rel = float(((c_o.float() - ref_fp32).norm() / ref_fp32.norm()).item())
            odd_parity[cname] = dict(rel_l2=round(rel, 6), ok=rel < 0.006)
        except triton.runtime.errors.OutOfResources as ex:
            odd_parity[cname] = dict(error=f"OutOfResources: {ex}")
    print(f"[odd parity M={M_odd} N={N_odd} K={K_odd} r=1] {odd_parity}", flush=True)

    payload = dict(
        paper_credit=(
            "Asaria, Salomone, and Gandhi (2026), arXiv:2606.14598 — "
            "offline shape-based tile schedule tuning idea only; no code copied; "
            "Stage 34 already uses fused Triton INT8 GEMM."
        ),
        env=env,
        configs_tested=[f"{c[0]}x{c[1]}_w{c[2]}_s{c[3]}" for c in configs],
        m_vals=m_vals,
        gemms=[dict(N=N, K=K, add_res=r) for N, K, r in gemms],
        results=results,
        summary=summary_rows,
        odd_parity_259x1025x2048_r1=odd_parity,
        wall_seconds=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[done] saved {OUT_PATH} in {payload['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
