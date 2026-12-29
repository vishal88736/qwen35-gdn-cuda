"""Round-robin interleaved Triton INT8 tile tie-break (eliminates clock drift).

Follow-up to experiments/tune_i8_s35.py (inspired by Asaria et al., arXiv:2606.14598).
Interleaves all credible candidate configs inside each iteration across all 4
production i8_row GEMMs (including ADD_RES=True residual projections) and 4 M
buckets, using synthetic tensors only (no eval inputs). Also prints max register
/ shared-memory usage from compiled Triton kernels for transparency.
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

OUT_PATH = Path("experiments/results/stage35/i8_tile_paired_4050.json")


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


def cfg_name(c):
    return f"{c[0]}x{c[1]}_w{c[2]}_s{c[3]}"


@torch.no_grad()
def main():
    t0 = time.time()
    gemms = [
        (8192, 1024, False),
        (5120, 1024, False),
        (1024, 2048, True),
        (1024, 3584, True),
    ]
    m_vals = [1024, 4096, 8192, 32768]
    # Top contenders from screening + requested 128x128_w8_s3 + warp-8 variants of 64x128 / 128x64
    configs = [
        (64, 128, 4, 3),
        (128, 64, 4, 3),
        (64, 64, 4, 3),
        (64, 128, 8, 3),
        (128, 64, 8, 3),
        (128, 128, 8, 3),
    ]

    results = {}
    selected = {}
    kernel_resources = {}
    for M in m_vals:
        for N, K, add_res in gemms:
            key = f"M{M}_N{N}_K{K}_r{int(add_res)}"
            g = torch.Generator(device="cuda").manual_seed(35500 + M + N + K + int(add_res))
            a_q = torch.randint(-64, 64, (M, K), device="cuda", dtype=torch.int8, generator=g)
            b_q = torch.randint(-64, 64, (N, K), device="cuda", dtype=torch.int8, generator=g)
            a_sc = torch.rand((M,), device="cuda", dtype=torch.float32, generator=g) * 0.01
            b_sc = torch.rand((N,), device="cuda", dtype=torch.float32, generator=g) * 0.01
            c_init = (
                torch.randn((M, N), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
                if add_res else torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
            )
            c = c_init.clone()
            s34_c = stage34_config(M, N, K)
            s34_nm = cfg_name(s34_c)

            # Warmup / compile all configs
            valid_cfgs = []
            for cfg in configs:
                bm, bn, nw, ns = cfg
                grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                try:
                    compiled = _w8a8_i8_row_gemm_kernel[grid](
                        a_q, a_sc, b_q, b_sc, c, M, N, K,
                        a_q.stride(0), a_q.stride(1), b_q.stride(0), b_q.stride(1),
                        c.stride(0), c.stride(1),
                        BM=bm, BN=bn, BK=128, ADD_RES=add_res, EVEN_MN=True,
                        num_warps=nw, num_stages=ns,
                    )
                    valid_cfgs.append(cfg)
                    nm = cfg_name(cfg)
                    if nm not in kernel_resources and compiled is not None:
                        kernel_resources[nm] = dict(
                            n_regs=getattr(compiled, "n_regs", None),
                            n_spills=getattr(compiled, "n_spills", None),
                            shared=getattr(compiled.metadata, "shared", None) if hasattr(compiled, "metadata") else None,
                        )
                except triton.runtime.errors.OutOfResources:
                    pass

            # Round-robin interleaved timing (rotate start order each iter)
            warmup = 3
            reps = 9 if M >= 32768 else 15
            times = {cfg_name(cfg): [] for cfg in valid_cfgs}
            n_c = len(valid_cfgs)
            for it in range(warmup + reps):
                rot = it % n_c
                order = valid_cfgs[rot:] + valid_cfgs[:rot]
                for cfg in order:
                    bm, bn, nw, ns = cfg
                    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
                    if add_res:
                        c.copy_(c_init)
                    torch.cuda.synchronize()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    _w8a8_i8_row_gemm_kernel[grid](
                        a_q, a_sc, b_q, b_sc, c, M, N, K,
                        a_q.stride(0), a_q.stride(1), b_q.stride(0), b_q.stride(1),
                        c.stride(0), c.stride(1),
                        BM=bm, BN=bn, BK=128, ADD_RES=add_res, EVEN_MN=True,
                        num_warps=nw, num_stages=ns,
                    )
                    e1.record()
                    e1.synchronize()
                    if it >= warmup:
                        times[cfg_name(cfg)].append(e0.elapsed_time(e1))

            meds = {nm: median(ts) for nm, ts in times.items()}
            mads = {nm: mad(ts) for nm, ts in times.items()}
            best_nm = min(meds, key=meds.get)
            s34_ts = times[s34_nm]
            best_ts = times[best_nm]
            wins_vs_s34 = sum(b < a for a, b in zip(s34_ts, best_ts)) if best_nm != s34_nm else 0
            sp_vs_s34 = meds[s34_nm] / meds[best_nm]
            c128_sp = meds[s34_nm] / meds["128x128_w8_s3"] if "128x128_w8_s3" in meds else None

            results[key] = dict(
                M=M, N=N, K=K, add_res=add_res,
                s34_cfg=s34_nm, s34_med_ms=round(meds[s34_nm], 5), s34_mad_ms=round(mads[s34_nm], 5),
                best_cfg=best_nm, best_med_ms=round(meds[best_nm], 5), best_mad_ms=round(mads[best_nm], 5),
                sp_best_vs_s34=round(sp_vs_s34, 4),
                wins_best_vs_s34=wins_vs_s34, reps=reps,
                sp_128x128w8s3_vs_s34=round(c128_sp, 4) if c128_sp else None,
                per_cfg={
                    nm: dict(
                        med_ms=round(meds[nm], 5),
                        mad_ms=round(mads[nm], 5),
                        sp_vs_s34=round(meds[s34_nm] / meds[nm], 4),
                        wins_vs_s34=sum(b < a for a, b in zip(s34_ts, times[nm])) if nm != s34_nm else 0,
                        times_ms=[round(x, 5) for x in times[nm]],
                    )
                    for nm in meds
                },
            )
            # Measured conservative selection: switch only if distinct AND faster (>1.000x) with majority wins
            pick_nm = best_nm if (best_nm != s34_nm and sp_vs_s34 > 1.005 and wins_vs_s34 > reps // 2) else (
                best_nm if (best_nm != s34_nm and sp_vs_s34 > 1.001 and wins_vs_s34 >= (reps * 2) // 3) else s34_nm
            )
            selected[key] = pick_nm
            print(
                f"[rr] {key:22s} s34={s34_nm}({meds[s34_nm]:.4f}) "
                f"best={best_nm}({meds[best_nm]:.4f}) sp={sp_vs_s34:.4f}x({wins_vs_s34}/{reps}) "
                f"128w8s3={c128_sp:.4f}x pick={pick_nm}",
                flush=True,
            )
            del a_q, b_q, a_sc, b_sc, c_init, c
            torch.cuda.empty_cache()

    payload = dict(
        kernel_resources=kernel_resources,
        results=results,
        selected=selected,
        wall_seconds=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[done] saved {OUT_PATH} in {payload['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
