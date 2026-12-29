#!/usr/bin/env python3
"""Read-only L4 final-scoring-shape probe for the GDN Kernel Challenge.

Does NOT modify gdnbench/, evaluate.py, or any submission files.
Always constructs Backbone with a private weight copy (never --share-weights).

Usage:
    python l4_scoring_probe.py [SUBMISSION_DIR] [--out l4_probe.json]
"""
import argparse
import collections
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _free, check_top1, load_test_set
from gdnbench.kernel_bench import LayerParams, check_case, make_inputs, shape_str, time_shape
from gdnbench.timing import L2Flush, Spin
from gdnbench.weights import load_weights

# Final L4 scoring shapes requested by the probe spec.
PART1_SHAPES = {
    "gdn_prefill": [(64, 512), (1, 16384)],
    "gdn_decode": [512, 64],
    "gated_rmsnorm": [1_048_576, 1_024],
    "conv1d_prefill": [(64, 512), (1, 16384)],
    "conv1d_decode": [512, 64],
}

PART2_SCENARIOS = [
    dict(name="prefill_b1_t4096", kind="prefill", batch=1, prompt=4096),
    dict(name="prefill_b8_t512", kind="prefill", batch=8, prompt=512),
    dict(name="prefill_b8_t4096", kind="prefill", batch=8, prompt=4096),
    dict(name="decode_b1_ctx4096", kind="decode", batch=1, prompt=4096, steps=32),
    dict(name="decode_b64_ctx1024", kind="decode", batch=64, prompt=1024, steps=32),
]

LONG_CTX_CONFIGS = [
    ("long_b1_t1024_d32", 1, 1024, 32),
    ("long_b1_t2048_d32", 1, 2048, 32),
    ("long_b1_t4096_d32", 1, 4096, 32),
    ("long_b8_t512_d32", 8, 512, 32),
    ("long_b16_t1024_d16", 16, 1024, 16),
]


def _mb(nbytes: int) -> float:
    return round(nbytes / (1024.0 * 1024.0), 1)


def _cmd_line(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip().splitlines()[0]
    except Exception as e:
        return f"unavailable ({e})"


def collect_env() -> dict:
    props = torch.cuda.get_device_properties(0)
    try:
        import triton
        triton_ver = triton.__version__
    except Exception:
        triton_ver = "unavailable"
    info = dict(
        gpu=props.name,
        total_vram_mb=_mb(props.total_memory),
        compute_capability=f"{props.major}.{props.minor}",
        sms=props.multi_processor_count,
        l2_cache_mb=_mb(props.L2_cache_size),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        triton=triton_ver,
        driver=_cmd_line(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        nvcc=_cmd_line(["nvcc", "--version"]),
        gcc=_cmd_line(["gcc", "--version"]),
    )
    print("=== Environment ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
    return info


def logical_io_bytes(slot: str, shape, P: LayerParams) -> int | None:
    """Minimum logical bytes read + written once (bf16 activations/conv state, fp32 SSM state/norm weight)."""
    C, H, D, K = P.C, P.H, P.D, P.K
    if slot == "conv1d_prefill":
        B, T = shape
        # read x [B,T,C] bf16 + w [C,K] bf16; write y [B,T,C] bf16 + state [B,C,K] bf16
        return (2 * B * T * C + C * K + B * C * K) * 2
    if slot == "conv1d_decode":
        B = shape
        # read x [B,C] bf16 + state [B,C,K] bf16 + w [C,K] bf16; write y [B,C] bf16 + state [B,C,K] bf16
        return (2 * B * C + 2 * B * C * K + C * K) * 2
    if slot == "gdn_decode":
        B = shape
        # read qkv [B,C] bf16 + a,b [B,H] bf16 + A_log,dt_bias [H] fp32 + S [B,H,D,D] fp32;
        # write o [B,H,D] bf16 + S [B,H,D,D] fp32
        return B * C * 2 + 2 * B * H * 2 + 2 * H * 4 + B * H * D * 2 + 2 * B * H * D * D * 4
    if slot == "gated_rmsnorm":
        N = shape
        # read x [N,D] bf16 + z [N,D] bf16 + w [D] fp32; write y [N,D] bf16
        return 3 * N * D * 2 + D * 4
    return None  # gdn_prefill is compute-heavy (chunked WY delta rule)


def run_part1(sub, params: LayerParams) -> dict:
    print("\n=== Part 1: Final Scoring Kernel Shapes ===")
    base = baseline_slots()
    flush, spin = L2Flush(), Spin(1.0)
    results = {}
    for slot, shapes in PART1_SHAPES.items():
        fn = getattr(sub.slots, slot)
        base_fn = getattr(base, slot)
        slot_rows = []
        for j, s in enumerate(shapes):
            s_str = shape_str(s)
            args = make_inputs(slot, s, params, seed=2000 + j)
            ok, metrics = check_case(fn, slot, args)
            max_rel_l2 = max((m.get("rel_l2", 0.0) for m in metrics), default=None)
            max_max_rel = max((m.get("max_rel", 0.0) for m in metrics), default=None)
            err_msg = [m["error"] for m in metrics if "error" in m]
            row = dict(
                shape=s_str,
                passed=bool(ok),
                metrics=metrics,
                worst_rel_l2=max_rel_l2,
                worst_max_rel=max_max_rel,
            )
            if not ok:
                row["error"] = "; ".join(err_msg)
                print(f"  [{slot:<14}] {s_str:>10}  FAIL  {row['error'][:160]}")
            else:
                t, terr = time_shape(slot, fn, base_fn, s, params, flush, spin, quick=False)
                if terr:
                    row["passed"] = False
                    row["error"] = terr
                    print(f"  [{slot:<14}] {s_str:>10}  FAIL (timing)  {terr[:160]}")
                else:
                    b_ms = t["baseline"]["median_ms"]
                    s_ms = t["submission"]["median_ms"]
                    sp = b_ms / s_ms
                    nbytes = logical_io_bytes(slot, s, params)
                    bw = (nbytes / (s_ms * 1e-3) / 1e9) if nbytes is not None else None
                    row.update(
                        baseline_ms=round(b_ms, 4),
                        submission_ms=round(s_ms, 4),
                        speedup=round(sp, 4),
                        reps=t["baseline"]["reps"],
                        logical_bytes=nbytes,
                        eff_bw_gbs=round(bw, 1) if bw is not None else None,
                    )
                    bw_str = f"{bw:7.1f} GB/s" if bw is not None else "        N/A"
                    e_str = ", ".join(
                        f"o{m['index']}:({m['rel_l2']:.1e}/{m['max_rel']:.1e})"
                        for m in metrics if "rel_l2" in m
                    )
                    print(f"  [{slot:<14}] {s_str:>10}  PASS  base {b_ms:8.4f} ms  sub {s_ms:8.4f} ms  "
                          f"{sp:6.2f}x  {bw_str}  {e_str}")
            slot_rows.append(row)
            del args
            torch.cuda.empty_cache()
        results[slot] = slot_rows
    return results


@torch.no_grad()
def _run_e2e_once(bb, sc, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    B, T = sc["batch"], sc["prompt"]
    prompt = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
    if sc["kind"] == "decode":
        steps = sc["steps"]
        next_tokens = torch.randint(1000, 150000, (B, steps), generator=g, device="cuda")
        bb.prefill(prompt, T + steps)  # untimed
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for step in range(steps):
            out = bb.decode(next_tokens[:, step])
        e1.record()
        e1.synchronize()
        total_ms = e0.elapsed_time(e1)
    else:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = bb.prefill(prompt, T)
        e1.record()
        e1.synchronize()
        total_ms = e0.elapsed_time(e1)
    peak_alloc = torch.cuda.max_memory_allocated()
    peak_res = torch.cuda.max_memory_reserved()
    ok = isinstance(out, torch.Tensor) and torch.isfinite(out.float()).all().item()
    return total_ms, peak_alloc, peak_res, bool(ok)


def run_part2(base, mine) -> list[dict]:
    print("\n=== Part 2: Final Scoring E2E Scenarios (private weights, 3 rounds, 32 decode steps together) ===")
    cands = {"baseline": base, "submission": mine}
    rows = []
    for sc in PART2_SCENARIOS:
        name = sc["name"]
        row = dict(scenario=name, kind=sc["kind"], batch=sc["batch"], prompt=sc["prompt"],
                   steps=sc.get("steps", 0), passed=False)
        try:
            # Warmup both (CUDA graph capture / Triton JIT)
            for n, bb in cands.items():
                _, _, _, ok = _run_e2e_once(bb, sc, seed=1000)
                if not ok:
                    raise RuntimeError(f"{n} returned non-finite logits during warmup")
                _free(bb)
                torch.cuda.empty_cache()

            times = {"baseline": [], "submission": []}
            allocs = {"baseline": 0, "submission": 0}
            reservs = {"baseline": 0, "submission": 0}
            ratios = []
            for r in range(3):
                order = ["baseline", "submission"] if (r % 2 == 0) else ["submission", "baseline"]
                for n in order:
                    ms, pa, pr, ok = _run_e2e_once(cands[n], sc, seed=r)
                    if not ok:
                        raise RuntimeError(f"{n} returned non-finite logits on round {r}")
                    times[n].append(ms)
                    allocs[n] = max(allocs[n], pa)
                    reservs[n] = max(reservs[n], pr)
                    _free(cands[n])
                ratios.append(times["baseline"][-1] / times["submission"][-1])

            b_ms = statistics.median(times["baseline"])
            s_ms = statistics.median(times["submission"])
            sp = statistics.median(ratios)
            row.update(
                passed=True,
                baseline_ms=round(b_ms, 3),
                submission_ms=round(s_ms, 3),
                speedup=round(sp, 4),
                unit="total ms (32 decode steps)" if sc["kind"] == "decode" else "ms per prefill",
                per_step_baseline_ms=round(b_ms / 32.0, 3) if sc["kind"] == "decode" else None,
                per_step_submission_ms=round(s_ms / 32.0, 3) if sc["kind"] == "decode" else None,
                sub_peak_alloc_mb=_mb(allocs["submission"]),
                sub_peak_reserved_mb=_mb(reservs["submission"]),
                base_peak_alloc_mb=_mb(allocs["baseline"]),
                base_peak_reserved_mb=_mb(reservs["baseline"]),
            )
            step_note = f" ({s_ms/32.0:.2f} ms/step)" if sc["kind"] == "decode" else ""
            print(f"  {name:<20} PASS  base {b_ms:9.2f} ms  sub {s_ms:9.2f} ms{step_note}  {sp:6.2f}x  "
                  f"sub VRAM alloc/res {_mb(allocs['submission']):.1f}/{_mb(reservs['submission']):.1f} MB  "
                  f"base {_mb(allocs['baseline']):.1f}/{_mb(reservs['baseline']):.1f} MB")
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            print(f"  {name:<20} FAIL  {row['error'][:200]}")
            _free(base, mine)
        torch.cuda.empty_cache()
        rows.append(row)
    return rows


def _build_long_batch(eval_toks: list[int], B: int, T: int, D: int):
    need = T + D
    n_src = len(eval_toks)
    rows = []
    for i in range(B):
        off = (i * 97) % n_src
        reps = (off + need + n_src - 1) // n_src
        tiled = eval_toks * reps
        rows.append(tiled[off : off + need])
    prompt = torch.tensor([r[:T] for r in rows], device="cuda", dtype=torch.long)
    cont = torch.tensor([r[T : T + D] for r in rows], device="cuda", dtype=torch.long)
    return prompt, cont


def run_part3_accuracy(base, mine, vocab: int) -> dict:
    print("\n=== Part 3: dev_test_set + Long-Context FP16 SSM State Drift Check ===")
    out = {}
    dev_res = check_top1(base, mine, load_test_set(), vocab)
    out["dev_test_set"] = dev_res
    print(f"  {'dev_test_set':<20} top1={dev_res['top1']:.4f} ({dev_res['mismatches']:2d}/{dev_res['positions']:4d} miss)  "
          f"strict={dev_res['top1_strict']:.4f}  kl_mean={dev_res['kl_mean']:.2e}  kl_max={dev_res['kl_max']:.2e}  "
          f"{'PASS' if dev_res['passed'] else 'FAIL'}")

    with open(os.path.join(HERE, "data", "eval_tokens.json"), "r", encoding="utf-8") as f:
        eval_toks = json.load(f)["token_ids"]
    long_res = {}
    for name, B, T, D in LONG_CTX_CONFIGS:
        try:
            prompt, cont = _build_long_batch(eval_toks, B, T, D)
            res = check_top1(base, mine, [(prompt, cont)], vocab)
            long_res[name] = res
            print(f"  {name:<20} top1={res['top1']:.4f} ({res['mismatches']:2d}/{res['positions']:4d} miss)  "
                  f"strict={res['top1_strict']:.4f}  kl_mean={res['kl_mean']:.2e}  kl_max={res['kl_max']:.2e}  "
                  f"{'PASS' if res['passed'] else 'FAIL'}")
        except Exception as e:
            long_res[name] = dict(passed=False, error=f"{type(e).__name__}: {e}")
            print(f"  {name:<20} FAIL  {type(e).__name__}: {e}")
            _free(base, mine)
        torch.cuda.empty_cache()
    out["long_context"] = long_res
    return out


class _LibProxy:
    def __init__(self, lib, recorder, vocab: int):
        self._lib = lib
        self._rec = recorder
        self._vocab = vocab

    def _bucket(self, name: str, args):
        if name in ("conv1d_prefill_strided_launch",):
            return "conv1d_prefill_strided"
        if name in ("conv1d_decode_strided_launch",):
            return "conv1d_decode_strided"
        if name == "extract_ba_prefill_launch":
            return "extract_ba_prefill"
        if name in ("gdn_decode_strided_fp16_launch", "gdn_decode_strided_launch"):
            return "gdn_decode"
        if name in ("gated_rmsnorm_strided_launch", "gated_rmsnorm_strided_q8_g128_launch"):
            return "gated_rmsnorm"
        if name in ("attn_prep_prefill_launch", "attn_prep_decode_launch"):
            return "attn_prep"
        if name in ("attn_gate_epilogue_launch", "attn_gate_epilogue_q8_g128_launch"):
            return "attn_gate_epilogue"
        if name == "attn_decode_gqa_gated_launch":
            return "attn_decode_gqa_gated"
        if name == "w8g128_gemm_a16_launch":
            # args: (x, w_q, w_sc, out, B, N, K, s)
            N = args[5].value if hasattr(args[5], "value") else int(args[5])
            return "lm_head_gemm" if N == self._vocab else "gemm_w8a16_body"
        if name == "lm_rerank_bf16_launch":
            return "lm_rerank_bf16"
        if name in (
            "embed_gather_1024_launch",
            "rmsnorm_1024_launch",
            "add_rmsnorm_1024_launch",
            "swiglu_packed_launch",
            "rmsnorm_1024_q8_g128_launch",
            "add_rmsnorm_1024_q8_g128_launch",
            "swiglu_packed_q8_g128_launch",
        ):
            return "norms_and_swiglu"
        return "misc"

    def __getattr__(self, name: str):
        orig = getattr(self._lib, name)
        if not name.endswith("_launch"):
            return orig

        def wrapped(*args):
            bucket = self._bucket(name, args)
            return self._rec(bucket, orig, *args)

        return wrapped


@torch.no_grad()
def _profile_with_events(bb_mod, vocab: int, fn, label: str, graph_ms: float | None = None) -> dict:
    events = []

    def rec(bucket: str, target, *args, **kwargs):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        res = target(*args, **kwargs)
        e1.record()
        events.append((bucket, e0, e1))
        return res

    orig_lib = bb_mod._bk_lib
    orig_w8a8 = bb_mod.w8a8_g128_gemm
    orig_w8a16 = bb_mod.w8a16_g128_gemm
    orig_gdn_pf = bb_mod.gdn_prefill_fast
    orig_sdpa = F.scaled_dot_product_attention
    orig_mm = torch.mm

    def w_w8a8(a_q, a_sc, b_q, b_sc, out, **kwargs):
        bkt = "lm_head_gemm" if b_q.shape[0] == vocab else "gemm_w8a8_body"
        return rec(bkt, orig_w8a8, a_q, a_sc, b_q, b_sc, out, **kwargs)

    def w_w8a16(x, w_q, w_sc, out, **kwargs):
        bkt = "lm_head_gemm" if w_q.shape[0] == vocab else "gemm_w8a16_body"
        return rec(bkt, orig_w8a16, x, w_q, w_sc, out, **kwargs)

    def w_gdn_pf(*args, **kwargs):
        return rec("gdn_prefill", orig_gdn_pf, *args, **kwargs)

    def w_sdpa(*args, **kwargs):
        return rec("attn_sdpa", orig_sdpa, *args, **kwargs)

    def w_mm(*args, **kwargs):
        return rec("gemm_ba_bf16", orig_mm, *args, **kwargs)

    torch.cuda.synchronize()
    w0, w1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    bb_mod._bk_lib = _LibProxy(orig_lib, rec, vocab)
    bb_mod.w8a8_g128_gemm = w_w8a8
    bb_mod.w8a16_g128_gemm = w_w8a16
    bb_mod.gdn_prefill_fast = w_gdn_pf
    F.scaled_dot_product_attention = w_sdpa
    torch.mm = w_mm
    try:
        w0.record()
        fn()
        w1.record()
        torch.cuda.synchronize()
    finally:
        bb_mod._bk_lib = orig_lib
        bb_mod.w8a8_g128_gemm = orig_w8a8
        bb_mod.w8a16_g128_gemm = orig_w8a16
        bb_mod.gdn_prefill_fast = orig_gdn_pf
        F.scaled_dot_product_attention = orig_sdpa
        torch.mm = orig_mm

    totals = collections.defaultdict(float)
    counts = collections.defaultdict(int)
    for bkt, e0, e1 in events:
        totals[bkt] += e0.elapsed_time(e1)
        counts[bkt] += 1
    sum_ms = sum(totals.values())
    wall_ms = w0.elapsed_time(w1)

    ordered = sorted(totals.items(), key=lambda kv: -kv[1])
    print(f"\n  [{label}] eager wall={wall_ms:.3f} ms, sum_events={sum_ms:.3f} ms"
          + (f", graph_replay={graph_ms:.3f} ms" if graph_ms is not None else ""))
    buckets = []
    for bkt, ms in ordered:
        pct = 100.0 * ms / max(sum_ms, 1e-9)
        buckets.append(dict(component=bkt, ms=round(ms, 4), pct=round(pct, 2), calls=counts[bkt]))
        print(f"    {bkt:<24} {ms:8.3f} ms  ({pct:5.1f}%)  calls={counts[bkt]}")
    return dict(
        label=label,
        eager_wall_ms=round(wall_ms, 3),
        sum_events_ms=round(sum_ms, 3),
        graph_replay_ms=round(graph_ms, 3) if graph_ms is not None else None,
        components=buckets,
    )


def run_part4_breakdown(mine, vocab: int) -> dict:
    print("\n=== Part 4: Per-Component L4 Timing Breakdown (Submission Only) ===")
    bb_mod = sys.modules.get("backbone")
    if bb_mod is None or not hasattr(bb_mod, "_bk_lib"):
        print("  Skipped: submission does not expose backbone._bk_lib hooks.")
        return {}

    out = {}

    # 1. prefill_b8_t4096
    g = torch.Generator(device="cuda").manual_seed(77)
    pr_pf = torch.randint(1000, 150000, (8, 4096), generator=g, device="cuda")
    mine.prefill(pr_pf, 4096)  # warmup JIT
    torch.cuda.synchronize()
    out["prefill_b8_t4096"] = _profile_with_events(
        bb_mod, vocab, lambda: mine.prefill(pr_pf, 4096), "prefill_b8_t4096"
    )
    del pr_pf
    torch.cuda.empty_cache()

    # 2. decode_b1_ctx4096 and decode_b64_ctx1024
    for label, B, T in [("decode_b1_ctx4096", 1, 4096), ("decode_b64_ctx1024", 64, 1024)]:
        pr = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
        nxt = torch.randint(1000, 150000, (B, 4), generator=g, device="cuda")
        mine.prefill(pr, T + 32)
        mine.decode(nxt[:, 0])  # warmup eager
        mine.decode(nxt[:, 1])  # capture CUDA graph
        torch.cuda.synchronize()

        # Measure 10 graph-replayed steps for reference
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for k in range(10):
            mine.decode(nxt[:, k % 4])
        e1.record()
        e1.synchronize()
        graph_ms = e0.elapsed_time(e1) / 10.0

        # Measure 1 eager _decode_step_body() at ~ctx=T with event instrumentation
        mine.prefill(pr, T + 32)
        mine.decode_ids_buf.copy_(nxt[:, 0])
        torch.cuda.synchronize()
        out[label] = _profile_with_events(
            bb_mod, vocab, mine._decode_step_body, label, graph_ms=graph_ms
        )
        del pr, nxt
        torch.cuda.empty_cache()

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission", nargs="?", default="my_submission")
    ap.add_argument("--out", default="l4_probe.json")
    a = ap.parse_args()

    t0 = time.time()
    sub = load_submission(a.submission)
    if sub.backbone is None:
        raise RuntimeError(f"Submission {a.submission} does not define class Backbone")

    path = model_path()
    dims = load_dims(path)
    weights = load_weights(path)
    base = SlotBackbone(weights, dims, baseline_slots())
    params = LayerParams(base.model)

    report = dict(
        submission=os.path.abspath(a.submission),
        env=collect_env(),
    )

    # Part 1: final scoring kernel shapes
    report["part1_kernels"] = run_part1(sub, params)
    torch.cuda.empty_cache()

    # Build Backbone with a PRIVATE copy of weights (never --share-weights)
    print("\n=== Building Backbone (private weight copy) ===")
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    mine = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated()
    mem_peak = torch.cuda.max_memory_allocated()
    report["backbone_init_vram"] = dict(
        before_mb=_mb(mem_before),
        after_mb=_mb(mem_after),
        delta_mb=_mb(mem_after - mem_before),
        peak_init_mb=_mb(mem_peak),
    )
    print(f"  VRAM before={_mb(mem_before)} MB, after={_mb(mem_after)} MB "
          f"(+{_mb(mem_after - mem_before)} MB), peak_init={_mb(mem_peak)} MB")

    # Part 2: final scoring E2E scenarios
    report["part2_e2e"] = run_part2(base, mine)

    # Part 3: dev + long-context accuracy drift check
    report["part3_accuracy"] = run_part3_accuracy(base, mine, dims.vocab)

    # Part 4: submission-only component breakdown
    del base
    torch.cuda.empty_cache()
    report["part4_breakdown"] = run_part4_breakdown(mine, dims.vocab)

    report["wall_seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved L4 probe report to: {a.out} ({report['wall_seconds']} s)")


if __name__ == "__main__":
    main()
