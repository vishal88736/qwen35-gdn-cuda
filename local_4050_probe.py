#!/usr/bin/env python3
"""Local 6 GB VRAM final-scoring-shape verification & profiling probe.

Never holds baseline SlotBackbone and submission Backbone on GPU simultaneously.
Does NOT modify gdnbench/, evaluate.py, or my_submission/.

Usage:
    python local_4050_probe.py [SUBMISSION_DIR] [--out local_4050_probe.json]
"""
import argparse
import collections
import gc
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.kernel_bench import LayerParams, check_case, make_inputs, shape_str, time_shape
from gdnbench.timing import L2Flush, Spin
from gdnbench.weights import load_weights

PART1_SHAPES = {
    "gdn_prefill": [(64, 512), (1, 16384)],
    "gdn_decode": [512, 64],
    "gated_rmsnorm": [1_048_576, 1_024],
    "conv1d_prefill": [(64, 512), (1, 16384)],
    "conv1d_decode": [512, 64],
}

BW_BOUND_SLOTS = {"gdn_decode", "gated_rmsnorm", "conv1d_prefill", "conv1d_decode"}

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
]


def _mb(nbytes: int) -> float:
    return round(nbytes / (1024.0 * 1024.0), 1)


def _clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def logical_io_bytes(slot: str, shape, P: LayerParams) -> int | None:
    C, H, D, K = P.C, P.H, P.D, P.K
    if slot == "conv1d_prefill":
        B, T = shape
        return (2 * B * T * C + C * K + B * C * K) * 2
    if slot == "conv1d_decode":
        B = shape
        return (2 * B * C + 2 * B * C * K + C * K) * 2
    if slot == "gdn_decode":
        B = shape
        return B * C * 2 + 2 * B * H * 2 + 2 * H * 4 + B * H * D * 2 + 2 * B * H * D * D * 4
    if slot == "gated_rmsnorm":
        N = shape
        return 3 * N * D * 2 + D * 4
    return None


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


def run_part1(sub, params: LayerParams) -> dict:
    print("\n=== Part 1: All 10 Final Scoring Kernel Shapes (RTX 4050, quick=True) ===", flush=True)
    base = baseline_slots()
    flush, spin = L2Flush(), Spin(1.0)
    results = {}
    for slot, shapes in PART1_SHAPES.items():
        fn = getattr(sub.slots, slot)
        base_fn = getattr(base, slot)
        slot_rows = []
        for j, s in enumerate(shapes):
            s_str = shape_str(s)
            row = dict(shape=s_str, passed=False)
            args = None
            try:
                args = make_inputs(slot, s, params, seed=2000 + j)
                ok, metrics = check_case(fn, slot, args)
                worst_l2 = max((m.get("rel_l2", 0.0) for m in metrics), default=None)
                worst_max = max((m.get("max_rel", 0.0) for m in metrics), default=None)
                row.update(passed=bool(ok), worst_rel_l2=worst_l2, worst_max_rel=worst_max, metrics=metrics)
                if not ok:
                    row["error"] = "; ".join(m["error"] for m in metrics if "error" in m)
                    print(f"  [{slot:<14}] {s_str:>10}  FAIL  {row['error'][:160]}", flush=True)
                else:
                    t, terr = time_shape(slot, fn, base_fn, s, params, flush, spin, quick=True)
                    if terr:
                        row["passed"] = False
                        row["error"] = terr
                        print(f"  [{slot:<14}] {s_str:>10}  FAIL (timing)  {terr[:160]}", flush=True)
                    else:
                        b_ms = t["baseline"]["median_ms"]
                        s_ms = t["submission"]["median_ms"]
                        sp = b_ms / s_ms
                        nbytes = logical_io_bytes(slot, s, params)
                        bw = (nbytes / (s_ms * 1e-3) / 1e9) if nbytes is not None else None
                        proj_l4_ms = (s_ms * 0.64) if slot in BW_BOUND_SLOTS else None
                        row.update(
                            baseline_ms=round(b_ms, 4),
                            submission_ms=round(s_ms, 4),
                            speedup=round(sp, 4),
                            eff_bw_gbs=round(bw, 1) if bw is not None else None,
                            proj_l4_ms=round(proj_l4_ms, 4) if proj_l4_ms is not None else None,
                        )
                        bw_str = f"{bw:6.1f} GB/s" if bw is not None else "       N/A"
                        l4_str = f"L4~{proj_l4_ms:7.4f} ms" if proj_l4_ms is not None else "L4~     compute"
                        e_str = ", ".join(
                            f"o{m['index']}:({m['rel_l2']:.1e}/{m['max_rel']:.1e})"
                            for m in metrics if "rel_l2" in m
                        )
                        print(f"  [{slot:<14}] {s_str:>10}  PASS  base {b_ms:8.4f} ms  sub {s_ms:8.4f} ms  "
                              f"{sp:6.2f}x  {bw_str}  {l4_str}  {e_str}", flush=True)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                print(f"  [{slot:<14}] {s_str:>10}  FAIL  {row['error'][:160]}", flush=True)
            finally:
                del args
                _clear_gpu()
            slot_rows.append(row)
        results[slot] = slot_rows
    del flush, spin
    _clear_gpu()
    return results


class _LibProxy:
    def __init__(self, lib, recorder, vocab: int):
        self._lib = lib
        self._rec = recorder
        self._vocab = vocab

    def _bucket(self, name: str, args):
        if name == "conv1d_prefill_strided_launch":
            return "conv1d_prefill_strided"
        if name == "conv1d_decode_strided_launch":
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
            return self._rec(self._bucket(name, args), orig, *args)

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

    def w_w8a8(a_q, a_sc, b_q, b_sc, out, *args, **kwargs):
        bkt = "lm_head_gemm" if b_q.shape[0] == vocab else "gemm_w8a8_body"
        return rec(bkt, orig_w8a8, a_q, a_sc, b_q, b_sc, out, *args, **kwargs)

    def w_w8a16(x, w_q, w_sc, out):
        bkt = "lm_head_gemm" if w_q.shape[0] == vocab else "gemm_w8a16_body"
        return rec(bkt, orig_w8a16, x, w_q, w_sc, out)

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
    print(f"    [{label}] eager wall={wall_ms:.3f} ms, sum_events={sum_ms:.3f} ms"
          + (f", graph_replay={graph_ms:.3f} ms" if graph_ms is not None else ""), flush=True)
    buckets = []
    for bkt, ms in ordered:
        pct = 100.0 * ms / max(sum_ms, 1e-9)
        buckets.append(dict(component=bkt, ms=round(ms, 4), pct=round(pct, 2), calls=counts[bkt]))
        print(f"      {bkt:<24} {ms:8.3f} ms  ({pct:5.1f}%)  calls={counts[bkt]}", flush=True)
    return dict(
        label=label,
        eager_wall_ms=round(wall_ms, 3),
        sum_events_ms=round(sum_ms, 3),
        graph_replay_ms=round(graph_ms, 3) if graph_ms is not None else None,
        components=buckets,
    )


@torch.no_grad()
def _diag_oom_prefill_buffers(B: int, T: int, dims) -> dict:
    N = B * T
    dt_bytes = 2
    sizes = {
        "gdn_packed [N,8192] bf16": N * 8192 * dt_bytes,
        "qkv_c [N,6144] bf16": N * 6144 * dt_bytes,
        "mlp_gu [N,7168] bf16": N * 7168 * dt_bytes,
        "attn_packed [N,5120] bf16": N * 5120 * dt_bytes,
        "q_attn [B,8,T,256] bf16": B * 8 * T * 256 * dt_bytes,
        "cache_k+v (6L) bf16": 6 * 2 * B * 2 * T * 256 * dt_bytes,
        "ssm_states (18L) fp16": 18 * B * 16 * 128 * 128 * 2,
        "gdn_A [B*16*NT,64,64] bf16": B * 16 * ((T + 63) // 64) * 64 * 64 * dt_bytes,
        "o_gdn [B,T,16,128] bf16": B * T * 16 * 128 * dt_bytes,
        "norm/res/q8/misc": N * (1024 * 4 + 2048 * 2 + 3584 + 1024 * 2),
    }
    return {k: _mb(v) for k, v in sizes.items()}


@torch.no_grad()
def run_part2(sub, dims, model_dir: str) -> tuple[list[dict], dict, dict]:
    print("\n=== Part 2: All 5 Final Scoring E2E Scenarios (Submission Standalone) ===", flush=True)
    weights = load_weights(model_dir)
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    mine = sub.backbone(weights, dims)
    del weights
    _clear_gpu()
    mem_after = torch.cuda.memory_allocated()
    mem_peak = torch.cuda.max_memory_allocated()
    init_vram = dict(before_mb=_mb(mem_before), after_mb=_mb(mem_after), peak_init_mb=_mb(mem_peak))
    print(f"  Backbone standalone VRAM: after={_mb(mem_after)} MB, peak_init={_mb(mem_peak)} MB", flush=True)

    rows = []
    breakdowns = {}
    bb_mod = sys.modules.get("backbone")

    for sc in PART2_SCENARIOS:
        name = sc["name"]
        B, T = sc["batch"], sc["prompt"]
        steps = sc.get("steps", 0)
        row = dict(scenario=name, kind=sc["kind"], batch=B, prompt=T, steps=steps, passed=False)
        try:
            g = torch.Generator(device="cuda").manual_seed(42)
            pr = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
            if sc["kind"] == "prefill":
                # Warmup
                torch.cuda.reset_peak_memory_stats()
                out = mine.prefill(pr, T)
                torch.cuda.synchronize()
                if not torch.isfinite(out.float()).all().item():
                    raise RuntimeError("non-finite logits in warmup")
                del out
                # Timed 3 rounds
                times = []
                torch.cuda.reset_peak_memory_stats()
                for r in range(3):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    e0.record()
                    out = mine.prefill(pr, T)
                    e1.record()
                    e1.synchronize()
                    times.append(e0.elapsed_time(e1))
                    del out
                pa = torch.cuda.max_memory_allocated()
                pr_m = torch.cuda.max_memory_reserved()
                med = statistics.median(times)
                row.update(
                    passed=True,
                    latency_ms=round(med, 3),
                    unit="ms per prefill",
                    peak_alloc_mb=_mb(pa),
                    peak_reserved_mb=_mb(pr_m),
                )
                print(f"  {name:<20} PASS  {med:9.2f} ms  VRAM alloc/res {_mb(pa):7.1f}/{_mb(pr_m):7.1f} MB", flush=True)
                if name == "prefill_b8_t4096" and bb_mod is not None:
                    breakdowns[name] = _profile_with_events(
                        bb_mod, dims.vocab, lambda: mine.prefill(pr, T), name
                    )
            else:
                nxt = torch.randint(1000, 150000, (B, steps), generator=g, device="cuda")
                # Warmup + graph capture
                mine.prefill(pr, T + steps)
                mine.decode(nxt[:, 0])
                mine.decode(nxt[:, 1])
                torch.cuda.synchronize()
                # 3 rounds, all 32 decode steps timed together
                times = []
                pa = pr_m = 0
                for r in range(3):
                    mine.prefill(pr, T + steps)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for st in range(steps):
                        out = mine.decode(nxt[:, st])
                    e1.record()
                    e1.synchronize()
                    if not torch.isfinite(out.float()).all().item():
                        raise RuntimeError(f"non-finite logits on round {r}")
                    times.append(e0.elapsed_time(e1))
                    pa = max(pa, torch.cuda.max_memory_allocated())
                    pr_m = max(pr_m, torch.cuda.max_memory_reserved())
                med = statistics.median(times)
                row.update(
                    passed=True,
                    latency_ms=round(med, 3),
                    per_step_ms=round(med / steps, 3),
                    unit="total ms (32 decode steps)",
                    peak_alloc_mb=_mb(pa),
                    peak_reserved_mb=_mb(pr_m),
                )
                print(f"  {name:<20} PASS  {med:9.2f} ms ({med/steps:.2f} ms/step)  "
                      f"VRAM alloc/res {_mb(pa):7.1f}/{_mb(pr_m):7.1f} MB", flush=True)
                if bb_mod is not None:
                    mine.prefill(pr, T + steps)
                    mine.decode_ids_buf.copy_(nxt[:, 0])
                    torch.cuda.synchronize()
                    breakdowns[name] = _profile_with_events(
                        bb_mod, dims.vocab, mine._decode_step_body, name, graph_ms=med / steps
                    )
                del nxt
            del pr
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            pa = torch.cuda.max_memory_allocated()
            pr_m = torch.cuda.max_memory_reserved()
            row["peak_alloc_mb"] = _mb(pa)
            row["peak_reserved_mb"] = _mb(pr_m)
            print(f"  {name:<20} FAIL  {row['error'][:180]}  (peak {_mb(pa):.1f}/{_mb(pr_m):.1f} MB)", flush=True)
            if name == "prefill_b8_t4096":
                est = _diag_oom_prefill_buffers(B, T, dims)
                row["estimated_buffers_mb"] = est
                print(f"    Estimated prefill_b8_t4096 buffers (MB): {est}", flush=True)
        finally:
            if hasattr(mine, "_release_workspace"):
                mine._release_workspace()
            _clear_gpu()
        rows.append(row)

    del mine
    _clear_gpu()
    return rows, init_vram, breakdowns


@torch.no_grad()
def run_part3_long_ctx(sub, dims, model_dir: str) -> dict:
    print("\n=== Part 3: Long-Context Accuracy Check (CPU Offload, T=1024..4096) ===", flush=True)
    with open(os.path.join(HERE, "data", "eval_tokens.json"), "r", encoding="utf-8") as f:
        eval_toks = json.load(f)["token_ids"]

    batches = [(name, *_build_long_batch(eval_toks, B, T, D)) for name, B, T, D in LONG_CTX_CONFIGS]

    # Step A: exact BF16 SlotBackbone -> save logits to CPU RAM
    ref_cpu = {}
    weights = load_weights(model_dir)
    base = SlotBackbone(weights, dims, baseline_slots())
    for name, prompt, cont in batches:
        T, D = prompt.shape[1], cont.shape[1]
        seq = [base.prefill(prompt, T + D).cpu()]
        for j in range(D - 1):
            seq.append(base.decode(cont[:, j]).cpu())
        ref_cpu[name] = seq
        base.cache = None
        _clear_gpu()
    del base, weights
    _clear_gpu()

    # Step B: submission Backbone -> compare against CPU reference logits in fp64
    weights = load_weights(model_dir)
    mine = sub.backbone(weights, dims)
    del weights
    _clear_gpu()

    results = {}
    for name, prompt, cont in batches:
        T, D = prompt.shape[1], cont.shape[1]
        agree, strict, kls, finite = [], [], [], True
        for j in range(D):
            ls = mine.prefill(prompt, T + D) if j == 0 else mine.decode(cont[:, j - 1])
            lb = ref_cpu[name][j].to("cuda")
            mine_top = ls.argmax(-1)
            agree.append(lb.gather(-1, mine_top[:, None])[:, 0] == lb.max(-1).values)
            strict.append(lb.argmax(-1) == mine_top)
            a = F.log_softmax(lb.double(), -1)
            b = F.log_softmax(ls.double(), -1)
            kls.append((a.exp() * (a - b)).sum(-1))
            finite &= bool(torch.isfinite(ls.float()).all())
        agree_t = torch.cat(agree).float()
        kls_t = torch.cat(kls)
        r = dict(
            top1=round(agree_t.mean().item(), 6),
            top1_strict=round(torch.cat(strict).float().mean().item(), 6),
            positions=int(agree_t.numel()),
            mismatches=int((agree_t == 0).sum().item()),
            kl_mean=float(kls_t.mean().item()),
            kl_max=float(kls_t.max().item()),
            finite=finite,
            passed=bool(finite and agree_t.mean().item() >= 0.98 and kls_t.mean().item() <= 1e-2),
        )
        results[name] = r
        print(f"  {name:<20} top1={r['top1']:.4f} ({r['mismatches']:2d}/{r['positions']:3d} miss)  "
              f"strict={r['top1_strict']:.4f}  kl_mean={r['kl_mean']:.2e}  kl_max={r['kl_max']:.2e}  "
              f"{'PASS' if r['passed'] else 'FAIL'}", flush=True)
        if hasattr(mine, "_release_workspace"):
            mine._release_workspace()
        _clear_gpu()

    del mine, ref_cpu
    _clear_gpu()
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission", nargs="?", default="my_submission")
    ap.add_argument("--out", default="local_4050_probe.json")
    a = ap.parse_args()

    t0 = time.time()
    sub = load_submission(a.submission)
    if sub.backbone is None:
        raise RuntimeError(f"Submission {a.submission} does not define class Backbone")

    path = model_path()
    dims = load_dims(path)
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({_mb(props.total_memory)} MB, sm_{props.major}{props.minor}, "
          f"{props.multi_processor_count} SMs, L2 {_mb(props.L2_cache_size)} MB)", flush=True)

    # Extract LayerParams, immediately release base + weights before Part 1
    weights = load_weights(path)
    base = SlotBackbone(weights, dims, baseline_slots())
    params = LayerParams(base.model)
    del base, weights
    _clear_gpu()

    part1 = run_part1(sub, params)
    part2, init_vram, breakdowns = run_part2(sub, dims, path)
    part3 = run_part3_long_ctx(sub, dims, path)

    report = dict(
        submission=os.path.abspath(a.submission),
        gpu=props.name,
        sms=props.multi_processor_count,
        init_vram=init_vram,
        part1_kernels=part1,
        part2_e2e=part2,
        part2_breakdowns=breakdowns,
        part3_long_ctx=part3,
        wall_seconds=round(time.time() - t0, 1),
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved report to {a.out} ({report['wall_seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
