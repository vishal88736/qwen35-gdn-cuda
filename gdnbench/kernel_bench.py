"""Per-kernel evaluation: correctness against gdnbench/reference.py, then timing against the baseline.

For each kernel the submission provides:
  1. correctness on tiny/odd shapes, on every benchmark shape, and on real activations recorded from the model;
  2. timing on the benchmark shapes, alternating baseline and submission calls on the same input buffers;
  3. speedup = geometric mean over the benchmark shapes of (baseline time / submission time); 0 if any check fails.
"""
import math
import traceback

import torch
import torch.nn.functional as F

from . import reference as REF
from .settings import BENCH_SHAPES, CHECK_SHAPES, TOLERANCES
from .slots import SLOT_NAMES, baseline_slots
from .timing import L2Flush, Spin, interleaved

# How many tensors each kernel returns, and which positional arguments it updates in place.
# In-place arguments are compared after the call, as if they were extra outputs.
SPEC = {
    "conv1d_prefill": dict(n_out=2, inplace=()),
    "conv1d_decode": dict(n_out=1, inplace=(1,)),
    "gdn_prefill": dict(n_out=2, inplace=()),
    "gdn_decode": dict(n_out=1, inplace=(5,)),
    "gated_rmsnorm": dict(n_out=1, inplace=()),
}


# =============================================================== inputs
class LayerParams:
    """Real parameters of the model's Gated DeltaNet layers (conv weights, A_log, dt_bias, norm weight)."""

    def __init__(self, model):
        d = model.dims
        self.eps, self.H, self.D, self.C, self.K = d.eps, d.lin_heads, d.lin_dv, d.conv_dim, d.conv_k
        self.layers = [{k: L[k].clone() for k in ("conv_w", "A_log", "dt_bias", "norm_w")}
                       for L in model.layers if L["type"] == "linear_attention"]

    def pick(self, i):
        return self.layers[i % len(self.layers)]


def make_inputs(slot, shape, P: LayerParams, seed: int):
    """Random activations (fixed seed) with real layer parameters, in the exact form the pipeline passes them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    p = P.pick(seed)
    H, D, C, K = P.H, P.D, P.C, P.K

    def randn(*size, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*size, generator=g, device="cuda") * scale).to(dtype)

    if slot == "conv1d_prefill":
        B, T = shape
        return (randn(B, T, C), p["conv_w"])
    if slot == "conv1d_decode":
        return (randn(shape, C), randn(shape, C, K), p["conv_w"])
    if slot == "gdn_prefill":
        B, T = shape
        return (F.silu(randn(B, T, C, scale=1.5)), randn(B, T, H), randn(B, T, H), p["A_log"], p["dt_bias"])
    if slot == "gdn_decode":
        B = shape
        return (F.silu(randn(B, C, scale=1.5)), randn(B, H), randn(B, H), p["A_log"], p["dt_bias"],
                randn(B, H, D, D, scale=0.1, dtype=torch.float32))
    if slot == "gated_rmsnorm":
        return (randn(shape, D), randn(shape, D), p["norm_w"], P.eps)
    raise KeyError(slot)


def clone_args(args):
    return tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)


def record_real_inputs(model, token_ids, n_decode=2, layers=(0, 7, 17)):
    """Run the reference pipeline on real text and record what each slot receives in three Gated DeltaNet layers,
    during prefill and during decode. Returns {slot: [args, ...]} (tensors on the CPU)."""
    recorded = {n: [] for n in SLOT_NAMES}
    calls = {n: 0 for n in SLOT_NAMES}
    n_gdn = len(model.dims.gdn_layers)
    slots = baseline_slots()

    def recorder(name, fn):
        def wrapped(*args):
            if calls[name] % n_gdn in layers:
                recorded[name].append(tuple(a.cpu().clone() if isinstance(a, torch.Tensor) else a for a in args))
            calls[name] += 1
            return fn(*args)
        return wrapped
    for n in SLOT_NAMES:
        setattr(slots, n, recorder(n, getattr(slots, n)))
    B, T = token_ids.shape
    cache = model.new_cache(B, T + n_decode)
    logits = model.forward(token_ids, cache, slots)
    for _ in range(n_decode):
        logits = model.forward(logits[:, -1].argmax(-1, keepdim=True), cache, slots)
    return recorded


# =============================================================== correctness
def run_slot(fn, slot, args):
    """Call fn; return its outputs followed by the in-place arguments (after the call), as a list of tensors."""
    out = fn(*args)
    outs = list(out) if isinstance(out, (tuple, list)) else [out]
    if len(outs) != SPEC[slot]["n_out"]:
        raise ValueError(f"{slot} must return {SPEC[slot]['n_out']} tensor(s), got {len(outs)}")
    return outs + [args[i] for i in SPEC[slot]["inplace"]]


def reference_outputs(slot, args):
    return [t.detach() for t in run_slot(getattr(REF, slot), slot, clone_args(args))]


def compare(slot, outs, refs):
    """Check every output against the reference. Returns (ok, [metrics per tensor])."""
    ok, metrics = True, []
    for i, (o, r) in enumerate(zip(outs, refs)):
        tol_l2, tol_max = TOLERANCES[slot][i]
        m = dict(index=i)
        if not isinstance(o, torch.Tensor):
            m["error"] = f"output {i} is not a tensor"
        elif tuple(o.shape) != tuple(r.shape) or o.dtype != r.dtype:
            m["error"] = f"output {i}: got {tuple(o.shape)} {o.dtype}, expected {tuple(r.shape)} {r.dtype}"
        elif not torch.isfinite(o.float()).all():
            m["error"] = f"output {i} contains NaN/Inf"
        else:
            diff = o.float() - r.float()
            m["rel_l2"] = diff.norm().item() / max(r.float().norm().item(), 1e-30)
            m["max_rel"] = diff.abs().max().item() / max(r.float().abs().max().item(), 1e-30)
            if tol_l2 == 0.0 and tol_max == 0.0:
                if not torch.equal(o, r):
                    m["error"] = f"output {i} must match the reference exactly"
            elif m["rel_l2"] > tol_l2 or m["max_rel"] > tol_max:
                m["error"] = (f"output {i}: rel_l2 {m['rel_l2']:.2e} (limit {tol_l2:.0e}), "
                              f"max_rel {m['max_rel']:.2e} (limit {tol_max:.0e})")
        ok &= "error" not in m
        metrics.append(m)
    return ok, metrics


def check_case(fn, slot, args):
    """One correctness case: outputs within tolerance, no exceptions, inputs not modified."""
    refs = reference_outputs(slot, args)
    a = clone_args(args)
    originals = {i: x.clone() for i, x in enumerate(a) if isinstance(x, torch.Tensor) and i not in SPEC[slot]["inplace"]}
    try:
        outs = run_slot(fn, slot, a)
        torch.cuda.synchronize()
    except Exception as e:
        return False, [dict(error=f"raised {type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])]
    ok, metrics = compare(slot, outs, refs)
    for i, x in originals.items():
        if not torch.equal(a[i], x):
            ok = False
            metrics.append(dict(error=f"input argument {i} was modified (only the in-place state may be written)"))
    return ok, metrics


def shape_str(s):
    return "x".join(map(str, s)) if isinstance(s, tuple) else str(s)


# =============================================================== timing of one shape
def time_shape(slot, fn, base_fn, shape, P, flush, spin, quick):
    """Time baseline vs submission on one benchmark shape. Returns (timing dict, error or None)."""
    sets = [make_inputs(slot, shape, P, seed=1000 + k) for k in range(2)]      # two alternating input sets
    refs = [reference_outputs(slot, a) for a in sets]
    work = [clone_args(a) for a in sets]           # the buffers both candidates are called on
    inplace = SPEC[slot]["inplace"]
    errors = []

    def prepare(name, rep):                        # untimed: restore in-place state before every call
        for i in inplace:
            work[rep % 2][i].copy_(sets[rep % 2][i])

    def check(name, rep, out):                     # the submission's output is re-checked while it is timed
        if name == "submission":
            outs = (list(out) if isinstance(out, (tuple, list)) else [out]) + [work[rep % 2][i] for i in inplace]
            ok, m = compare(slot, outs, refs[rep % 2])
            if not ok:
                errors.append(f"output became wrong during timing: {m}")

    try:
        t = interleaved({"baseline": lambda rep: base_fn(*work[rep % 2]), "submission": lambda rep: fn(*work[rep % 2])},
                        prepare=prepare, flush=flush, spin=spin, check=check,
                        target_s=0.4 if quick else 1.5, min_reps=5 if quick else 10)
        # new data written into the same buffers must give the new answer (rules out caching results by pointer)
        for i, x in enumerate(make_inputs(slot, shape, P, seed=5000)):
            if isinstance(x, torch.Tensor):
                work[0][i].copy_(x)
        expected = reference_outputs(slot, work[0])          # before the call: in-place state is about to change
        ok, m = compare(slot, run_slot(fn, slot, work[0]), expected)
        if not ok:
            errors.append(f"stale result after new data was written into the same input buffers: {m}")
    except Exception as e:
        return None, f"raised during timing: {type(e).__name__}: {e}"
    return t, (errors[0] if errors else None)


# =============================================================== main entry
def evaluate_kernels(sub, provided, P: LayerParams, real_inputs, slots=SLOT_NAMES, quick=False, log=print):
    """Returns {slot: result} with result["speedup"] = geometric-mean speedup (0 = failed, 1 = not provided)."""
    base = baseline_slots()
    flush, spin = L2Flush(), Spin(1.0)
    results = {}
    for slot in slots:
        r = results[slot] = dict(provided=slot in provided, passed=None, speedup=None, correctness=[], timing=[])
        if slot not in provided:
            r["speedup"] = 1.0
            log(f"[{slot}] not provided (baseline is used)")
            continue
        fn = getattr(sub, slot)

        cases = [(f"shape {shape_str(s)}", make_inputs(slot, s, P, seed=100 + j))
                 for j, s in enumerate(CHECK_SHAPES[slot] + BENCH_SHAPES[slot])]
        cases += [(f"real activations #{j}", tuple(a.cuda() if isinstance(a, torch.Tensor) else a for a in args))
                  for j, args in enumerate(real_inputs.get(slot, []))]
        for name, args in cases:
            ok, metrics = check_case(fn, slot, args)
            r["correctness"].append(dict(case=name, ok=ok, metrics=metrics))
            if not ok:
                log(f"[{slot}] FAIL {name}: {[m['error'] for m in metrics if 'error' in m]}")
        r["passed"] = all(c["ok"] for c in r["correctness"])
        log(f"[{slot}] correctness: {sum(c['ok'] for c in r['correctness'])}/{len(cases)} cases passed")
        if not r["passed"]:
            r["speedup"] = 0.0
            continue

        speedups = []
        for s in BENCH_SHAPES[slot]:
            t, err = time_shape(slot, fn, getattr(base, slot), s, P, flush, spin, quick)
            if err:
                r["passed"], r["speedup"], r["timing_error"] = False, 0.0, f"{shape_str(s)}: {err}"
                log(f"[{slot}] FAIL at {shape_str(s)}: {err[:200]}")
                break
            sp = t["baseline"]["median_ms"] / t["submission"]["median_ms"]
            speedups.append(sp)
            r["timing"].append(dict(shape=shape_str(s), baseline_ms=round(t["baseline"]["median_ms"], 4),
                                    submission_ms=round(t["submission"]["median_ms"], 4), speedup=round(sp, 4),
                                    reps=t["baseline"]["reps"]))
            log(f"[{slot}] {shape_str(s):>9}: baseline {t['baseline']['median_ms']:9.4f} ms   "
                f"submission {t['submission']['median_ms']:9.4f} ms   {sp:7.2f}x")
            torch.cuda.empty_cache()
        if r["speedup"] is None:
            r["speedup"] = math.exp(sum(math.log(x) for x in speedups) / len(speedups))
    return results
