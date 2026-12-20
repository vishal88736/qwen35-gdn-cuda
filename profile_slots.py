#!/usr/bin/env python3
"""Where the time goes in the organizers' pipeline: how much of each end-to-end scenario the five kernel slots cost.

Method: each scenario is run (a) with the given kernels, (b) with one slot at a time replaced by a "null" stub
that only allocates its outputs, and (c) with all five slots nulled. The time difference is what that slot costs
inside the real, asynchronous pipeline, and t(a) / t(c) is the end-to-end speedup you would get if all five
kernels took zero time: the ceiling for that scenario.

    python profile_slots.py                    # the baseline kernels
    python profile_slots.py SUBMISSION_DIR     # your kernels
"""
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, HERE)

import torch  # noqa: E402

from gdnbench import SLOT_NAMES, baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402
from gdnbench.e2e_bench import run_scenario  # noqa: E402
from gdnbench.settings import E2E_SCENARIOS  # noqa: E402

NULL = {  # same output shapes/dtypes, no work (values are garbage; only used for timing)
    "conv1d_prefill": lambda x, w: (x, torch.empty(x.shape[0], x.shape[2], w.shape[1], dtype=x.dtype, device=x.device)),
    "conv1d_decode": lambda x, st, w: x,
    "gdn_prefill": lambda qkv, a, b, A, dt: (
        torch.empty(*qkv.shape[:2], A.numel(), qkv.shape[-1] // (3 * A.numel()), dtype=qkv.dtype, device=qkv.device),
        torch.empty(qkv.shape[0], A.numel(), qkv.shape[-1] // (3 * A.numel()), qkv.shape[-1] // (3 * A.numel()),
                    dtype=torch.float32, device=qkv.device)),
    "gdn_decode": lambda qkv, a, b, A, dt, st: torch.empty(qkv.shape[0], A.numel(), qkv.shape[-1] // (3 * A.numel()),
                                                           dtype=qkv.dtype, device=qkv.device),
    "gated_rmsnorm": lambda x, z, w, eps: x,
}


def with_nulls(slots, nulled):
    s = baseline_slots()
    for n in SLOT_NAMES:
        setattr(s, n, NULL[n] if n in nulled else getattr(slots, n))
    return s


def med(model, slots, sc, reps=3):
    bb = SlotBackbone(*model, slots)
    run_scenario(bb, sc)
    t = []
    for _ in range(reps):
        t.append(run_scenario(bb, sc))
        torch.cuda.empty_cache()
    return statistics.median(t)


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    slots = load_submission(arg).slots if arg else baseline_slots()
    model = (load_weights(model_path()), load_dims(model_path()))           # (weights, dims), shared by every run
    print(f"{'scenario':<20}{'total ms':>10}{'no-slots ms':>12}{'slot share':>11}{'ceiling':>9}   cost per slot (ms)")
    for sc in E2E_SCENARIOS:
        used = [n for n in SLOT_NAMES if (n.endswith("prefill") and sc["kind"] == "prefill")
                or (n.endswith("decode") and sc["kind"] == "decode") or n == "gated_rmsnorm"]
        full = med(model, slots, sc)
        none = med(model, with_nulls(slots, set(SLOT_NAMES)), sc)
        per = {n: full - med(model, with_nulls(slots, {n}), sc) for n in used}
        unit = "/step" if sc["kind"] == "decode" else ""
        print(f"{sc['name']:<20}{full:10.3f}{none:12.3f}{1 - none / full:11.1%}{full / none:8.2f}x   "
              + ", ".join(f"{n} {v:.3f}" for n, v in per.items()) + f"   (ms{unit})")


if __name__ == "__main__":
    main()
