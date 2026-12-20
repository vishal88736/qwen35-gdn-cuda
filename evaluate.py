#!/usr/bin/env python3
"""Evaluate a submission on this machine: each kernel separately, then the whole model (the backbone).

    python evaluate.py SUBMISSION_DIR                      # kernels + end-to-end (a few minutes)
    python evaluate.py SUBMISSION_DIR --quick              # fewer timing repetitions, for development
    python evaluate.py SUBMISSION_DIR --slots gdn_decode   # only these kernels (comma-separated)
    python evaluate.py SUBMISSION_DIR --kernels-only       # skip the end-to-end part (or: --e2e-only)
    python evaluate.py SUBMISSION_DIR --test-set FILE      # end-to-end correctness on another test set (same format)
    python evaluate.py SUBMISSION_DIR --share-weights      # small GPUs: your Backbone gets the base model's tensors
    python evaluate.py --baseline                          # baseline vs itself: every speedup should be ~1.0

SUBMISSION_DIR must contain solution.py defining all five kernel functions (start from submission_template/, where
each calls the baseline). If solution.py also defines a class `Backbone`, the
end-to-end part uses it; otherwise it uses the organizers' pipeline with your kernels. Results: SUBMISSION_DIR/score.json.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission", nargs="?", help="directory containing solution.py")
    ap.add_argument("--baseline", action="store_true", help="evaluate the baseline as if it were a submission")
    ap.add_argument("--slots", help="comma-separated subset of kernels to evaluate")
    ap.add_argument("--kernels-only", action="store_true")
    ap.add_argument("--e2e-only", action="store_true")
    ap.add_argument("--test-set", help="JSON test set for the end-to-end correctness check (default: data/dev_test_set.json)")
    ap.add_argument("--share-weights", action="store_true",
                    help="give your Backbone the base model's weight tensors instead of a private copy (saves 1.5 GB; "
                         "development only: your Backbone must then not modify them in place)")
    ap.add_argument("--quick", action="store_true", help="fewer timing repetitions (less accurate)")
    ap.add_argument("--out", help="where to write the JSON report (default: SUBMISSION_DIR/score.json)")
    a = ap.parse_args()
    if not (a.submission or a.baseline):
        ap.error("give a submission directory or --baseline")

    import torch
    from gdnbench import SLOT_NAMES, baseline_slots, load_dims, load_submission, model_path
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import eval_token_ids, evaluate_e2e, load_test_set
    from gdnbench.kernel_bench import LayerParams, evaluate_kernels, record_real_inputs
    from gdnbench.slots import Submission
    from gdnbench.weights import load_weights

    t0 = time.time()
    if a.submission:
        sub = load_submission(a.submission)
        name = os.path.abspath(a.submission)
    else:
        sub, name = Submission(slots=baseline_slots(), provided=list(SLOT_NAMES), backbone=None), "baseline"
    kernels = [s.strip() for s in a.slots.split(",")] if a.slots else list(SLOT_NAMES)
    print(f"evaluating: {name}\nkernels provided: {sub.provided or 'none (baseline everywhere)'}\n"
          f"backbone: {'the submission`s Backbone class' if sub.backbone else 'organizers` pipeline with the submission`s kernels'}\n")

    path = model_path()
    dims = load_dims(path)
    weights = load_weights(path)
    base = SlotBackbone(weights, dims, baseline_slots())             # the base model and the baseline backbone
    report = dict(submission=name, kernels_provided=sub.provided, own_backbone=sub.backbone is not None,
                  gpu=torch.cuda.get_device_name(0))
    if not a.e2e_only:
        params = LayerParams(base.model)
        real_inputs = record_real_inputs(base.model, eval_token_ids(2, 300))
    if not a.kernels_only:
        try:
            if sub.backbone is not None:
                # a private copy of the weights, so a backbone can't change the base model it is compared with
                mine = sub.backbone(dict(weights) if a.share_weights else {k: v.clone() for k, v in weights.items()}, dims)
            else:
                mine = SlotBackbone(weights, dims, sub.slots)
        except Exception as e:  # a backbone that can't be built scores 0 end to end; the kernels are still evaluated
            mine, err = None, f"building the backbone: {type(e).__name__}: {e}"
            print(f"[e2e] FAIL ({err[:300]})")
            report["e2e"] = dict(correctness=dict(passed=False, error=err), timing=[], speedup=0.0)
        if mine is not None:
            test_set = load_test_set(a.test_set)
            report["e2e"] = evaluate_e2e(base, mine, dims.vocab, test_set, quick=a.quick)
        report["e2e"]["test_set"] = a.test_set or "data/dev_test_set.json"
        report["e2e"]["shared_weights"] = bool(a.share_weights and sub.backbone is not None)
        del mine
    del base, weights
    torch.cuda.empty_cache()
    if not a.e2e_only:
        report["kernels"] = evaluate_kernels(sub.slots, sub.provided, params, real_inputs, slots=kernels, quick=a.quick)
    report["wall_seconds"] = round(time.time() - t0, 1)

    print("\n=============================== RESULTS ===============================")
    if "kernels" in report:
        print(f"{'kernel':<16}{'status':<14}{'speedup':>9}")
        for slot, r in report["kernels"].items():
            status = "not provided" if not r["provided"] else ("correct" if r["passed"] else "FAILED")
            print(f"{slot:<16}{status:<14}{r['speedup']:>8.2f}x")
    if "e2e" in report:
        e = report["e2e"]
        why = e.get("error") or e["correctness"].get("error") or ("" if e["correctness"]["passed"] else "top-1/KL limits")
        print(f"{'end-to-end':<16}{'FAILED' if why else 'correct':<14}{e['speedup']:>8.2f}x"
              + (f"   ({why[:100]})" if why else f"   (geometric mean of {len(e['timing'])} scenarios)"))
    out = a.out or os.path.join(os.path.abspath(a.submission) if a.submission else HERE, "score.json")
    json.dump(report, open(out, "w"), indent=2, default=str)
    print(f"report: {out}   ({report['wall_seconds']} s)")


if __name__ == "__main__":
    main()
