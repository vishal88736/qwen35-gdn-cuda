"""Evaluate controlled precision reversions against identical BF16 reference logits."""
import gc
import json
from pathlib import Path
import sys

import torch
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
from gdnbench.weights import load_weights

ROOT = Path("experiments")
HISTORICAL = Path("../scratch_stage18")
BUILDS = {
    "compact21": ROOT / ".build/compact21",
    "shared_fp8": HISTORICAL / "shared_fp8",
    "shared_fp16": HISTORICAL / "shared",
    "group_prefill": HISTORICAL / "q6_fp8",
}
result_path = ROOT / "results/kl22.json"
dims = load_dims()
weights = load_weights()
reference = SlotBackbone(weights, dims, baseline_slots())
tests = [("dev", prompt, cont) for prompt, cont in load_test_set()]
tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
case = make_test_set([tokens], [(32, 256, 96)], seed=810)["batches"][0]
tests.append(("stress", *(torch.tensor(case[k], device="cuda") for k in ("prompt", "continuation"))))
references = []
for name, prompt, cont in tests:
    steps = cont.T if name == "stress" else cont.T[:-1]
    references.append(
        [reference.prefill(prompt, prompt.size(1) + cont.size(1)).cpu()]
        + [reference.decode(token).cpu() for token in steps]
    )
    reference.cache = None
del reference
gc.collect()
torch.cuda.empty_cache()
print("BF16 references ready")

def clear_modules(path, previous_modules):
    for name in set(sys.modules) - previous_modules:
        location = getattr(sys.modules[name], "__file__", None)
        if location and Path(location).resolve().is_relative_to(path.resolve()):
            del sys.modules[name]

def instrument(path, model, namespace):
    source = (path / "backbone.py").read_text()
    source = source[source.index("class Backbone:"):]
    source = source.replace("use_sage = T >= 128", "use_sage = T >= 128 and not self.bf16_prefill_attention")
    source = source.replace(
        "        if B >= 8:\n            _check(\n                _bk_lib.lm_rerank_bf16_1pass_launch",
        "        if self.exact_head:\n"
        "            logits.copy_(F.linear(norm_last, self.embed))\n"
        "        elif not self.skip_rerank and B >= 8:\n"
        "            _check(\n                _bk_lib.lm_rerank_bf16_1pass_launch", 1)
    prefill, decode = source.split("    def _decode_step_body(", 1)
    def skip_branch(text):
        return text.replace("        else:\n            _check(\n                _bk_lib.lm_rerank_bf16_launch",
                            "        elif not self.exact_head and not self.skip_rerank:\n"
                            "            _check(\n                _bk_lib.lm_rerank_bf16_launch")
    decode = decode.replace(
        "        if B >= 8:\n            _check(\n                _bk_lib.lm_rerank_bf16_1pass_launch",
        "        if self.exact_head:\n"
        "            self.decode_logits_buf.copy_(F.linear(norm_buf, self.embed))\n"
        "        elif not self.skip_rerank and B >= 8:\n"
        "            _check(\n                _bk_lib.lm_rerank_bf16_1pass_launch", 1)
    source = skip_branch(prefill) + "    def _decode_step_body(" + skip_branch(decode)
    # This branch applies only to the compact build's existing W6 decode projections.
    if path.name == "compact21":
        source = source.replace("                elif B == 1:\n                    lo, hi, sc = L[\"proj6\"]",
                                "                elif B == 1 and not self.w8_decode_qkv:\n"
                                "                    lo, hi, sc = L[\"proj6\"]")
    assert source.count("if self.exact_head:") == 2
    exec(source, namespace)
    model.__class__ = namespace["Backbone"]

def to_metrics(rows):
    positions = sum(x["positions"] for x in rows)
    misses = sum(x["misses"] for x in rows)
    return dict(positions=positions, misses=misses, top1=1-misses/positions,
                kl=sum(x["kl_sum"] for x in rows)/positions)

def evaluate(model, selected_batch=None):
    rows = []
    for (name, prompt, cont), refs in zip(tests, references, strict=True):
        if selected_batch is not None and len(prompt) != selected_batch:
            continue
        stats = {}
        for j, ref in enumerate(refs):
            logits = model.decode(cont[:, j-1]) if j else model.prefill(prompt, prompt.size(1) + cont.size(1))
            if name == "stress" and j == 0:
                continue
            match, _, divergence, finite = _compare(ref.cuda(), logits, dims.vocab)
            assert finite
            phase = "decode" if j else "prefill"
            row = stats.setdefault(phase, dict(phase=phase, set=name, batch=len(prompt),
                context=prompt.size(1), positions=0, misses=0, kl_sum=0.0))
            row["positions"] += len(prompt)
            row["misses"] += int((~match).sum())
            row["kl_sum"] += float(divergence.sum())
        rows.extend(stats.values())
    output = {"rows": rows}
    for name in ("dev", "stress"):
        subset = [row for row in rows if row["set"] == name]
        if subset:
            output[name] = to_metrics(subset)
    return output

report = {}
for build, path in BUILDS.items():
    previous_modules = set(sys.modules)
    model = load_submission(str(path)).backbone(dict(weights), dims)
    instrument(path, model, vars(sys.modules["backbone"]).copy())
    policies = {"original": {}}
    if build in ("compact21", "shared_fp8"):
        policies.update(exact_head={"exact_head": True},
                        bf16_prefill_attention={"bf16_prefill_attention": True},
                        coarse_only={"skip_rerank": True})
    if build == "compact21":
        policies["w8_b1_qkv"] = {"w8_decode_qkv": True, "selected_batch": 1}
    report[build] = {}
    for label, flags in policies.items():
        model._release_workspace()
        for flag in ("exact_head", "bf16_prefill_attention", "skip_rerank", "w8_decode_qkv"):
            setattr(model, flag, flags.get(flag, False))
        data = evaluate(model, flags.get("selected_batch"))
        report[build][label] = data
        summary = {key: value for key, value in data.items() if key != "rows"}
        print(build, label, summary)
        result_path.write_text(json.dumps(report, indent=2) + "\n")
    model._release_workspace()
    del model
    clear_modules(path, previous_modules)
    gc.collect()
    torch.cuda.empty_cache()
