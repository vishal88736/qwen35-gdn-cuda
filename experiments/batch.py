"""Interleave a trial dispatch and the scale-only baseline with shared immutable weights."""
import json, sys, subprocess, statistics
from pathlib import Path
import torch
from gdnbench import load_submission, load_dims
from gdnbench.weights import load_weights

sub = load_submission(sys.argv[1] if len(sys.argv) > 1 else "my_submission")
tag = sys.argv[2] if len(sys.argv) > 2 else "batch"
model = sub.backbone(load_weights(), load_dims())
final = type(model)
ns = vars(sys.modules["backbone"]).copy()
src = subprocess.check_output(["git", "show", "f0ae4fd:my_submission/backbone.py"], text=True)
exec(src[src.index("class Backbone:"):], ns)
baseline = ns["Backbone"]
gen = torch.Generator(device="cuda").manual_seed(351)
results = {}
with torch.no_grad():
    for b, t in [(2, 512), (32, 256), (33, 137), (63, 129)]:
        prompt = torch.randint(1000, 150000, (b,t), device="cuda", generator=gen)
        steps = torch.randint(1000, 150000, (33,b), device="cuda", generator=gen).unbind()
        samples = {"base": [], "final": []}
        order = [("base", baseline), ("final", final)]
        for i in range(6):
            for key, cls in order:
                model._release_workspace()
                model.__class__ = cls
                model.prefill(prompt, t+33)
                model.decode(steps[0])
                model.decode(steps[1])
                model.prefill(prompt, t+33)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                start.record()
                for ids in steps[:-1]:
                    out = model.decode(ids)
                end.record()
                end.synchronize()
                samples[key].append(start.elapsed_time(end))
                assert torch.isfinite(out).all()
                assert torch.isfinite(model.decode(steps[-1])).all()
            order.reverse()
        results[f"{b}x{t}"] = samples
        print(b, {key: statistics.median(v) for key,v in samples.items()})
        Path(f"experiments/results/{tag}.json").write_text(json.dumps(results,indent=2))
