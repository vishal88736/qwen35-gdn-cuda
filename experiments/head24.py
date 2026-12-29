"""Packed W6 decoder-only LM head for medium batches, with accuracy and latency probes."""
from pathlib import Path
from statistics import median
import sys
import json
import torch

from experiments.head24_kernel import deinterleave, extra_margin, launch

helpers = Path("experiments/kl22.py").read_text()
exec(helpers[:helpers.index("report = {}")])
path = BUILDS["compact21"]
sub = load_submission(str(path))
native = vars(sys.modules["backbone"]).copy()
model = sub.backbone(dict(weights), dims)
del weights
torch.cuda.empty_cache()
ptr,ctypes,stream = native["ptr"],native["ctypes"],native["stream"]
lib = native["_bk_lib"]
w6 = (model.lm_w6_lo4, model.lm_w6_hi2, model.lm_w6_sc)
variant = "head24_margin6" if extra_margin else ("head24_deinterleave" if deinterleave else "head24")
result_path = Path("experiments/results") / (variant + ".json")
report = {"projection": {}, "policies": {}}

def save():
    result_path.write_text(json.dumps(report,indent=2)+"\n")

def rotate(x, rotated):
    native["_check"](lib.fwht_1024_copy_launch(ptr(x),ptr(rotated),ctypes.c_int(len(x)),stream()),"head rotation")

g = torch.Generator(device="cuda").manual_seed(602)
x = torch.randn(32,1024,device="cuda",dtype=torch.bfloat16,generator=g)*0.3
rotated = torch.empty_like(x)
rotate(x,rotated)
rows = 1024
expected = torch.empty((32,rows),device="cuda",dtype=torch.bfloat16)
sample = torch.empty_like(expected)
lib.w6a16_g128_lm_gemv_launch(ptr(rotated),*map(ptr,w6),ptr(expected),ctypes.c_int(32),ctypes.c_int(rows),stream())
launch(rotated,*w6,sample)
torch.testing.assert_close(expected,sample,rtol=.008,atol=.005)
print("W6 kernel matches existing two-row reference within BF16 rounding")

out = torch.empty((32,dims.vocab),device="cuda",dtype=torch.bfloat16)
specs = {
    "t32x32s2":(32,32,2,4,False), "t32x64s2":(32,64,2,4,False),
    "t32x64s3":(32,64,3,4,False), "t32x128s2":(32,128,2,4,False),
    "t32x128s3":(32,128,3,8,False), "t32x64_weight_scale":(32,64,2,4,True),
    "t32x128_weight_scale":(32,128,2,4,True),
}
def w8_run():
    native["w8a16_g128_gemm"](x,model.lm_q,model.lm_sc,out)
def w6_original():
    rotate(x,rotated)
    native["_check"](lib.w6a16_g128_lm_gemv_launch(
        ptr(rotated),*map(ptr,w6),ptr(out),ctypes.c_int(32),ctypes.c_int(dims.vocab),stream()),"W6 two-row")
def w6_tiled(spec):
    rotate(x,rotated)
    return launch(rotated,*w6,out,*spec)

methods = {"w8": w8_run, "w6_two_row": w6_original}
for key,spec in specs.items():
    methods[key] = lambda spec=spec: w6_tiled(spec)
flush = torch.empty(48*1024*1024,device="cuda",dtype=torch.uint8)
for iteration in range(8):
    for name,method in list(methods.items())[::(1 if iteration%2 else -1)]:
        flush.zero_()
        a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        compiled = method()
        b.record()
        b.synchronize()
        metrics = report["projection"].setdefault(name, {"ms":[]})
        if compiled is not None:
            metrics.update(registers=compiled.n_regs, spills=compiled.n_spills, shared=compiled.metadata.shared)
        if iteration>=2:
            metrics["ms"].append(a.elapsed_time(b))
print("Head milliseconds", {key: median(v["ms"]) for key,v in report["projection"].items()})
best = min(specs,key=lambda key: median(report["projection"][key]["ms"]))
best_spec = specs[best]
save()

source = (path/"backbone.py").read_text()
source = source[source.index("class Backbone:"):]
i = source.index("    def _decode_step_body")
source = source[:i]+source[i:].replace(
    "        if B >= 64:\n            w8a8_g128_gemm(self.lm_act_q",
    '''        if self.head_policy and 32 <= B < 64:
            self._w6_medium_head(norm_buf)
            lm_margin = self.medium_margin
        elif B >= 64:
            w8a8_g128_gemm(self.lm_act_q''',1)
exec(source,native)
model.__class__ = native["Backbone"]

def medium_head(self, x):
    rotate(x,self.lm_x_rot)
    tiles = best_spec if len(x) == 32 else (64, best_spec[1], *best_spec[2:])
    launch(self.lm_x_rot,*w6,self.decode_logits_buf,*tiles)

model.__class__._w6_medium_head = medium_head
del out, expected, sample, flush
torch.cuda.empty_cache()
margins = (6.,) if extra_margin else ((1.,3.5,5.5,7.5) if deinterleave else (1.,2.5,3.5))
for margin in margins:
    model._release_workspace()
    model.head_policy=True
    model.medium_margin=margin
    result = evaluate(model, selected_batch=32)
    baseline = json.loads(Path("experiments/results/kl23.json").read_text())["original"]
    rows = result["rows"] + [r for r in baseline["rows"] if r["batch"]!=32]
    result["all_dev"] = to_metrics([r for r in rows if r["set"]=="dev"])
    report["policies"][str(margin)] = result
    print("W6 margin",margin,{key:value for key,value in result.items() if key!="rows"})
    save()
passes = [
    float(m) for m,r in report["policies"].items()
    if max(r["all_dev"]["kl"],r["stress"]["kl"])<=.00174
    and r["all_dev"]["misses"]<=24 and r["stress"]["misses"]<=44
]
# Report latency even when the accuracy checks reject the policy.
test_margin = min(passes) if passes else margins[0]
model.medium_margin=test_margin
report["paired_margin"] = test_margin
report["tiles"] = [best,*best_spec]
timings = {"w8":[],"w6":[]}
for i in range(8):
    gen = torch.Generator(device="cuda").manual_seed(703+i)
    prompt = torch.randint(1000,150000,(32,256),device="cuda",generator=gen)
    ids = torch.randint(1000,150000,(32,32),device="cuda",generator=gen).unbind()
    for policy in ("w8","w6")[::1 if i%2 else -1]:
        model._release_workspace()
        model.head_policy = policy=="w6"
        model.prefill(prompt,288)
        model.decode(ids[0])
        model.decode(ids[1])
        model.prefill(prompt,288)
        a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        a.record()
        for token in ids:
            logits = model.decode(token)
        b.record()
        b.synchronize()
        assert torch.isfinite(logits).all()
        if i>=2:
            timings[policy].append(a.elapsed_time(b))
report["paired_ms"] = timings
print("B32 graph medians", {key: median(z) for key,z in timings.items()})
save()
