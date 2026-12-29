"""Validate and time the B1-only packed W6 down projection on the compact backbone."""
from pathlib import Path
from statistics import median

body = Path("experiments/kl23.py").read_text()
body = body[:body.index('if "--seed-components" in sys.argv:')]
body = body.replace(
    '        if self.in_decode and w_q.data_ptr() in self.alt_weights:',
    '        if self.in_decode and B == 1 and w_q.data_ptr() in self.packed_w6:\n'
    '            low, high, scale = self.packed_w6[w_q.data_ptr()]\n'
    '            _check(self.w6_lib.down_w6_launch(ptr(x),ptr(low),ptr(high),ptr(scale),ptr(out),s), "packed W6")\n'
    '            return\n'
    '        if self.in_decode and w_q.data_ptr() in self.alt_weights:',
)
exec(body)
model.w6_lib = native["load_cuda"](["experiments/w6_down23.cu"], name="down_w6")
model.packed_w6 = {}

def pack(weight):
    w = weight.float().view(-1,128) @ h128
    scale = native["_refine_scale"](w, 31).half()
    q = ((w / scale.float().clamp_min(1e-30)[:, None]).round().clamp(-31,32) + 31).to(torch.uint8)
    q = q.view_as(weight)
    low = ((q[:,::2] & 15) | ((q[:,1::2] & 15) << 4)).contiguous()
    q_hi = (q >> 4).view(len(weight),-1,4)
    high = (q_hi[...,0] | (q_hi[...,1] << 2) | (q_hi[...,2] << 4) | (q_hi[...,3] << 6)).contiguous()
    return low, high, scale.contiguous().view(len(weight), -1), q

packed = {}
for i in range(8,16):
    low, high, scale, codes = pack(weights[f"layers.{i}.mlp.down_proj.weight"])
    packed[model.layers[i]["w_dn_q"].data_ptr()] = (low, high, scale)

# Verify packed order and BF16 output against the reconstructed matrix on real layer weights.
x = torch.randn(1,3584,device="cuda",dtype=torch.bfloat16)
target = x.new_empty(1,1024)
ptr = native["ptr"]
model.w6_lib.down_w6_launch(ptr(x),ptr(low),ptr(high),ptr(scale),ptr(target),native["stream"]())
decoded = (codes.view(1024,28,128).float()-31)*scale.float()[:,:,None]
expected = x.float() @ decoded.view(1024,-1).T
assert torch.allclose(target.float(), expected, rtol=.004, atol=.0002)
output_path = Path("experiments/results/kl23_packed.json")
model.packed_w6 = packed
run("packed_b1_w6_middle_down")
r = report["packed_b1_w6_middle_down"]
r["timings"] = {}
assert r["stress"] == json.loads(Path("experiments/results/kl23.json").read_text())["original"]["stress"]

for context in (512, 4096):
    samples = {"w8": [], "w6": []}
    for iteration in range(8):
        gen = torch.Generator(device="cuda").manual_seed(721+iteration)
        prompt = torch.randint(1,150000,(1, context),device="cuda",generator=gen)
        ids = torch.randint(1,150000,(32,1),device="cuda",generator=gen).unbind()
        for key in (("w8","w6") if iteration % 2 else ("w6","w8")):
            model._release_workspace()
            model.packed_w6 = packed if key == "w6" else {}
            model.prefill(prompt, context+32)
            model.decode(ids[0])
            model.decode(ids[1])
            model.prefill(prompt, context+32)
            a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            a.record()
            for token in ids:
                logits = model.decode(token)
            b.record()
            b.synchronize()
            assert torch.isfinite(logits).all()
            if iteration >= 2:
                samples[key].append(a.elapsed_time(b))
    print(context, {key: median(value) for key,value in samples.items()})
    r["timings"][str(context)] = samples
    output_path.write_text(json.dumps(report, indent=2) + "\n")
