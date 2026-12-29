"""Quick per-kernel diagnosis comparing s34_ref vs s36_b1_stream on decode_b1_ctx4096."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

def unload(d):
    r = Path(d).resolve()
    for k, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and Path(f).resolve().is_relative_to(r):
            del sys.modules[k]

@torch.no_grad()
def prof_one(tag, weights, dims):
    sd = Path("experiments/.build/s36") / tag
    m = load_submission(str(sd)).backbone(dict(weights), dims)
    g = torch.Generator(device="cuda").manual_seed(36777)
    p = torch.randint(1000, 150000, (1, 4096), device="cuda", generator=g)
    tok = torch.randint(1000, 150000, (1,), device="cuda", generator=g)
    m.prefill(p, 4128)
    m.decode_ids_buf.copy_(tok)
    m._decode_step_body()
    m._decode_step_body()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        m._decode_step_body()
        torch.cuda.synchronize()
    agg = defaultdict(float)
    for e in prof.key_averages():
        if e.device_time_total > 0:
            agg[e.key[:55]] += e.device_time_total / 1000.0
    m._release_workspace()
    del m
    unload(sd)
    torch.cuda.empty_cache()
    return agg

def main():
    dims = load_dims()
    weights = load_weights()
    a = prof_one("s34_ref", weights, dims)
    b = prof_one("s36_b1_stream", weights, dims)
    print("=== s34_ref ===")
    for k, v in sorted(a.items(), key=lambda x: -x[1])[:12]:
        print(f"  {v:.4f} ms  {k}")
    print("\n=== s36_b1_stream ===")
    for k, v in sorted(b.items(), key=lambda x: -x[1])[:12]:
        print(f"  {v:.4f} ms  {k}")
    print(f"\nTOTAL: s34_ref={sum(a.values()):.4f} ms  s36_b1_stream={sum(b.values()):.4f} ms")
    Path("experiments/results/stage36/diag_b1_stream.json").write_text(json.dumps({"s34_ref": dict(a), "s36_b1_stream": dict(b)}, indent=2))

if __name__ == "__main__":
    main()
