"""Local RTX 4050 paired interleaved timing for Stage 34 candidates vs s33_fla16_e8_fp16."""
import json
import sys
from pathlib import Path
from statistics import median
import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

ROOT = Path("experiments/.build/s32")


def unload(sub_dir: Path):
    r = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(r):
            del sys.modules[k]


def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)


@torch.no_grad()
def pair(b_nm, c_nm, shapes=None):
    dims = load_dims()
    weights = load_weights()
    b_dir, c_dir = ROOT / b_nm, ROOT / c_nm
    bm = load_submission(str(b_dir)).backbone(dict(weights), dims)
    unload(b_dir)
    cm = load_submission(str(c_dir)).backbone(dict(weights), dims)
    unload(c_dir)
    del weights
    torch.cuda.empty_cache()
    print(f"\n[pair 4050] {b_nm} (i8r={'w_qkvz_rq' in bm.layers[0]}) vs {c_nm} (i8r={'w_qkvz_rq' in cm.layers[0]})", flush=True)
    shapes = shapes or [
        ("1x4096x0", 1, 4096, 0, 2, 4),
        ("8x512x0", 8, 512, 0, 2, 4),
        ("32x256x0", 32, 256, 0, 2, 4),
        ("32x256x32", 32, 256, 32, 2, 4),
        ("1x512x32", 1, 512, 32, 2, 4),
    ]
    out = {}
    for lbl, B, T, steps, warmup, nreps in shapes:
        tb, tc = [], []
        for it in range(warmup + nreps):
            g = torch.Generator(device="cuda").manual_seed(3400 + B + T + it)
            prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
            ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
            order = ("b", "c") if it % 2 == 0 else ("c", "b")
            for who in order:
                m = bm if who == "b" else cm
                m._release_workspace()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                if steps == 0:
                    torch.cuda.synchronize()
                    e0.record()
                    o = m.prefill(prompt, T)
                    e1.record()
                    e1.synchronize()
                else:
                    m.prefill(prompt, T + steps)
                    m.decode(ids[0])
                    m.decode(ids[1])
                    m.prefill(prompt, T + steps)
                    torch.cuda.synchronize()
                    e0.record()
                    for tok in ids:
                        o = m.decode(tok)
                    e1.record()
                    e1.synchronize()
                assert torch.isfinite(o).all()
                if it >= warmup:
                    (tb if who == "b" else tc).append(e0.elapsed_time(e1))
                m._release_workspace()
        mb, mc = median(tb), median(tc)
        wins = sum(c < b for b, c in zip(tb, tc))
        out[lbl] = dict(base_med=mb, cand_med=mc, sp=mb / mc, wins=wins, reps=nreps)
        print(f"  {lbl:12s} {mb:8.3f}±{mad(tb):.3f} -> {mc:8.3f}±{mad(tc):.3f}  sp={mb/mc:.4f}x  wins={wins}/{nreps}", flush=True)
    del bm, cm
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    res = {}
    res["s33_vs_s34_g128_nt_ns"] = pair("s33_fla16_e8_fp16", "s34_g128_nt_ns")
    res["s34_g128_vs_s34_i8r_nt_ns"] = pair("s34_g128_nt_ns", "s34_i8r_nt_ns", [
        ("1x4096x0", 1, 4096, 0, 2, 4),
        ("8x512x0", 8, 512, 0, 2, 4),
        ("32x256x0", 32, 256, 0, 2, 4),
        ("32x256x32", 32, 256, 32, 2, 4),
    ])
    Path("experiments/results/stage34/pair_4050.json").write_text(json.dumps(res, indent=2))
