"""Small long-context & odd-shape parity checks for Stage 35 vs BF16 SlotBackbone.

Also checks B=32, T=64 + 36 decode steps (>32 steps, crossing Win32 flush boundary!)
comparing s35_deltalog_g256 vs s34_ref and vs BF16 SlotBackbone.
"""
import gc
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _compare
from gdnbench.weights import load_weights

BUILD_ROOT = Path("experiments/.build/s35")
OUT_PATH = Path("experiments/results/stage35/long_odd_4050.json")


def unload(sub_dir: Path):
    r = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(r):
            del sys.modules[k]


@torch.no_grad()
def run_checks(cands):
    dims = load_dims()
    weights = load_weights()
    tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    seq = (tokens * ((4200 // len(tokens)) + 1))[:4128]

    scenarios = [
        ("1x1024+8", torch.tensor([seq[:1024]], device="cuda"), torch.tensor([seq[1024:1032]], device="cuda")),
        ("1x4096+8", torch.tensor([seq[:4096]], device="cuda"), torch.tensor([seq[4096:4104]], device="cuda")),
        # Crosses the Win32 flush boundary (36 > 32 decode steps at B=32)!
        ("32x64+36", torch.tensor([seq[i * 64:(i + 1) * 64] for i in range(32)], device="cuda"),
         torch.tensor([seq[(i + 1) * 64:(i + 1) * 64 + 36] for i in range(32)], device="cuda")),
    ]
    odd_shapes = [(1, 137), (3, 513), (2, 1025), (1, 2051)]

    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    refs = {}
    for nm, p, c in scenarios:
        y = ref_bb.prefill(p, p.shape[1] + c.shape[1])
        buf = [y.cpu()]
        for j in range(c.shape[1]):
            buf.append(ref_bb.decode(c[:, j]).cpu())
        refs[nm] = buf
        ref_bb.cache = None
    del ref_bb
    gc.collect()
    torch.cuda.empty_cache()

    out = {}
    for cand in cands:
        sd = BUILD_ROOT / cand
        m = load_submission(str(sd)).backbone(dict(weights), dims)
        row = {}
        for nm, p, c in scenarios:
            m._release_workspace()
            y = m.prefill(p, p.shape[1] + c.shape[1])
            n = e = 0
            kls = 0.0
            for j in range(len(refs[nm])):
                if j > 0:
                    y = m.decode(c[:, j - 1])
                ok, _, kl, fin = _compare(refs[nm][j].cuda(), y, dims.vocab)
                assert fin, f"non-finite {cand} {nm} j={j}"
                n += len(ok)
                e += int((~ok).sum())
                kls += float(kl.sum())
            row[nm] = dict(n=n, misses=e, top1=round(1.0 - e / n, 6), kl=round(kls / n, 6))
        for B, T in odd_shapes:
            m._release_workspace()
            p_odd = torch.tensor([seq[:T]] * B, device="cuda")
            y = m.prefill(p_odd, T + 2)
            assert y.shape == (B, dims.vocab) and torch.isfinite(y).all()
            y2 = m.decode(torch.tensor([seq[T]] * B, device="cuda"))
            assert y2.shape == (B, dims.vocab) and torch.isfinite(y2).all()
        row["odd_shapes_checked"] = [f"{b}x{t}" for b, t in odd_shapes]
        row["odd_shapes_ok"] = True
        out[cand] = row
        print(
            f"[long/odd] {cand:20s} "
            + " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.6f})" for k, v in row.items() if isinstance(v, dict))
            + " odd=OK",
            flush=True,
        )
        m._release_workspace()
        del m
        unload(sd)
        gc.collect()
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[done] saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    run_checks(sys.argv[1:] or ["s34_ref", "s35_tile_tuned", "s35_deltalog_g256"])
