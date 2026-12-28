"""Long-context & odd-shape parity checks for Stage 34 candidates vs BF16 SlotBackbone."""
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _compare
from gdnbench.weights import load_weights

ROOT = Path("experiments/.build/s32")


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

    # Build lightweight reference outputs on CPU for 1x4096+8, 1x1024+8, 8x512+8
    # (keep VRAM safe on 6GB RTX 4050)
    scenarios = [
        ("1x1024+8", torch.tensor([seq[:1024]], device="cuda"), torch.tensor([seq[1024:1032]], device="cuda")),
        ("1x4096+8", torch.tensor([seq[:4096]], device="cuda"), torch.tensor([seq[4096:4104]], device="cuda")),
    ]
    odd_shapes = [(1, 137), (3, 513), (2, 1025)]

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
    torch.cuda.empty_cache()

    out = {}
    for cand in cands:
        sd = ROOT / cand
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
            row[nm] = dict(n=n, misses=e, kl=kls / n)
        # Arbitrary odd shapes finite + shape check
        odd_ok = True
        for B, T in odd_shapes:
            m._release_workspace()
            p_odd = torch.tensor([seq[:T]] * B, device="cuda")
            y = m.prefill(p_odd, T + 2)
            assert y.shape == (B, dims.vocab) and torch.isfinite(y).all()
            y2 = m.decode(torch.tensor([seq[T]] * B, device="cuda"))
            assert y2.shape == (B, dims.vocab) and torch.isfinite(y2).all()
        row["odd_shapes_ok"] = odd_ok
        out[cand] = row
        print(f"[long/odd] {cand:24s} " + " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.6f})" for k, v in row.items() if k != "odd_shapes_ok") + " odd=OK", flush=True)
        m._release_workspace()
        del m
        unload(sd)
        torch.cuda.empty_cache()

    out_p = Path("experiments/results/stage34/long_odd_4050.json")
    out_p.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run_checks(sys.argv[1:])
