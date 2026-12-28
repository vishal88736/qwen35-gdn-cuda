"""Stage 35 7-group accuracy gate using frozen cached ref0..25.pt in experiments/.build/s32."""
import json
import subprocess
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import make_test_set, load_test_set, _compare

BUILD_ROOT = Path("experiments/.build/s35")
REF_ROOT = Path("experiments/.build/s32")
OUT = Path("experiments/results/stage35")
OUT.mkdir(parents=True, exist_ok=True)
d = load_dims()


def cases():
    tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    for p, c in load_test_set():
        yield "dev", p, c[:, :-1], True

    def emit(name, batches):
        for bc in batches:
            yield name, torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False

    yield from emit("b1_stress", make_test_set([tokens], [(1, t, 256) for t in (64, 192, 384, 512)], seed=4201)["batches"])
    yield from emit("b1_stress_2", json.loads(Path("experiments/heldout32.json").read_text())["batches"])
    for seed in (810, 1234, 2025, 31415):
        yield from emit(f"s32_{seed}", make_test_set([tokens], [(32, 256, 96)], seed=seed)["batches"])


def unload_cand_modules(sub_dir: Path):
    resolved = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(resolved):
            del sys.modules[k]


@torch.no_grad()
def test(label: str):
    sub_dir = BUILD_ROOT / label
    weights = load_weights()
    sub = load_submission(str(sub_dir))
    m = sub.backbone(weights, d)
    print(f"[{label}] loaded {m.__class__.__module__} has_i8r={'w_qkvz_rq' in m.layers[0]} has_proj6={'proj6' in m.layers[12]}", flush=True)
    del weights
    stats = {}
    last = None
    for i, (name, p, c, pre) in enumerate(cases()):
        fp = REF_ROOT / f"ref{i}.pt"
        m._release_workspace()
        y = m.prefill(p, p.shape[1] + c.shape[1] + int(pre))
        data = torch.load(fp, map_location="cpu", weights_only=True, mmap=True)
        for j in range(len(data)):
            if j >= int(pre):
                y = m.decode(c[:, j - int(pre)])
            ok, _, kl, fin = _compare(data[j].cuda(), y, d.vocab)
            assert fin, f"non-finite on {label} {name} i={i} j={j}"
            r = stats.setdefault(name, [0, 0, 0.0])
            r[0] += len(ok)
            r[1] += int((~ok).sum())
            r[2] += float(kl.sum())
        del data, y
        if last != name:
            print(f"[{label}] {name}", flush=True)
        last = name
    m._release_workspace()
    del m
    unload_cand_modules(sub_dir)
    torch.cuda.empty_cache()
    assert len(stats) == 7
    report = {}
    for name, (n, e, k) in stats.items():
        assert n == dict(dev=1712, b1_stress=1024, b1_stress_2=1024).get(name, 3072)
        report[name] = dict(
            n=n, misses=e, top1=1.0 - e / n, kl=k / n,
            passed=(1.0 - e / n >= 0.984 and k / n <= 0.005),
        )
    all_ok = all(v["passed"] for v in report.values())
    (OUT / f"{label}_gate.json").write_text(json.dumps(dict(label=label, all_passed=all_ok, groups=report), indent=2))
    print(f"[{label}] {'PASS' if all_ok else 'FAIL'}  " + " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in report.items()), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        test(sys.argv[1])
    else:
        for lbl in sys.argv[1:]:
            subprocess.run([sys.executable, __file__, lbl], check=True)
