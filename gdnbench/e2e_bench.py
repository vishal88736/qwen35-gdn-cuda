"""End-to-end evaluation of a backbone (see gdnbench/backbone.py for the interface).

Correctness: on every batch of a test set, the submission's backbone and the base model each prefill the prompt and
then decode the continuation token by token, both fed the same (true) tokens. At every position the submission's top
token must be one the base model also ranks first (exact ties in the base's bf16 logits all count); the fraction of
agreeing positions must be >= settings.E2E_TOP1_MIN. The mean KL divergence must
also stay under a loose sanity bound (settings.E2E_KL_MAX), so the returned logits are real logits.
Speed: prefill scenarios run for several rounds, each timing the baseline backbone and the submission's back to back;
decode scenarios alternate single decode steps of the two (both hold the same batch). A scenario's speedup is the
median of the paired ratios, and the end-to-end speedup is the geometric mean over scenarios.
"""
import json
import math
import os
import random
import statistics

import torch
import torch.nn.functional as F

from .backbone import SlotBackbone
from .settings import DEV_TEST_SET, E2E_KL_MAX, E2E_ROUNDS, E2E_SCENARIOS, E2E_TOP1_MIN

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


# =============================================================== test sets
def eval_token_ids(batch: int, length: int) -> torch.Tensor:
    """`batch` windows of `length` tokens from data/eval_tokens.json, spread over the text."""
    ids = json.load(open(os.path.join(DATA, "eval_tokens.json")))["token_ids"]
    assert len(ids) >= length, (len(ids), length)
    step = (len(ids) - length) // max(1, batch - 1) if batch > 1 else 0
    return torch.tensor([ids[i * step: i * step + length] for i in range(batch)], device="cuda")


def make_test_set(token_lists, configs, seed=0):
    """Build a test set from token sequences: for each (B, T, D) in configs, B windows of T + D tokens, each taken
    from a random sequence at a random offset. Returns {"batches": [{"prompt": [[...]], "continuation": [[...]]}]}."""
    rng = random.Random(seed)
    batches = []
    for B, T, D in configs:
        usable = [t for t in token_lists if len(t) >= T + D]
        assert usable, f"no sequence is long enough for T + D = {T + D}"
        rows = []
        for _ in range(B):
            toks = rng.choice(usable)
            o = rng.randrange(0, len(toks) - (T + D) + 1)
            rows.append(toks[o:o + T + D])
        batches.append({"prompt": [r[:T] for r in rows], "continuation": [r[T:] for r in rows]})
    return {"batches": batches}


def load_test_set(path=None):
    """[(prompt [B,T], continuation [B,D]), ...] as CUDA int64 tensors. Default: the development set."""
    data = json.load(open(path or os.path.join(DATA, DEV_TEST_SET)))
    return [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
            for b in data["batches"]]


def _free(*backbones):
    """Drop the cached state of the organizers' backbones between runs (two backbones share one GPU here)."""
    for bb in backbones:
        if isinstance(bb, SlotBackbone):
            bb.cache = None
    torch.cuda.empty_cache()


# =============================================================== correctness
def _compare(lb, ls, vocab):
    """Per position: (tie-aware top-1 match, strict top-1 match, KL(base || yours), all finite).
    Tie-aware: your top token is one the base model also ranks first, i.e. the base logit at your argmax equals the
    base maximum. The base returns bf16 logits, which often have exact ties for first place; any of them counts."""
    if not isinstance(ls, torch.Tensor) or tuple(ls.shape) != tuple(lb.shape):
        raise ValueError(f"backbone returned {getattr(ls, 'shape', type(ls))}, expected logits of shape {tuple(lb.shape)}")
    mine = ls.argmax(-1)
    tie_aware = lb.gather(-1, mine[:, None])[:, 0] == lb.max(-1).values
    strict = lb.argmax(-1) == mine
    a, b = F.log_softmax(lb.double(), -1), F.log_softmax(ls.double(), -1)       # fp64: see verify notes
    kl = (a.exp() * (a - b)).sum(-1)
    return tie_aware, strict, kl, bool(torch.isfinite(ls.float()).all())


@torch.no_grad()
def check_top1(base, sub, test_set, vocab):
    agree, strict, kls, finite = [], [], [], True

    def add(lb, ls):
        nonlocal finite
        a, s_, k, f = _compare(lb, ls, vocab)
        agree.append(a); strict.append(s_); kls.append(k); finite &= f
    for prompt, cont in test_set:
        T, D = prompt.shape[1], cont.shape[1]
        add(base.prefill(prompt, T + D), sub.prefill(prompt, T + D))
        for j in range(D - 1):                      # teacher-forced: both are fed the true next token
            add(base.decode(cont[:, j]), sub.decode(cont[:, j]))
    _free(base, sub)
    agree, kls = torch.cat(agree).float(), torch.cat(kls)
    res = dict(top1=agree.mean().item(), top1_strict=torch.cat(strict).float().mean().item(),
               positions=int(agree.numel()), mismatches=int((agree == 0).sum().item()),
               kl_mean=kls.mean().item(), kl_max=kls.max().item(), finite=finite)
    res["passed"] = bool(finite and res["top1"] >= E2E_TOP1_MIN and res["kl_mean"] <= E2E_KL_MAX)
    return res


# =============================================================== speed
@torch.no_grad()
def run_scenario(backbone, sc, seed=0):
    """Milliseconds for one run: the whole prefill, or the mean time per decode step."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    B, T = sc["batch"], sc["prompt"]
    prompt = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    if sc["kind"] == "prefill":
        torch.cuda.synchronize()
        start.record()
        backbone.prefill(prompt, T)
        end.record()
        end.synchronize()
        return start.elapsed_time(end)
    steps = sc["steps"]
    next_tokens = torch.randint(1000, 150000, (B, steps), generator=g, device="cuda")
    backbone.prefill(prompt, T + steps)            # untimed
    torch.cuda.synchronize()
    start.record()
    for s in range(steps):
        backbone.decode(next_tokens[:, s])
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / steps


def _timed(fn):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


@torch.no_grad()
def _paired_decode(base, sub, sc, rounds):
    """Both backbones prefill the same batch, then alternate single decode steps, each timed on its own. Pairs are
    measured within milliseconds of each other, so CPU/GPU clock changes cancel out of every ratio."""
    B, T, steps = sc["batch"], sc["prompt"], sc["steps"]
    tb, ts, ratios = [], [], []
    for r in range(rounds):
        g = torch.Generator(device="cuda").manual_seed(r)            # new random tokens every round
        prompt = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
        nxt = torch.randint(1000, 150000, (B, steps), generator=g, device="cuda")
        base.prefill(prompt, T + steps)
        sub.prefill(prompt, T + steps)
        for s_ in range(steps):
            first_base = (s_ + r) % 2 == 0
            if first_base:
                a = _timed(lambda: base.decode(nxt[:, s_]))
                b = _timed(lambda: sub.decode(nxt[:, s_]))
            else:
                b = _timed(lambda: sub.decode(nxt[:, s_]))
                a = _timed(lambda: base.decode(nxt[:, s_]))
            tb.append(a)
            ts.append(b)
            ratios.append(a / b)
        _free(base, sub)
    return statistics.median(tb), statistics.median(ts), statistics.median(ratios)


def time_e2e(baseline, sub, rounds=E2E_ROUNDS, log=print):
    """Prefill scenarios: each round runs baseline and submission back to back (alternating which goes first);
    the speedup is the median over rounds of the per-round ratio. Decode scenarios: paired single steps (above)."""
    cands = {"baseline": baseline, "submission": sub}
    out = []
    for sc in E2E_SCENARIOS:
        for bb in cands.values():                   # warm-up (Triton autotuning, CUDA-graph capture, ...)
            run_scenario(bb, sc, seed=1000)
            _free(bb)
        if sc["kind"] == "decode":
            tb, ts, sp = _paired_decode(baseline, sub, sc, max(2, rounds // 3))
        else:
            times, ratios = {n: [] for n in cands}, []
            for r in range(rounds):
                for n in (["baseline", "submission"] if r % 2 == 0 else ["submission", "baseline"]):
                    times[n].append(run_scenario(cands[n], sc, seed=r))     # new random tokens every round
                    _free(cands[n])
                ratios.append(times["baseline"][-1] / times["submission"][-1])
            tb, ts, sp = statistics.median(times["baseline"]), statistics.median(times["submission"]), statistics.median(ratios)
        out.append(dict(scenario=sc["name"], baseline_ms=round(tb, 3), submission_ms=round(ts, 3), speedup=round(sp, 4),
                        unit="ms per decode step" if sc["kind"] == "decode" else "ms per prefill"))
        log(f"[e2e] {sc['name']:<18} baseline {tb:9.2f} ms   submission {ts:9.2f} ms   {sp:6.2f}x")
    return out


def evaluate_e2e(base, sub, vocab, test_set=None, quick=False, log=print):
    """base: the base model / baseline backbone; sub: the submission's backbone.
    Returns dict(correctness, timing, speedup), speedup = geometric mean over scenarios (0 if incorrect)."""
    try:
        chk = check_top1(base, sub, test_set or load_test_set(), vocab)
    except Exception as e:
        chk = dict(passed=False, error=f"{type(e).__name__}: {e}")
        log(f"[e2e] correctness: FAIL ({chk['error']})")
        return dict(correctness=chk, timing=[], speedup=0.0)
    log(f"[e2e] correctness: top-1 agreement (tie-aware) {chk['top1']:.4f} over {chk['positions']} positions "
        f"({chk['mismatches']} mismatches; strict {chk['top1_strict']:.4f}), KL mean {chk['kl_mean']:.2e} -> "
        f"{'PASS' if chk['passed'] else 'FAIL'} "
        f"(limits: top-1 >= {E2E_TOP1_MIN}, KL <= {E2E_KL_MAX:.0e})")
    if not chk["passed"]:
        return dict(correctness=chk, timing=[], speedup=0.0)
    err = None
    try:
        timing = time_e2e(base, sub, rounds=3 if quick else E2E_ROUNDS, log=log)
    except Exception as e:      # e.g. out of memory in a large scenario: end-to-end speedup 0, but the run goes on
        err = f"timing: {type(e).__name__}: {e}"
    if err:
        _free(base, sub)        # after the except block, so the traceback no longer holds the scenario's tensors
        log(f"[e2e] FAIL ({err[:300]})")
        return dict(correctness=chk, timing=[], speedup=0.0, error=err)
    return dict(correctness=chk, timing=timing, speedup=math.exp(sum(math.log(t["speedup"]) for t in timing) / len(timing)))
