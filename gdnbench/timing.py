"""GPU timing helpers. Candidates are always timed interleaved (A, B, A, B, ...) so clock and thermal drift
affect both sides equally; speedups are ratios of medians from the same run."""
import statistics
import time

import torch


class L2Flush:
    """Evicts the L2 cache by zeroing a buffer twice its size (kernel timings are cold-cache)."""

    def __init__(self):
        n = torch.cuda.get_device_properties(0).L2_cache_size * 2
        self.buf = torch.empty(max(n, 1 << 24), dtype=torch.uint8, device="cuda")

    def __call__(self):
        self.buf.zero_()


class Spin:
    """Keeps the GPU busy for ~target_ms before a timed call, so the host finishes launching the call's kernels
    while the GPU is still spinning. The CUDA-event interval then measures GPU execution time only (host-side
    launch overhead is excluded from kernel scores; it is still paid in the end-to-end scenarios)."""

    def __init__(self, target_ms=1.0):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(100_000)
        e0.record()
        torch.cuda._sleep(1_000_000)
        e1.record()
        e1.synchronize()
        self.cycles = int(1_000_000 * target_ms / max(e0.elapsed_time(e1), 1e-3))
        self.ms = target_ms

    def __call__(self):
        torch.cuda._sleep(self.cycles)


def interleaved(cands: dict, prepare=None, min_reps=10, max_reps=600, target_s=1.5, flush: L2Flush | None = None,
                check=None, n_check=4, spin: Spin | None = None):
    """cands: name -> fn(rep) (fn receives the rep index, e.g. to rotate input sets).
    prepare(name, rep): untimed setup before each call (e.g. restore in-place state); then flush, then spin.
    check(name, rep, result): called on the first `n_check` results of each candidate (and the last); may raise.
    Returns name -> dict(median_ms, min_ms, reps)."""
    names = list(cands)
    # warm-up (also triggers Triton autotuning / lazy compilation) and a rough per-call estimate
    est = {}
    for n in names:
        for r in range(2):
            if prepare:
                prepare(n, r)
            cands[n](r)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for r in range(3):
            if prepare:
                prepare(n, r)
            if flush:
                flush()
            cands[n](r)
        torch.cuda.synchronize()
        est[n] = (time.perf_counter() - t0) / 3
    per_rep = sum(est.values()) + (len(names) * spin.ms / 1e3 if spin else 0.0)
    reps = int(max(min_reps, min(max_reps, target_s / max(1e-6, per_rep))))
    times = {n: [] for n in names}
    for r in range(reps):
        order = names if r % 2 == 0 else names[::-1]
        for n in order:
            if prepare:
                prepare(n, r)
            if flush:
                flush()
            if spin:
                spin()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            out = cands[n](r)
            e1.record()
            e1.synchronize()
            times[n].append(e0.elapsed_time(e1))
            if check and (r < n_check or r == reps - 1):
                check(n, r, out)
    return {n: dict(median_ms=statistics.median(t), min_ms=min(t), reps=len(t)) for n, t in times.items()}
