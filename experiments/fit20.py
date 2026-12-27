"""Offline, data-independent group scale fit. Include the original scale as a candidate."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'backbone.py'
s=p.read_text()
i=s.index('def _rotate_and_quantize_i8')
s=s[:i]+'''def _refine_scale(wg, limit):
    peak = wg.abs().amax(-1, keepdim=True).clamp_min_(1e-12)
    best = peak / limit
    err = (wg - (wg / best).round() * best).square().sum(-1, keepdim=True)
    for delta in (-1., -0.5, 0., 0.5, 1., 1.5, 2.):
        q = (wg / (peak / (limit + delta))).round_().clamp_(-limit, limit)
        # Optimal real scale for fixed integer codes.
        fit = (wg * q).sum(-1, keepdim=True) / q.square().sum(-1, keepdim=True).clamp_min_(1.)
        fit.clamp_min_(1e-12)
        candidate = (wg - q * fit).square_().sum(-1, keepdim=True)
        best = torch.where(candidate < err, fit, best)
        err = torch.minimum(err, candidate)
    return best.squeeze(-1)


'''+s[i:]
s=s.replace('wg.abs().amax(dim=-1).clamp(min=1e-12) / 127.0','_refine_scale(wg, 127)').replace('chunk = 16384','chunk = 2048')
assert 's_ = _refine_scale' in s
p.write_text(s)
