"""Reference implementations of the five kernel slots. They are both the ground truth for correctness AND the
baseline that speedups are measured against: a direct, unoptimized PyTorch implementation of the paper
(Yang et al., "Gated Delta Networks", ICLR 2025): the recurrent form for decode, the chunkwise (WY / UT-transform)
form for prefill. On fp32 inputs they are bitwise identical to transformers' own PyTorch implementation of
Qwen3.5 (causal conv, chunked gated delta rule, gated RMSNorm).

All math is done in fp32 with TF32 disabled; outputs are cast back to the input dtype (bf16 in the benchmark).
They favour clarity over speed.

Shapes use H = number of Gated DeltaNet heads, D = head dim (Dk == Dv), C = 3*H*D, K = conv kernel width.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F

L2_EPS = 1e-6
CHUNK = 64


@contextmanager
def exact_fp32():
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


# ---------------------------------------------------------------- short causal convolution
def conv1d_prefill(x, weight):
    """x [B,T,C], weight [C,K] -> (y [B,T,C], conv_state [B,C,K]).
    y[b,t,c] = silu(sum_j weight[c,j] * x[b, t-K+1+j, c])   (x is zero before t = 0)
    conv_state[b,c,j] = x[b, T-K+j, c]                      (the last K inputs, zero-padded if T < K)"""
    B, T, C = x.shape
    K = weight.shape[1]
    xp = F.pad(x.float(), (0, 0, K - 1, 0))                     # [B, T+K-1, C]
    wf = weight.float()
    y = sum(wf[:, j] * xp[:, j:j + T, :] for j in range(K))
    y = F.silu(y).to(x.dtype)
    xs = F.pad(x, (0, 0, max(0, K - T), 0))                     # zero-pad in the input dtype
    state = xs[:, -K:, :].transpose(1, 2).contiguous()
    return y, state


def conv1d_decode(x, conv_state, weight):
    """x [B,C], conv_state [B,C,K] (updated in place), weight [C,K] -> y [B,C].
    The state is shifted left by one and x is appended; y = silu(sum_j weight[c,j] * state_new[b,c,j])."""
    new = torch.cat([conv_state[..., 1:], x.unsqueeze(-1).to(conv_state.dtype)], dim=-1)
    conv_state.copy_(new)
    y = (new.float() * weight.float().unsqueeze(0)).sum(-1)
    return F.silu(y).to(x.dtype)


# ---------------------------------------------------------------- Gated DeltaNet core
def l2norm(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + L2_EPS)


def prepare(qkv, a, b, A_log, dt_bias):
    """Split qkv and compute fp32 q (normalized and scaled), k (normalized), v, log-decay g and beta."""
    H = A_log.numel()
    D = qkv.shape[-1] // (3 * H)
    shape = qkv.shape[:-1] + (H, D)
    q, k, v = qkv.float().split(H * D, dim=-1)
    q = l2norm(q.reshape(shape)) * D ** -0.5
    k = l2norm(k.reshape(shape))
    v = v.reshape(shape)
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float())
    return q, k, v, g, beta


def delta_rule_sequential(q, k, v, g, beta, state=None):
    """Token-by-token recurrence, fp32. q,k,v [B,T,H,D], g,beta [B,T,H] -> (o [B,T,H,D], S [B,H,D,D]).
        S_t = exp(g_t) * S_{t-1}
        S_t = S_t + k_t (beta_t (v_t - S_t^T k_t))^T
        o_t = S_t^T q_t"""
    B, T, H, D = q.shape
    S = torch.zeros(B, H, D, v.shape[-1], device=q.device, dtype=torch.float32) if state is None else state.float().clone()
    o = torch.empty(B, T, H, v.shape[-1], device=q.device, dtype=torch.float32)
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kv = torch.einsum("bhkv,bhk->bhv", S, k[:, t])
        delta = (v[:, t] - kv) * beta[:, t, :, None]
        S = S + k[:, t, :, :, None] * delta[:, :, None, :]
        o[:, t] = torch.einsum("bhkv,bhk->bhv", S, q[:, t])
    return o, S


def delta_rule_chunked(q, k, v, g, beta):
    """Chunked form of the same recurrence (WY / UT-transform), fp32, zero initial state. Same I/O as above."""
    B, T, H, D = q.shape
    Dv = v.shape[-1]
    q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))        # [B,H,T,D]
    g, beta = (x.transpose(1, 2).contiguous() for x in (g, beta))         # [B,H,T]
    pad = (CHUNK - T % CHUNK) % CHUNK
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    n = (T + pad) // CHUNK
    vb = (v * beta[..., None]).view(B, H, n, CHUNK, Dv)
    kb = (k * beta[..., None]).view(B, H, n, CHUNK, D)
    q, k = q.view(B, H, n, CHUNK, D), k.view(B, H, n, CHUNK, D)
    gc = g.view(B, H, n, CHUNK).cumsum(-1)                                 # cumulative log-decay inside each chunk
    upper = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).triu(1)
    decay = (gc[..., :, None] - gc[..., None, :]).masked_fill(upper, float("-inf")).exp()
    A = (kb @ k.transpose(-1, -2)) * decay      # strictly-lower part defines the unit-lower-triangular system I + A
    attn = (q @ k.transpose(-1, -2)) * decay
    # unitriangular=True ignores the diagonal and upper triangle of A, i.e. it solves (I + tril(A, -1)) X = RHS
    u = torch.linalg.solve_triangular(A, vb, upper=False, unitriangular=True)
    w = torch.linalg.solve_triangular(A, kb * gc.exp()[..., None], upper=False, unitriangular=True)
    S = torch.zeros(B, H, D, Dv, device=q.device, dtype=torch.float32)
    o = torch.empty(B, H, n, CHUNK, Dv, device=q.device, dtype=torch.float32)
    qd = q * gc.exp()[..., None]
    kd = k * (gc[..., -1:] - gc).exp()[..., None]
    cd = gc[..., -1].exp()[..., None, None]
    for i in range(n):
        vn = u[:, :, i] - w[:, :, i] @ S
        o[:, :, i] = qd[:, :, i] @ S + attn[:, :, i] @ vn
        S = S * cd[:, :, i] + kd[:, :, i].transpose(-1, -2) @ vn
    o = o.view(B, H, n * CHUNK, Dv)[:, :, :T].transpose(1, 2)
    return o, S


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C], a,b [B,T,H], A_log,dt_bias [H] fp32 -> (o [B,T,H,D] in qkv.dtype, state [B,H,D,D] fp32)."""
    with exact_fp32():
        q, k, v, g, beta = prepare(qkv, a, b, A_log, dt_bias)
        o, S = delta_rule_chunked(q, k, v, g, beta)
    return o.to(qkv.dtype).contiguous(), S.contiguous()


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """One token per sequence. qkv [B,C], a,b [B,H], state [B,H,D,D] fp32 (updated in place) -> o [B,H,D]."""
    with exact_fp32():
        q, k, v, g, beta = prepare(qkv, a, b, A_log, dt_bias)
        S = state * g.exp()[..., None, None]
        kv = torch.einsum("bhkv,bhk->bhv", S, k)
        delta = (v - kv) * beta[..., None]
        S = S + k[..., :, None] * delta[..., None, :]
        o = torch.einsum("bhkv,bhk->bhv", S, q)
        state.copy_(S)
    return o.to(qkv.dtype)


# ---------------------------------------------------------------- gated RMSNorm
def gated_rmsnorm(x, z, weight, eps):
    """x,z [N,D], weight [D] fp32 -> y [N,D] = weight * x / sqrt(mean(x^2) + eps) * silu(z)."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * weight.float() * F.silu(z.float())).to(x.dtype)
