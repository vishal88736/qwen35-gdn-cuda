"""Example submission: a Triton kernel for conv1d_decode; the other four kernels are left at the baseline.

    python evaluate.py examples/triton_conv_decode --slots conv1d_decode --quick

One program handles BLOCK channels of one sequence: it shifts that slice of the conv state left by one, appends the
new input, and writes silu(sum_j weight[c, j] * state[c, j]).
"""
import torch
import triton
import triton.language as tl

# not optimized in this example: the baseline (every solution.py must define all five kernels)
from gdnbench.reference import conv1d_prefill, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: F401


@triton.jit
def _conv_decode_kernel(x_ptr, state_ptr, w_ptr, y_ptr, C, K: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    state = state_ptr + b * C * K + c * K          # conv_state is [B, C, K]: K consecutive values per channel
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(K - 1):               # new state[j] = old state[j + 1]
        v = tl.load(state + j + 1, mask=mask)
        tl.store(state + j, v, mask=mask)
        acc += v.to(tl.float32) * tl.load(w_ptr + c * K + j, mask=mask).to(tl.float32)
    x = tl.load(x_ptr + b * C + c, mask=mask)      # new state[K-1] = x
    tl.store(state + K - 1, x, mask=mask)
    acc += x.to(tl.float32) * tl.load(w_ptr + c * K + K - 1, mask=mask).to(tl.float32)
    y = acc / (1.0 + tl.exp(-acc))                 # silu
    tl.store(y_ptr + b * C + c, y.to(tl.bfloat16), mask=mask)


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    BLOCK = 1024
    _conv_decode_kernel[(B, triton.cdiv(C, BLOCK))](x, conv_state, weight, y, C, K=K, BLOCK=BLOCK)
    return y
