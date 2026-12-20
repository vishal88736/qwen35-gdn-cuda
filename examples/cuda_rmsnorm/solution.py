"""Example submission: a hand-written CUDA kernel for gated_rmsnorm; the other four kernels are left at the baseline.

    python evaluate.py examples/cuda_rmsnorm --slots gated_rmsnorm --quick
"""
import ctypes
import os

import torch

from gdnbench.cuda import load_cuda, ptr, stream
# not optimized in this example: the baseline (every solution.py must define all five kernels)
from gdnbench.reference import conv1d_decode, conv1d_prefill, gdn_decode, gdn_prefill  # noqa: F401

_lib = load_cuda([os.path.join(os.path.dirname(os.path.abspath(__file__)), "gated_rmsnorm.cu")], name="example_rmsnorm")
_lib.gated_rmsnorm_launch.restype = ctypes.c_int


def gated_rmsnorm(x, z, weight, eps):
    assert x.shape[-1] == 128 and x.is_contiguous() and z.is_contiguous()
    y = torch.empty_like(x)
    err = _lib.gated_rmsnorm_launch(ptr(x), ptr(z), ptr(weight), ptr(y), ctypes.c_int(x.shape[0]), ctypes.c_float(eps),
                                    stream())
    if err:
        raise RuntimeError(f"CUDA error {err}")
    return y
