import ctypes
import os
import torch

from gdnbench import reference
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.slots import Slots
from gdn_prefill import gdn_prefill_fast
from backbone import Backbone

_DIR = os.path.dirname(os.path.abspath(__file__))

_gdn_decode_lib = load_cuda([os.path.join(_DIR, "gdn_decode.cu")], name="gdn_decode_k")
_gdn_decode_lib.gdn_decode_launch.restype = ctypes.c_int

_elem_conv_lib = load_cuda([os.path.join(_DIR, "elem_conv_kernels.cu")], name="elem_conv_k")
_elem_conv_lib.gated_rmsnorm_launch.restype = ctypes.c_int
_elem_conv_lib.conv1d_decode_launch.restype = ctypes.c_int
_elem_conv_lib.conv1d_prefill_launch.restype = ctypes.c_int


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    K = weight.shape[1]
    if K != 4 or (C & 3) != 0 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return reference.conv1d_prefill(x, weight)
    y = torch.empty_like(x)
    conv_state = torch.empty((B, C, 4), device=x.device, dtype=x.dtype)
    err = _elem_conv_lib.conv1d_prefill_launch(
        ptr(x), ptr(weight), ptr(y), ptr(conv_state),
        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(C), stream()
    )
    if err != 0:
        raise RuntimeError(f"conv1d_prefill_launch failed with CUDA error {err}")
    return y, conv_state


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    K = weight.shape[1]
    if K != 4 or (C & 1) != 0 or x.dtype != torch.bfloat16 or conv_state.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return reference.conv1d_decode(x, conv_state, weight)
    y = torch.empty_like(x)
    err = _elem_conv_lib.conv1d_decode_launch(
        ptr(x), ptr(conv_state), ptr(weight), ptr(y),
        ctypes.c_int(B), ctypes.c_int(C), stream()
    )
    if err != 0:
        raise RuntimeError(f"conv1d_decode_launch failed with CUDA error {err}")
    return y


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    B, T, C = qkv.shape
    H = A_log.numel()
    if H != 16 or C != 6144 or qkv.dtype != torch.bfloat16 or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return reference.gdn_prefill(qkv, a, b, A_log, dt_bias)
    return gdn_prefill_fast(qkv, a, b, A_log, dt_bias)


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    B, C = qkv.shape
    H = A_log.numel()
    if H != 16 or C != 6144 or qkv.dtype != torch.bfloat16 or state.dtype != torch.float32:
        return reference.gdn_decode(qkv, a, b, A_log, dt_bias, state)
    out = torch.empty((B, H, 128), device=qkv.device, dtype=qkv.dtype)
    err = _gdn_decode_lib.gdn_decode_launch(
        ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(state), ptr(out),
        ctypes.c_int(B), stream()
    )
    if err != 0:
        raise RuntimeError(f"gdn_decode_launch failed with CUDA error {err}")
    return out


def gated_rmsnorm(x, z, weight, eps):
    N, D = x.shape
    if D != 128 or x.dtype != torch.bfloat16 or z.dtype != torch.bfloat16 or weight.dtype != torch.float32:
        return reference.gated_rmsnorm(x, z, weight, eps)
    y = torch.empty_like(x)
    err = _elem_conv_lib.gated_rmsnorm_launch(
        ptr(x), ptr(z), ptr(weight), ptr(y),
        ctypes.c_int64(N), ctypes.c_float(eps), stream()
    )
    if err != 0:
        raise RuntimeError(f"gated_rmsnorm_launch failed with CUDA error {err}")
    return y
