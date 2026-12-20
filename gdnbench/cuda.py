"""Helper for CUDA C++ submissions: compile .cu files into a shared library and call them through ctypes.

    from gdnbench.cuda import load_cuda, ptr, stream
    lib = load_cuda(["my_kernels.cu"])               # functions must be declared extern "C"
    lib.my_norm(ptr(x), ptr(z), ptr(w), ptr(y), ctypes.c_int(N), stream())

Pointers come from torch tensors (device memory is shared with PyTorch); pass torch's current stream so the
work is ordered with the rest of the model. torch.utils.cpp_extension also works if your nvcc matches the CUDA
version PyTorch was built with; this helper works with any nvcc that supports the GPU.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess

import torch


def nvcc_path() -> str:
    for cand in (os.environ.get("GDN_NVCC"), shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError("nvcc not found; set GDN_NVCC")


def load_cuda(sources, name: str = "ext", extra_flags=(), build_dir: str | None = None, verbose: bool = False):
    """Compile `sources` (list of .cu/.cpp paths) with nvcc -O3 for the current GPU and load the result.
    Rebuilds only when the sources or flags change. Returns a ctypes.CDLL."""
    sources = [os.path.abspath(s) for s in sources]
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    h = hashlib.sha256(repr((arch, tuple(extra_flags))).encode())
    for s in sources:
        h.update(open(s, "rb").read())
    build_dir = build_dir or os.path.join(os.path.dirname(sources[0]), ".build")
    os.makedirs(build_dir, exist_ok=True)
    so = os.path.join(build_dir, f"{name}_{h.hexdigest()[:12]}.so")
    if not os.path.exists(so):
        cmd = [nvcc_path(), "-O3", "-std=c++17", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC",
               *extra_flags, "-o", so + ".tmp", *sources]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{' '.join(cmd)}\n{r.stderr}")
        if verbose:
            print(r.stderr)
        os.replace(so + ".tmp", so)
    return ctypes.CDLL(so)


def ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
