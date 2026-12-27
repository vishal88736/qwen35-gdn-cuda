"""Test accuracy of per-row INT8 (in H_128 space) vs group-128 INT8 for prefill & decode across 7 groups."""
from pathlib import Path
import json
import sys
import shutil
import torch

ROOT = Path("experiments/.build/s32")


def build_i8_row_test(tag: str = "w8qd_w4_i8r_acc", src_tag: str = "w8qd_w4"):
    dest = ROOT / tag
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in (ROOT / src_tag).iterdir():
        if f.suffix in (".py", ".cu"):
            shutil.copyfile(f, dest / f.name)

    # Check accuracy of per-row weight quantization (keeping group-128 activation scales OR per-row activation scales).
    # First test weight per-row + act per-row by adding a per-row quantizer inside backbone.py and quant_gemm.py!
    qg = dest / "quant_gemm.py"
    qs = qg.read_text()
    # Replace g128 scale inside _w8a8_g128_gemm_kernel? No, keep g128 kernel AND overwrite per-row tensors?
    # Even simpler: broadcast the per-row scale across all K//128 groups and re-quantize weight & activation per-row!
    # That tests exact per-row INT8 math numerically without needing to touch CUDA kernels yet!
    p = dest / "backbone.py"
    s = p.read_text()
    old = """def _rotate_and_quantize_i8_g128(w: torch.Tensor, h128: torch.Tensor):
    \"\"\"Blockwise W @ H_128 in fp32 (chunked for low peak VRAM) -> symmetric INT8 g128.\"\"\"
    N, K = w.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    q = torch.empty((N, K), device=w.device, dtype=torch.int8)
    sc = torch.empty((N, K // 128), device=w.device, dtype=torch.float32)
    chunk = 2048
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wg = w[i:j].float().view(j - i, K // 128, 128) @ h128
        s_ = _refine_scale(wg, 127)
        q[i:j] = (wg / s_.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(j - i, K)
        sc[i:j] = s_
    return q, sc"""
    new = """def _rotate_and_quantize_i8_g128(w: torch.Tensor, h128: torch.Tensor):
    \"\"\"Diagnostic per-row INT8 in H_128 space (stored in g128 shape to test exact accuracy).\"\"\"
    N, K = w.shape
    assert K % 128 == 0
    q = torch.empty((N, K), device=w.device, dtype=torch.int8)
    sc = torch.empty((N, K // 128), device=w.device, dtype=torch.float32)
    chunk = 2048
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wr = (w[i:j].float().view(j - i, K // 128, 128) @ h128).view(j - i, K)
        s_ = _refine_scale(wr, 127)
        q[i:j] = (wr / s_.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        sc[i:j] = s_.unsqueeze(-1).expand(j - i, K // 128)
    return q, sc"""
    assert s.count(old) == 1
    s = s.replace(old, new)

    # Also simulate per-row activation scale inside w8a8_g128_gemm (and keep g128 MLP fusion tested cleanly)
    qs_old = "def w8a8_g128_gemm("
    qs_new = """def _to_row_act(a_q, a_sc):
    af = a_q.float().view(a_q.shape[0], -1, 128) * a_sc.unsqueeze(-1)
    ar = af.view(a_q.shape[0], -1)
    sr = ar.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
    qr = (ar / sr).round().clamp(-127, 127).to(torch.int8)
    return qr, sr.expand_as(a_sc).contiguous()


def w8a8_g128_gemm("""
    assert qs.count(qs_old) == 1
    qs = qs.replace(qs_old, qs_new)
    qs = qs.replace(
        "    M, K = a_q.shape\n    N = b_q.shape[0]\n",
        "    a_q, a_sc = _to_row_act(a_q, a_sc)\n    M, K = a_q.shape\n    N = b_q.shape[0]\n",
    )
    qs = qs.replace(
        "    M, K = a_q.shape\n    N = wg_q.shape[0]\n",
        "    a_q, a_sc = _to_row_act(a_q, a_sc)\n    M, K = a_q.shape\n    N = wg_q.shape[0]\n",
    )
    qg.write_text(qs)
    p.write_text(s)
    print(f"Built {dest} (per-row INT8 accuracy test)")


if __name__ == "__main__":
    build_i8_row_test(*(sys.argv[1:]))
