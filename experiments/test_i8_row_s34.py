"""Unit parity & edge-shape checks for Stage 34 i8_row_s34.cu and quant_gemm_s34.py."""
import ctypes
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path.cwd()))
from gdnbench.cuda import load_cuda, ptr, stream
sys.path.insert(0, str(Path.cwd() / "experiments"))
import quant_gemm_s34 as qg

lib = load_cuda(["experiments/i8_row_s34.cu"], name="test_i8_row_s34_k")
for fn in ("rmsnorm_1024_q8_h1024_row_launch", "h128_q8_to_h2048_i8r_launch", "h128_q8_to_row_i8_3584_launch"):
    getattr(lib, fn).restype = ctypes.c_int


def make_h(n):
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    k = 1
    while k < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        k *= 2
    return h * (n ** -0.5)


@torch.no_grad()
def main():
    h128 = make_h(128)
    h1024 = make_h(1024)
    h2048 = make_h(2048)

    # 1) rmsnorm_1024_q8_h1024_row_launch
    for N in (1, 13, 128, 257):
        x = torch.randn((N, 1024), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((1024,), device="cuda", dtype=torch.float32) + 1.0
        oq = torch.empty((N, 1024), device="cuda", dtype=torch.int8)
        os_ = torch.empty((N,), device="cuda", dtype=torch.float32)
        obf = torch.empty((N, 1024), device="cuda", dtype=torch.bfloat16)
        err = lib.rmsnorm_1024_q8_h1024_row_launch(ptr(x), ptr(w), ptr(oq), ptr(os_), ptr(obf), ctypes.c_int64(N), ctypes.c_float(1e-6), ctypes.c_int(1), stream())
        assert err == 0
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * w
        y128 = (y.view(N, 8, 128) @ h128).view(N, 1024)
        y1024 = y @ h1024
        rel_bf = ((obf.float() - y128).norm() / y128.norm()).item()
        yq = oq.float() * os_[:, None]
        rel_q = ((yq - y1024).norm() / y1024.norm()).item()
        assert rel_bf < 0.005 and rel_q < 0.02, (N, rel_bf, rel_q)
    print(f"[PASS] rmsnorm_1024_q8_h1024_row (last rel_bf={rel_bf:.5f}, rel_q={rel_q:.5f})")

    # 2) h128_q8_to_h2048_i8r_launch
    for N in (1, 17, 256):
        xf = torch.randn((N, 2048), device="cuda", dtype=torch.float32)
        xg = xf.view(N, 16, 128)
        sc = xg.abs().amax(-1).clamp_min(1e-12) / 127.0
        iq = (xg / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(N, 2048)
        oq = torch.empty_like(iq)
        os_ = torch.empty((N,), device="cuda", dtype=torch.float32)
        assert lib.h128_q8_to_h2048_i8r_launch(ptr(iq), ptr(sc), ptr(oq), ptr(os_), ctypes.c_int64(N), stream()) == 0
        ref = ((iq.float().view(N, 16, 128) * sc.unsqueeze(-1)) @ h128).view(N, 2048) @ h2048
        got = oq.float() * os_[:, None]
        rel = ((got - ref).norm() / ref.norm()).item()
        assert rel < 0.02, (N, rel)
    print(f"[PASS] h128_q8_to_h2048_i8r (last rel={rel:.5f})")

    # 3) h128_q8_to_row_i8_3584_launch
    for N in (1, 17, 256):
        xg = torch.randn((N, 28, 128), device="cuda", dtype=torch.float32)
        sc = xg.abs().amax(-1).clamp_min(1e-12) / 127.0
        iq = (xg / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(N, 3584)
        oq = torch.empty_like(iq)
        os_ = torch.empty((N,), device="cuda", dtype=torch.float32)
        assert lib.h128_q8_to_row_i8_3584_launch(ptr(iq), ptr(sc), ptr(oq), ptr(os_), ctypes.c_int64(N), stream()) == 0
        ref = (iq.float().view(N, 28, 128) * sc.unsqueeze(-1)).view(N, 3584)
        got = oq.float() * os_[:, None]
        rel = ((got - ref).norm() / ref.norm()).item()
        assert rel < 0.02, (N, rel)
    print(f"[PASS] h128_q8_to_row_i8_3584 (last rel={rel:.5f})")

    # 4) Triton i8_row GEMM & g128 EVEN_MN + odd shapes
    for M, N, K in [(130, 1024, 2048), (128, 8192, 1024), (257, 5120, 1024), (512, 1024, 3584), (37, 1024, 2048)]:
        aq = torch.randint(-60, 60, (M, K), device="cuda", dtype=torch.int8)
        bq = torch.randint(-60, 60, (N, K), device="cuda", dtype=torch.int8)
        sa = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
        sb = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
        res0 = torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 0.1
        out = res0.clone()
        qg.w8a8_i8_row_gemm(aq, sa, bq, sb, out, add_res=True)
        ref = ((aq.float() @ bq.float().t()) * (sa[:, None] * sb[None, :])).to(torch.bfloat16).float() + res0.float()
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        assert rel < 0.006, (M, N, K, rel)
        # Check g128 EVEN_MN path
        sag = torch.rand((M, K // 128), device="cuda", dtype=torch.float32) * 0.01
        sbg = torch.rand((N, K // 128), device="cuda", dtype=torch.float32) * 0.01
        out2 = res0.clone()
        qg.w8a8_g128_gemm(aq, sag, bq, sbg, out2, add_res=True)
        af = (aq.float().view(M, K // 128, 128) * sag.unsqueeze(-1)).view(M, K)
        bf = (bq.float().view(N, K // 128, 128) * sbg.unsqueeze(-1)).view(N, K)
        ref2 = (af @ bf.t()).to(torch.bfloat16).float() + res0.float()
        rel2 = ((out2.float() - ref2).norm() / ref2.norm()).item()
        assert rel2 < 0.006, (M, N, K, rel2)
    print("[PASS] Triton i8_row & g128 EVEN_MN/masked parity across odd & aligned shapes")

    # 5) MLP i8_row fused
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    hs = h.to(torch.bfloat16).contiguous()
    for M in (130, 256, 512):
        N, K = 3584, 1024
        aq = torch.randint(-40, 40, (M, K), device="cuda", dtype=torch.int8)
        wg = torch.randint(-40, 40, (N, K), device="cuda", dtype=torch.int8)
        wu = torch.randint(-40, 40, (N, K), device="cuda", dtype=torch.int8)
        sa = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.01
        sg = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
        su = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.01
        oq = torch.empty((M, N), device="cuda", dtype=torch.int8)
        osc = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
        qg.w8a8_i8_row_mlp_swiglu_h128_q8(aq, sa, wg, sg, wu, su, hs, oq, osc)
        g = (aq.float() @ wg.float().t()) * (sa[:, None] * sg[None, :])
        u = (aq.float() @ wu.float().t()) * (sa[:, None] * su[None, :])
        yr = (F.silu(g) * u).view(M, N // 128, 128) @ h128
        got = (oq.float().view(M, N // 128, 128) * osc.unsqueeze(-1))
        rel = ((got - yr).norm() / yr.norm()).item()
        assert rel < 0.02, (M, rel)
    print("[PASS] Triton i8_row fused MLP SwiGLU+H128+Q8 parity")


if __name__ == "__main__":
    main()
