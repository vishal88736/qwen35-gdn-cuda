"""Build Stage 29 candidates: Stage 28 + Tensor-Core m16n8k16 MMA flush + BT=32 w8s3 fused GDN when B*H<=SMs."""
import shutil
from pathlib import Path

from experiments.build_stage26 import patch_backbone_cu, patch_gdn_fused
from experiments.build_stage27 import patch_quant_gemm_27
from experiments.build_stage28 import patch_backbone_py_28

BASE = Path("experiments/.build/compact21")


def patch_gdn_fused_29(src: str, use_bt32_low_b: bool = True) -> str:
    src = patch_gdn_fused(src, enable_b1_t512=True)
    if not use_bt32_low_b:
        return src
    old_body = """    B, T, _ = qkv.shape
    H, D, BT = 16, 128, 16
    NT = triton.cdiv(T, BT)
    n_chunks = B * H * NT

    A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)

    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt_bias,
        A, gc, beta,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        a.stride(0), a.stride(1),
        H=H, D=D, BT=BT,
        num_warps=1, num_stages=2,
    )

    err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
    if err != 0:
        raise RuntimeError(f"solve_tril_16_bf16_launch failed with CUDA error {err}")

    pk_stride_t = gdn_packed.stride(0)
    oq_stride_t = out_q.stride(0)
    os_stride_t = out_sc.stride(0)
    _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
        qkv, A, gc, beta,
        gdn_packed, norm_w, h64_sign_bf,
        out_q, out_sc, S_out,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        T * pk_stride_t, pk_stride_t,
        T * oq_stride_t, oq_stride_t,
        T * os_stride_t, os_stride_t,
        z_off=z_off, eps=eps,
        H=H, D=D, BT=BT, BV=64,
        num_warps=4, num_stages=2,
    )"""
    new_body = """    B, T, _ = qkv.shape
    H = 16
    D = 128
    # When B*H <= num_sms (1 CTA/SM regardless), BT=32 w8 s3 (93.3 KB smem, 4 spills)
    # cuts sequential chunk steps in half and beats BT=16 w4 s2 by ~1.20x on B=1,T=4096.
    if B * H <= _get_num_sms(qkv.device):
        BT, kkt_nw, scan_nw, scan_ns = 32, 2, 8, 3
    else:
        BT, kkt_nw, scan_nw, scan_ns = 16, 1, 4, 2
    NT = triton.cdiv(T, BT)
    n_chunks = B * H * NT

    A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)

    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt_bias,
        A, gc, beta,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        a.stride(0), a.stride(1),
        H=H, D=D, BT=BT,
        num_warps=kkt_nw, num_stages=2,
    )

    if BT == 32:
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_32_bf16_launch failed with CUDA error {err}")
    else:
        err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_16_bf16_launch failed with CUDA error {err}")

    pk_stride_t = gdn_packed.stride(0)
    oq_stride_t = out_q.stride(0)
    os_stride_t = out_sc.stride(0)
    _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
        qkv, A, gc, beta,
        gdn_packed, norm_w, h64_sign_bf,
        out_q, out_sc, S_out,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        T * pk_stride_t, pk_stride_t,
        T * oq_stride_t, oq_stride_t,
        T * os_stride_t, os_stride_t,
        z_off=z_off, eps=eps,
        H=H, D=D, BT=BT, BV=64,
        num_warps=scan_nw, num_stages=scan_ns,
    )"""
    assert src.count(old_body) == 1
    return src.replace(old_body, new_body, 1)


def build(name: str, lm_mode: str, lm_k: int, w6_dn: bool, gt_layers: tuple, s0_fmt: int, use_bt32_low_b: bool = True):
    dst = Path("experiments/.build") / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in BASE.iterdir():
        if f.is_file() and f.suffix in (".py", ".cu"):
            shutil.copy2(f, dst / f.name)
    for cu in ("rerank25_fast.cu", "w5_lm25.cu", "w4_lm25.cu", "w6_b1_lib.cu"):
        shutil.copy2(Path("experiments") / cu, dst / cu)
    # Drop-in replacement: s0_fp10_mma_flush.cu exports identical symbols as s0_fp10_win32.cu
    shutil.copy2(Path("experiments/s0_fp10_mma_flush.cu"), dst / "s0_fp10_win32.cu")
    (dst / "backbone_kernels.cu").write_text(patch_backbone_cu((BASE / "backbone_kernels.cu").read_text()))
    (dst / "quant_gemm.py").write_text(patch_quant_gemm_27((BASE / "quant_gemm.py").read_text(), mlp_b64_64x128=True, mlp_s3=True))
    (dst / "gdn_fused_epilogue.py").write_text(patch_gdn_fused_29((BASE / "gdn_fused_epilogue.py").read_text(), use_bt32_low_b=use_bt32_low_b))
    (dst / "backbone.py").write_text(patch_backbone_py_28(
        (BASE / "backbone.py").read_text(), lm_mode, lm_k, 3.5, w6_dn, gt_layers, s0_fmt,
    ))
    print(f"Built {dst}", flush=True)


if __name__ == "__main__":
    build("stage29_w4_dn_fp10", "w4", 2048, True, (), 10, True)
    build("stage29_w4_dn_fp12", "w4", 2048, True, (), 12, True)
    build("stage29_w5_k512_dn_fp10", "w5", 512, True, (), 10, True)
    build("stage29_w5_k512_dn_fp12", "w5", 512, True, (), 12, True)
