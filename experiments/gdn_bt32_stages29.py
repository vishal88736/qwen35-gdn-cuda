"""Quick check: bt32 w8 s3/s4/s5 + bt16 w4/w8 s3/s4 + bt32 BV=32 on B=1,T=4096, and accuracy vs FP32."""
import ctypes
import sys
from pathlib import Path
from statistics import median

import torch
import triton

sys.path.insert(0, str(Path("experiments/.build/compact21").resolve()))
from gdnbench.cuda import ptr, stream
from gdn_prefill import _gdn_kkt_kernel, _solve_lib
from gdn_fused_epilogue import _gdn_scan_gated_q8_bt16_kernel, make_h64_sign_bf16


def bench(fns: dict, warmup=3, reps=10):
    keys = list(fns.keys())
    ts = {k: [] for k in keys}
    for it in range(warmup + reps):
        order = keys if it % 2 == 0 else list(reversed(keys))
        for k in order:
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            e0.record(); fns[k](); e1.record(); e1.synchronize()
            if it >= warmup:
                ts[k].append(e0.elapsed_time(e1))
    return {k: median(v) for k, v in ts.items()}


def main():
    torch.manual_seed(7)
    B, T, H, D = 1, 4096, 16, 128
    qkv = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16) * 0.2
    a = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    A_log = torch.full((16,), -2.0, device="cuda")
    dt = torch.randn(16, device="cuda") * 0.2
    pk = torch.randn(B * T, 8192, device="cuda", dtype=torch.bfloat16) * 0.2
    nw_t = torch.ones(128, device="cuda")
    h64 = make_h64_sign_bf16(torch.device("cuda"))
    oq = torch.empty(B * T, 2048, device="cuda", dtype=torch.int8)
    osc = torch.empty(B * T, 16, device="cuda")
    S_out = torch.empty(B, H, D, D, device="cuda", dtype=torch.float16)

    def make_fn(bt, knw, snw, sns):
        def fn():
            NT = triton.cdiv(T, bt)
            nc = B * H * NT
            A = torch.empty((nc, bt, bt), device=qkv.device, dtype=torch.bfloat16)
            gc = torch.empty((nc, bt), device=qkv.device, dtype=torch.float32)
            be = torch.empty((nc, bt), device=qkv.device, dtype=torch.float32)
            _gdn_kkt_kernel[(NT, B * H)](
                qkv, a, b, A_log, dt, A, gc, be, T, NT,
                qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
                H=H, D=D, BT=bt, num_warps=knw, num_stages=2,
            )
            if bt == 32:
                _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
            else:
                _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
            return _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
                qkv, A, gc, be, pk, nw_t, h64, oq, osc, S_out, T, NT,
                qkv.stride(0), qkv.stride(1), T * 8192, 8192, T * 2048, 2048, T * 16, 16,
                z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64,
                num_warps=snw, num_stages=sns,
            )
        return fn

    cfgs = [
        ("bt16_w4s2", 16, 1, 4, 2),
        ("bt16_w4s4", 16, 1, 4, 4),
        ("bt16_w8s3", 16, 1, 8, 3),
        ("bt32_w8s2", 32, 2, 8, 2),
        ("bt32_w8s3", 32, 2, 8, 3),
        ("bt32_w8s4", 32, 2, 8, 4),
        ("bt32_w8s5", 32, 2, 8, 5),
        ("bt32_w4s3", 32, 2, 4, 3),
    ]
    fns, meta = {}, {}
    for nm, bt, knw, snw, sns in cfgs:
        try:
            k = make_fn(bt, knw, snw, sns)()
            torch.cuda.synchronize()
            meta[nm] = (k.n_regs, k.n_spills, k.metadata.shared)
            fns[nm] = make_fn(bt, knw, snw, sns)
        except Exception as e:
            print(f"skip {nm}: {e}", flush=True)
    res = bench(fns, warmup=3, reps=10)
    base = res["bt16_w4s2"]
    print(f"=== B=1, T=4096 FULL KKT+solve+scan ===", flush=True)
    for nm, ms in sorted(res.items(), key=lambda x: x[1]):
        r, sp, sm = meta[nm]
        print(f"  {nm:12s} {ms:.4f} ms  18L={ms*18:5.2f}  save={(base-ms)*18:+5.2f} ms  "
              f"regs={r:3d} spills={sp:3d} smem={sm/1024:.1f}KB", flush=True)

    # FP32 accuracy check on T=512
    from gdnbench.ops.gdn_prefill import ref_gdn_prefill
    T2 = 512
    qkv2 = torch.randn(1, T2, 6144, device="cuda", dtype=torch.bfloat16) * 0.2
    a2 = torch.randn(1, T2, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    b2 = torch.randn(1, T2, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    pk2 = torch.randn(T2, 8192, device="cuda", dtype=torch.bfloat16) * 0.2
    o_ref, S_ref = ref_gdn_prefill(qkv2, a2, b2, A_log, dt)
    S_ref_f = S_ref.float()
    for bt, knw, snw, sns in ((16, 1, 4, 2), (32, 2, 8, 3)):
        oq2 = torch.empty(T2, 2048, device="cuda", dtype=torch.int8)
        os2 = torch.empty(T2, 16, device="cuda")
        S2 = torch.empty(1, H, D, D, device="cuda", dtype=torch.float16)
        NT = triton.cdiv(T2, bt)
        nc = H * NT
        A = torch.empty((nc, bt, bt), device="cuda", dtype=torch.bfloat16)
        gc = torch.empty((nc, bt), device="cuda")
        be = torch.empty((nc, bt), device="cuda")
        _gdn_kkt_kernel[(NT, H)](
            qkv2, a2, b2, A_log, dt, A, gc, be, T2, NT,
            qkv2.stride(0), qkv2.stride(1), a2.stride(0), a2.stride(1),
            H=H, D=D, BT=bt, num_warps=knw, num_stages=2,
        )
        if bt == 32:
            _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
        else:
            _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(nc), stream())
        _gdn_scan_gated_q8_bt16_kernel[(H,)](
            qkv2, A, gc, be, pk2, nw_t, h64, oq2, os2, S2, T2, NT,
            qkv2.stride(0), qkv2.stride(1), T2 * 8192, 8192, T2 * 2048, 2048, T2 * 16, 16,
            z_off=6144, eps=1e-6, H=H, D=D, BT=bt, BV=64,
            num_warps=snw, num_stages=sns,
        )
        rel_s = (S2.float() - S_ref_f).norm() / S_ref_f.norm()
        print(f"vs FP32 ref (T={T2}) BT={bt}: S_rel_l2={rel_s.item():.6f}  S_max={(S2.float()-S_ref_f).abs().max().item():.6f}", flush=True)


if __name__ == "__main__":
    main()
