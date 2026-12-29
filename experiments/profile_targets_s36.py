"""Targeted micro-profiler for Stage 36 priority areas on local RTX 4050.

Measures:
1. B1 weight streaming per kernel & matrix shape (bytes, ms, achieved GB/s) + L2 cold vs warm gdn_mega_fp16_b1.
2. B32 recurrent-state traffic: gdn_mega_win32_b64_fpn<12> at w=0,7,15,23,31 + w8a16_g128_rowmaj GB/s.
3. Prefill GDN + conv1d + h128_q8_to_row_i8_3584 / h2048 cost breakdown.
"""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import load_dims, load_submission
from gdnbench.cuda import ptr, stream
from gdnbench.weights import load_weights

S34_DIR = Path("experiments/stage34_candidate")
OUT_PATH = Path("experiments/results/stage36/profile_targets_4050.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def time_fn(fn, warmup=5, reps=25, flush_buf=None):
    for _ in range(warmup):
        if flush_buf is not None:
            flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        if flush_buf is not None:
            flush_buf.zero_()
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    m = median(ts)
    mad = median(abs(x - m) for x in ts)
    return m, mad


@torch.no_grad()
def main():
    dims = load_dims()
    weights = load_weights()
    sub = load_submission(str(S34_DIR))
    m = sub.backbone(weights, dims)
    del weights
    torch.cuda.empty_cache()

    # Locate backbone module for ctypes libs
    bb_mod = sys.modules[m.__class__.__module__]
    bk = bb_mod._bk_lib
    w4 = bb_mod._w4_lib
    w6b = bb_mod._w6b_lib
    sf = bb_mod._sf_lib
    i8r = bb_mod._i8r_lib
    qg = bb_mod.w8a16_g128_gemm

    flush = torch.empty(32 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)  # 32 MB > 24 MB L2
    res = {"b1": {}, "b32": {}, "prefill": {}}

    # ---- 1. B1 weight streaming ----
    print("=== 1. B1 weight streaming (L2-flushed 32 MB) ===", flush=True)
    m._ensure_workspace(1, 512)
    s = stream()
    x1 = torch.randn((1, 1024), device="cuda", dtype=torch.bfloat16)
    x2 = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16)
    x35 = torch.randn((1, 3584), device="cuda", dtype=torch.bfloat16)
    o_gu = torch.empty((1, 7168), device="cuda", dtype=torch.bfloat16)
    o_qkvz = torch.empty((1, 8192), device="cuda", dtype=torch.bfloat16)
    o_qkv = torch.empty((1, 5120), device="cuda", dtype=torch.bfloat16)
    o_h = torch.empty((1, 1024), device="cuda", dtype=torch.bfloat16)
    o_ba = torch.empty((1, 32), device="cuda", dtype=torch.bfloat16)
    o_lm = torch.empty((1, dims.vocab), device="cuda", dtype=torch.bfloat16)

    L0 = m.layers[0]    # GDN, W8
    L8 = m.layers[8]    # Attn, W6 mid
    L9 = m.layers[9]    # GDN, W6 mid
    L2 = m.layers[2]    # Attn? Wait check
    for li, L in enumerate(m.layers):
        if L["type"] == "full_attention" and "proj6" not in L:
            La = L
            break
    for li, L in enumerate(m.layers):
        if L["type"] == "linear_attention" and "proj6" in L:
            L6g = L
            break
    for li, L in enumerate(m.layers):
        if L["type"] == "full_attention" and "proj6" in L:
            L6a = L
            break

    b1_cases = [
        ("w8_gu_7168x1024", 7168 * (1024 + 32), lambda: bk.w8g128_gemm_a16_launch(ptr(x1), ptr(L0["w_gu_q"]), ptr(L0["w_gu_sc"]), ptr(o_gu), 1, 7168, 1024, s)),
        ("w8_dn_1024x3584", 1024 * (3584 + 112), lambda: bk.w8g128_gemm_a16_launch(ptr(x35), ptr(L0["w_dn_q"]), ptr(L0["w_dn_sc"]), ptr(o_h), 1, 1024, 3584, s)),
        ("w8_out_1024x2048", 1024 * (2048 + 64), lambda: bk.w8g128_gemm_a16_launch(ptr(x2), ptr(L0["w_out_q"]), ptr(L0["w_out_sc"]), ptr(o_h), 1, 1024, 2048, s)),
        ("w8_qkvz_ba_8192x1024", 8192 * (1024 + 32) + 32 * 2048, lambda: bk.w8g128_qkvz_ba_a16_launch(ptr(x1), ptr(L0["w_qkvz_q"]), ptr(L0["w_qkvz_sc"]), ptr(L0["w_ba"]), ptr(o_qkvz), ptr(o_ba), 1, s)),
        ("w8_qkv_5120x1024", 5120 * (1024 + 32), lambda: bk.w8g128_gemm_a16_launch(ptr(x1), ptr(La["w_qkv_q"]), ptr(La["w_qkv_sc"]), ptr(o_qkv), 1, 5120, 1024, s)),
        ("w6_qkvz_ba_8192x1024", 8192 * (512 + 256 + 16) + 32 * 2048, lambda: bk.w6_qkvz_ba_launch(ptr(x1), ptr(L6g["proj6"][0]), ptr(L6g["proj6"][1]), ptr(L6g["proj6"][2]), ptr(L6g["w_ba"]), ptr(o_qkvz), ptr(o_ba), s)),
        ("w6_qkv_5120x1024", 5120 * (512 + 256 + 16), lambda: bk.w6a16_g128_lm_gemv_launch(ptr(x1), ptr(L6a["proj6"][0]), ptr(L6a["proj6"][1]), ptr(L6a["proj6"][2]), ptr(o_qkv), 1, 5120, s)),
        ("w6_dn_1024x3584", 1024 * (1792 + 896 + 112), lambda: w6b.w6_down_g64_launch(ptr(x35), ptr(L6g["dn6"][0]), ptr(L6g["dn6"][1]), ptr(L6g["dn6"][2]), ptr(o_h), s)),
        ("w4_lm_248320x1024", dims.vocab * (512 + 32), lambda: w4.w4g64_lm_gemv_launch(ptr(x1), ptr(m.lm4), ptr(m.sc4), ptr(o_lm), 1, dims.vocab, s)),
    ]
    for nm, nbytes, fn in b1_cases:
        ms, mad = time_fn(fn, warmup=5, reps=25, flush_buf=flush)
        gbps = (nbytes / 1e9) / (ms / 1e3)
        res["b1"][nm] = dict(bytes=nbytes, ms=round(ms, 4), mad=round(mad, 4), gbps=round(gbps, 2))
        print(f"  {nm:24s} {nbytes/1e6:7.2f} MB  {ms:7.4f}±{mad:.4f} ms  {gbps:6.2f} GB/s", flush=True)

    # Also test gdn_mega_fp16_b1 cold (L2 flushed) vs warm (L2 hit)
    ms_c, mad_c = time_fn(
        lambda: bk.gdn_mega_fp16_b1_launch(
            ptr(m.gdn_packed), ptr(m.conv_states[0]), ptr(L0["conv_w"]),
            ptr(m.ba_buf), ptr(L0["A_log"]), ptr(L0["dt_bias"]), ptr(L0["norm_w"]),
            ptr(m.ssm_states[0]), ptr(m.gdn_y), 1, 8192, 6144, ctypes.c_float(m.eps), s,
        ),
        warmup=5, reps=31, flush_buf=flush,
    )
    ms_w, mad_w = time_fn(
        lambda: bk.gdn_mega_fp16_b1_launch(
            ptr(m.gdn_packed), ptr(m.conv_states[0]), ptr(L0["conv_w"]),
            ptr(m.ba_buf), ptr(L0["A_log"]), ptr(L0["dt_bias"]), ptr(L0["norm_w"]),
            ptr(m.ssm_states[0]), ptr(m.gdn_y), 1, 8192, 6144, ctypes.c_float(m.eps), s,
        ),
        warmup=10, reps=31, flush_buf=None,
    )
    # State R+W = 16 * 128 * 128 * 2 * 2 = 1.0486 MB
    res["b1"]["gdn_mega_fp16_b1_cold"] = dict(bytes=1048576, ms=round(ms_c, 4), mad=round(mad_c, 4), gbps=round(1.048576 / ms_c, 2))
    res["b1"]["gdn_mega_fp16_b1_warm"] = dict(bytes=1048576, ms=round(ms_w, 4), mad=round(mad_w, 4), gbps=round(1.048576 / ms_w, 2))
    print(f"  gdn_mega_fp16_b1 cold    {ms_c:7.4f}±{mad_c:.4f} ms  ({1.048576/ms_c:6.2f} GB/s state R+W)", flush=True)
    print(f"  gdn_mega_fp16_b1 warm    {ms_w:7.4f}±{mad_w:.4f} ms  (18L warm={ms_w*18:.4f} vs cold={ms_c*18:.4f} ms)", flush=True)
    m._release_workspace()

    # ---- 2. B32 recurrent-state traffic & w8a16_rowmaj ----
    print("\n=== 2. B32 win32 recurrent-state traffic & w8a16_rowmaj ===", flush=True)
    m._ensure_workspace(32, 288)
    s = stream()
    # Initialize finite buffers
    m.gdn_packed.zero_()
    m.conv_states[0].zero_()
    m.ba_buf.zero_()
    m._s0_hi_all.zero_()
    m._s0_lo_all.zero_()
    m._s0_eb_all.zero_()
    m._win_k_all.zero_()
    m._win_u_all.zero_()
    m._win_g_all.zero_()
    for w_val in (0, 7, 15, 23, 31):
        m.win_pos.fill_(w_val)
        def _call_win(slot=0):
            sf.gdn_mega_win32_b64_fp12_launch(
                ptr(m.gdn_packed), ptr(m.conv_states[slot]), ptr(L0["conv_w"]),
                ptr(m.ba_buf), ptr(L0["A_log"]), ptr(L0["dt_bias"]), ptr(L0["norm_w"]),
                ptr(m._s0_hi_all[slot]), ptr(m._s0_lo_all[slot]), ptr(m._s0_eb_all[slot]),
                ptr(m.win_k[slot]), ptr(m.win_u[slot]), ptr(m.win_g[slot]), ptr(m.win_pos),
                ptr(m.gdn_y), ctypes.c_void_p(0), 32, 8192, 6144, ctypes.c_float(m.eps), s,
            )
        ms_c, mad_c = time_fn(_call_win, warmup=5, reps=25, flush_buf=flush)
        nbytes = 32 * 16 * (24576 + w_val * 512)
        gbps = (nbytes / 1e9) / (ms_c / 1e3)
        res["b32"][f"gdn_win32_fp12_w{w_val}"] = dict(w=w_val, bytes=nbytes, ms=round(ms_c, 4), mad=round(mad_c, 4), gbps=round(gbps, 2), ms_18l=round(ms_c * 18, 4))
        print(f"  win32_fp12 w={w_val:2d}  {nbytes/1e6:6.2f} MB/L  {ms_c:7.4f}±{mad_c:.4f} ms  {gbps:6.2f} GB/s  18L={ms_c*18:.3f} ms", flush=True)

    # Flush B=32 timing
    m.win_pos.fill_(31)
    ms_fl, mad_fl = time_fn(
        lambda: sf.gdn_win32_flush_all18_fp12_launch(
            ptr(m._s0_hi_all), ptr(m._s0_lo_all), ptr(m._s0_eb_all),
            ptr(m._win_k_all), ptr(m._win_u_all), ptr(m._win_g_all),
            ptr(m.win_pos), 32, 18, s,
        ),
        warmup=3, reps=15, flush_buf=flush,
    )
    res["b32"]["flush_all18_fp12_b32"] = dict(bytes=9216 * (49152 + 16384), ms=round(ms_fl, 4), mad=round(mad_fl, 4), gbps=round((9216 * 65536 / 1e9) / (ms_fl / 1e3), 2))
    print(f"  flush_all18_b32  {9216*65536/1e6:6.2f} MB    {ms_fl:7.4f}±{mad_fl:.4f} ms  {(9216*65536/1e9)/(ms_fl/1e3):6.2f} GB/s", flush=True)

    # w8a16_g128_rowmaj per matrix shape (B=32)
    x32_1 = torch.randn((32, 1024), device="cuda", dtype=torch.bfloat16)
    x32_2 = torch.randn((32, 2048), device="cuda", dtype=torch.bfloat16)
    x32_35 = torch.randn((32, 3584), device="cuda", dtype=torch.bfloat16)
    o32_gu = torch.empty((32, 7168), device="cuda", dtype=torch.bfloat16)
    o32_qkvz = torch.empty((32, 8192), device="cuda", dtype=torch.bfloat16)
    o32_qkv = torch.empty((32, 5120), device="cuda", dtype=torch.bfloat16)
    o32_h = torch.empty((32, 1024), device="cuda", dtype=torch.bfloat16)
    b32_w8 = [
        ("w8a16_32x7168x1024", 7168 * 1056, lambda: qg(x32_1, L0["w_gu_q"], L0["w_gu_sc"], o32_gu)),
        ("w8a16_32x8192x1024", 8192 * 1056, lambda: qg(x32_1, L0["w_qkvz_q"], L0["w_qkvz_sc"], o32_qkvz)),
        ("w8a16_32x5120x1024", 5120 * 1056, lambda: qg(x32_1, La["w_qkv_q"], La["w_qkv_sc"], o32_qkv)),
        ("w8a16_32x1024x3584", 1024 * 3696, lambda: qg(x32_35, L0["w_dn_q"], L0["w_dn_sc"], o32_h)),
        ("w8a16_32x1024x2048", 1024 * 2112, lambda: qg(x32_2, L0["w_out_q"], L0["w_out_sc"], o32_h)),
    ]
    for nm, nbytes, fn in b32_w8:
        ms_c, mad_c = time_fn(fn, warmup=5, reps=25, flush_buf=flush)
        gbps = (nbytes / 1e9) / (ms_c / 1e3)
        res["b32"][nm] = dict(bytes=nbytes, ms=round(ms_c, 4), mad=round(mad_c, 4), gbps=round(gbps, 2))
        print(f"  {nm:24s} {nbytes/1e6:6.2f} MB  {ms_c:7.4f}±{mad_c:.4f} ms  {gbps:6.2f} GB/s", flush=True)
    m._release_workspace()

    # ---- 3. Prefill GDN + conv1d + h128_q8_to_row ----
    print("\n=== 3. Prefill GDN & i8r conversion (1x4096 and 8x512) ===", flush=True)
    gdn_fe = bb_mod.gdn_prefill_fused_gated_q8
    for B, T in ((1, 4096), (8, 512)):
        N = B * T
        qkv_c = torch.randn((B, T, 6144), device="cuda", dtype=torch.bfloat16)
        a_buf = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16)
        b_buf = torch.randn((B, T, 16), device="cuda", dtype=torch.bfloat16)
        pk = torch.randn((N, 8192), device="cuda", dtype=torch.bfloat16)
        cs = torch.empty((B, 6144, 4), device="cuda", dtype=torch.bfloat16)
        yq = torch.empty((N, 2048), device="cuda", dtype=torch.int8)
        ysc = torch.empty((N, 16), device="cuda", dtype=torch.float32)
        yrq = torch.empty((N, 2048), device="cuda", dtype=torch.int8)
        yrsc = torch.empty((N,), device="cuda", dtype=torch.float32)
        mq = torch.randint(-127, 127, (N, 3584), device="cuda", dtype=torch.int8)
        msc = torch.rand((N, 28), device="cuda", dtype=torch.float32)
        mrq = torch.empty((N, 3584), device="cuda", dtype=torch.int8)
        mrsc = torch.empty((N,), device="cuda", dtype=torch.float32)
        S_dst = torch.empty((B, 16, 128, 128), device="cuda", dtype=torch.float16)

        t_conv, _ = time_fn(lambda: bk.conv1d_prefill_strided_launch(ptr(pk), ptr(L0["conv_w"]), ptr(qkv_c), ptr(cs), B, T, 6144, 8192, s), warmup=3, reps=15)
        t_gdn, _ = time_fn(lambda: gdn_fe(qkv_c, a_buf, b_buf, L0["A_log"], L0["dt_bias"], pk, L0["norm_w"], m.h64_sign_bf, yq, ysc, S_dst, 6144, m.eps), warmup=3, reps=15)
        t_h35, _ = time_fn(lambda: i8r.h128_q8_to_row_i8_3584_launch(ptr(mq), ptr(msc), ptr(mrq), ptr(mrsc), ctypes.c_int64(N), s), warmup=3, reps=15)
        t_h20, _ = time_fn(lambda: i8r.h128_q8_to_h2048_i8r_launch(ptr(yq), ptr(ysc), ptr(yrq), ptr(yrsc), ctypes.c_int64(N), s), warmup=3, reps=15)
        lbl = f"{B}x{T}"
        res["prefill"][lbl] = dict(
            conv1d_ms=round(t_conv, 4), conv1d_18l=round(t_conv * 18, 3),
            gdn_fe_ms=round(t_gdn, 4), gdn_fe_18l=round(t_gdn * 18, 3),
            h128_to_row_3584_ms=round(t_h35, 4), h3584_24l=round(t_h35 * 24, 3),
            h128_to_h2048_ms=round(t_h20, 4), h2048_24l=round(t_h20 * 24, 3),
        )
        print(f"  {lbl}: conv1d={t_conv:.4f} (18L={t_conv*18:.2f})  gdn_fe={t_gdn:.4f} (18L={t_gdn*18:.2f})  h3584={t_h35:.4f} (24L={t_h35*24:.2f})  h2048={t_h20:.4f} (24L={t_h20*24:.2f})", flush=True)

    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n[done] saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
