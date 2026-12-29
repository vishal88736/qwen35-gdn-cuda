"""Benchmark warp-level reduction + barrier elimination in gdn_mega_fp16_b1 and gdn_mega_win32_b64."""
import ctypes
import json
import sys
from pathlib import Path
from statistics import median

import torch
from gdnbench import load_dims, load_submission
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.weights import load_weights

src = Path("experiments/.build/compact21/backbone_kernels.cu").read_text()

# Extract helper headers + both kernels? Simpler: compile two copies of backbone_kernels.cu into experiments/.build/
orig_cu = Path("experiments/.build/compact21/backbone_kernels.cu")
opt_cu = Path("experiments/.build/gdn_warp25.cu")

patched = src
# 1) gdn_mega_win32_b64_kernel: reduce s_red_k/s_red_q from [8][16][8] to [4][16][8] using shfl_xor_sync(16)
old_w_decl = "__shared__ float s_red_k[8][16][8], s_red_q[8][16][8];"
new_w_decl = "__shared__ float s_red_k[4][16][8], s_red_q[4][16][8];"
assert patched.count(old_w_decl) == 1
patched = patched.replace(old_w_decl, new_w_decl, 1)

old_w_st = """    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_red_k[ky][vx][j] = fmaf(yk[j], e_gcur, vpc[j]);
        s_red_q[ky][vx][j] = fmaf(yq[j], e_gcur, oc[j]);
    }
    __syncthreads();

    if (warp_id == 0) {
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (ky == 0) {
            float vp[8] = {0.f}, oq[8] = {0.f};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { vp[j] += s_red_k[r][vx][j]; oq[j] += s_red_q[r][vx][j]; }
            }"""
new_w_st = """    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float tk = fmaf(yk[j], e_gcur, vpc[j]);
        float tq = fmaf(yq[j], e_gcur, oc[j]);
        tk += __shfl_xor_sync(0xffffffffu, tk, 16);
        tq += __shfl_xor_sync(0xffffffffu, tq, 16);
        if ((ky & 1) == 0) {
            s_red_k[warp_id][vx][j] = tk;
            s_red_q[warp_id][vx][j] = tq;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (ky == 0) {
            float vp[8] = {0.f}, oq[8] = {0.f};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { vp[j] += s_red_k[r][vx][j]; oq[j] += s_red_q[r][vx][j]; }
            }"""
assert patched.count(old_w_st) == 1
patched = patched.replace(old_w_st, new_w_st, 1)

# 2) gdn_mega_fp16_b1_kernel: two [4][16][8] buffers (same 4 KB total!) + shfl_xor(16) + drop 1 barrier
old_b1_decl = "__shared__ float s_red[KY][16][8];"
new_b1_decl = "__shared__ float s_red_k1[4][16][8], s_red_o1[4][16][8];"
assert patched.count(old_b1_decl) == 1
patched = patched.replace(old_b1_decl, new_b1_decl, 1)

old_b1_kv = """    #pragma unroll
    for (int j = 0; j < 8; ++j) s_red[ky][vx][j] = kv_part[j];
    __syncthreads();

    float kv_tot[8] = {0.f};
    #pragma unroll
    for (int r = 0; r < KY; ++r) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) kv_tot[j] += s_red[r][vx][j];
    }"""
new_b1_kv = """    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float tk = kv_part[j] + __shfl_xor_sync(0xffffffffu, kv_part[j], 16);
        if ((ky & 1) == 0) s_red_k1[warp_id][vx][j] = tk;
    }
    __syncthreads();

    float kv_tot[8] = {0.f};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) kv_tot[j] += s_red_k1[r][vx][j];
    }"""
assert patched.count(old_b1_kv) == 1
patched = patched.replace(old_b1_kv, new_b1_kv, 1)

old_b1_o = """    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_red[ky][vx][j] = o_part[j];
    __syncthreads();

    if (warp_id == 0) {
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (ky == 0) {
            float o_tot[8] = {0.f};
            #pragma unroll
            for (int r = 0; r < KY; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) o_tot[j] += s_red[r][vx][j];
            }"""
new_b1_o = """    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float to = o_part[j] + __shfl_xor_sync(0xffffffffu, o_part[j], 16);
        if ((ky & 1) == 0) s_red_o1[warp_id][vx][j] = to;
    }
    __syncthreads();

    if (warp_id == 0) {
        float vals[8] = {0.f};
        float ss = 0.0f;
        if (ky == 0) {
            float o_tot[8] = {0.f};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) o_tot[j] += s_red_o1[r][vx][j];
            }"""
assert patched.count(old_b1_o) == 1
patched = patched.replace(old_b1_o, new_b1_o, 1)

opt_cu.write_text(patched)
lib_orig = load_cuda([str(orig_cu)], name="bk_orig_v", extra_flags=("--ptxas-options=-v",), verbose=True)
lib_opt = load_cuda([str(opt_cu)], name="bk_warp25", extra_flags=("--ptxas-options=-v",), verbose=True)
for lb in (lib_orig, lib_opt):
    lb.gdn_mega_fp16_b1_launch.restype = ctypes.c_int
    lb.gdn_mega_win32_b64_launch.restype = ctypes.c_int

report = {}

def bench_b1(B):
    g = torch.Generator(device="cuda").manual_seed(11 + B)
    packed = torch.randn(B, 8192, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    cs0 = torch.randn(B, 6144, 4, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    cw = torch.randn(6144, 4, device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
    ba = torch.randn(B, 32, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    A_log = torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2 - 1.5
    dt_b = torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.3
    nw = torch.ones(128, device="cuda", dtype=torch.float32)
    s_init = torch.randn(B, 16, 128, 128, device="cuda", dtype=torch.float16, generator=g) * 0.1
    c_o, c_n = cs0.clone(), cs0.clone()
    s_o, s_n = s_init.clone(), s_init.clone()
    y_o = torch.empty(B, 2048, device="cuda", dtype=torch.bfloat16)
    y_n = torch.empty_like(y_o)
    assert lib_orig.gdn_mega_fp16_b1_launch(ptr(packed), ptr(c_o), ptr(cw), ptr(ba), ptr(A_log), ptr(dt_b), ptr(nw), ptr(s_o), ptr(y_o), B, 8192, 6144, ctypes.c_float(1e-6), stream()) == 0
    assert lib_opt.gdn_mega_fp16_b1_launch(ptr(packed), ptr(c_n), ptr(cw), ptr(ba), ptr(A_log), ptr(dt_b), ptr(nw), ptr(s_n), ptr(y_n), B, 8192, 6144, ctypes.c_float(1e-6), stream()) == 0
    torch.cuda.synchronize()
    dy = (y_o.float() - y_n.float()).abs().max().item()
    ds = (s_o.float() - s_n.float()).abs().max().item()
    assert dy <= 1e-2 and ds <= 1e-3, (B, dy, ds)
    t_o, t_n = [], []
    flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    for it in range(16):
        for mode in (("orig", "opt") if it % 2 else ("opt", "orig")):
            flush.zero_()
            lb = lib_orig if mode == "orig" else lib_opt
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            e0.record()
            lb.gdn_mega_fp16_b1_launch(ptr(packed), ptr(c_o if mode == "orig" else c_n), ptr(cw), ptr(ba), ptr(A_log), ptr(dt_b), ptr(nw), ptr(s_o if mode == "orig" else s_n), ptr(y_o if mode == "orig" else y_n), B, 8192, 6144, ctypes.c_float(1e-6), stream())
            e1.record()
            e1.synchronize()
            if it >= 4:
                (t_o if mode == "orig" else t_n).append(e0.elapsed_time(e1))
    report[f"mega_b{B}"] = {"orig_ms": t_o, "opt_ms": t_n, "orig_med": median(t_o), "opt_med": median(t_n), "dy": dy, "ds": ds}
    print(f"mega_b{B:2d}: orig={median(t_o):.4f} ms  opt={median(t_n):.4f} ms  sp={median(t_o)/median(t_n):.4f}x  dy={dy:.4f} ds={ds:.4f}", flush=True)

def bench_win32(B, w_step, use_q8):
    g = torch.Generator(device="cuda").manual_seed(22 + B + w_step)
    packed = torch.randn(B, 8192, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    cs0 = torch.randn(B, 6144, 4, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    cw = torch.randn(6144, 4, device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
    ba = torch.randn(B, 32, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    A_log = torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2 - 1.5
    dt_b = torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.3
    nw = torch.ones(128, device="cuda", dtype=torch.float32)
    s0 = torch.randn(B, 16, 128, 128, device="cuda", dtype=torch.float16, generator=g) * 0.1
    wk0 = torch.randn(B, 16, 32, 128, device="cuda", dtype=torch.float16, generator=g) * 0.1
    wu0 = torch.randn(B, 16, 32, 128, device="cuda", dtype=torch.float16, generator=g) * 0.1
    wg0 = -torch.rand(B, 16, 32, device="cuda", dtype=torch.float32, generator=g).cumsum(-1) * 0.1
    wp = torch.tensor([w_step], device="cuda", dtype=torch.int32)
    yq_o = torch.empty(B, 2048, device="cuda", dtype=torch.int8 if use_q8 else torch.bfloat16)
    yq_n = torch.empty_like(yq_o)
    ys_o = torch.empty(B, 16, device="cuda", dtype=torch.float32) if use_q8 else None
    ys_n = torch.empty_like(ys_o) if use_q8 else None
    c_o, c_n = cs0.clone(), cs0.clone()
    wk_o, wk_n = wk0.clone(), wk0.clone()
    wu_o, wu_n = wu0.clone(), wu0.clone()
    wg_o, wg_n = wg0.clone(), wg0.clone()
    null = ctypes.c_void_p(0)
    assert lib_orig.gdn_mega_win32_b64_launch(ptr(packed), ptr(c_o), ptr(cw), ptr(ba), ptr(A_log), ptr(dt_b), ptr(nw), ptr(s0), ptr(wk_o), ptr(wu_o), ptr(wg_o), ptr(wp), ptr(yq_o), ptr(ys_o) if use_q8 else null, B, 8192, 6144, ctypes.c_float(1e-6), stream()) == 0
    assert lib_opt.gdn_mega_win32_b64_launch(ptr(packed), ptr(c_n), ptr(cw), ptr(ba), ptr(A_log), ptr(dt_b), ptr(nw), ptr(s0), ptr(wk_n), ptr(wu_n), ptr(wg_n), ptr(wp), ptr(yq_n), ptr(ys_n) if use_q8 else null, B, 8192, 6144, ctypes.c_float(1e-6), stream()) == 0
    torch.cuda.synchronize()
    dy = (yq_o.float() - yq_n.float()).abs().max().item()
    du = (wu_o.float() - wu_n.float()).abs().max().item()
    assert du <= 1e-2 and dy <= (1.0 if use_q8 else 1e-2), (B, w_step, dy, du)
    t_o, t_n = [], []
    flush = torch.empty(48 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    for it in range(16):
        for mode in (("orig", "opt") if it % 2 else ("opt", "orig")):
            flush.zero_()
            lb = lib_orig if mode == "orig" else lib_opt
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            e0.record()
            lb.gdn_mega_win32_b64_launch(ptr(packed), ptr(c_o if mode == "orig" else c_n), ptr(cw), ptr(ba), ptr(A_log), ptr(dt_b), ptr(nw), ptr(s0), ptr(wk_o if mode == "orig" else wk_n), ptr(wu_o if mode == "orig" else wu_n), ptr(wg_o if mode == "orig" else wg_n), ptr(wp), ptr(yq_o if mode == "orig" else yq_n), (ptr(ys_o) if mode == "orig" else ptr(ys_n)) if use_q8 else null, B, 8192, 6144, ctypes.c_float(1e-6), stream())
            e1.record()
            e1.synchronize()
            if it >= 4:
                (t_o if mode == "orig" else t_n).append(e0.elapsed_time(e1))
    key = f"win32_b{B}_w{w_step}_{'q8' if use_q8 else 'bf16'}"
    report[key] = {"orig_ms": t_o, "opt_ms": t_n, "orig_med": median(t_o), "opt_med": median(t_n), "dy": dy, "du": du}
    print(f"{key:22s}: orig={median(t_o):.4f} ms  opt={median(t_n):.4f} ms  sp={median(t_o)/median(t_n):.4f}x  dy={dy:.4f} du={du:.4f}", flush=True)

bench_b1(1)
bench_b1(2)
bench_win32(32, 0, False)
bench_win32(32, 16, False)
bench_win32(32, 31, False)
bench_win32(64, 0, True)
bench_win32(64, 16, True)
bench_win32(64, 31, True)
Path("experiments/results/gdn_warp25.json").write_text(json.dumps(report, indent=2) + "\n")
