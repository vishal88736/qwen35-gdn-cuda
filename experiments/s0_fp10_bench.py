"""Verify and benchmark s0_fp10_win32.cu (FP10 E4M5 and FP12 E5M6) vs FP16 win32."""
import ctypes
from statistics import median
import torch
from gdnbench.cuda import load_cuda, ptr, stream

bk = load_cuda(["experiments/.build/compact21/backbone_kernels.cu"], name="bk_fpt")
sf = load_cuda(["experiments/s0_fp10_win32.cu"], name="sf_fpt")
for fn in ("gdn_mega_win32_b64_launch", "gdn_win32_flush_all18_launch"):
    getattr(bk, fn).restype = ctypes.c_int
for fn in (
    "pack_s0_fp10_launch", "pack_s0_fp12_launch",
    "gdn_mega_win32_b64_fp10_launch", "gdn_mega_win32_b64_fp12_launch",
    "gdn_win32_flush_all18_fp10_launch", "gdn_win32_flush_all18_fp12_launch",
):
    getattr(sf, fn).restype = ctypes.c_int

def deq_fpn(hi, lo, eb, fmt):
    if fmt == 10:
        lb = torch.stack([(lo >> (2 * b)) & 3 for b in range(4)], dim=-1).view(*hi.shape)
        c = (hi.int() << 2) | lb.int()
        s = (c & 0x200) << 6
        m = c & 0x1FF
        eo = eb.int().view(*hi.shape[:-2], 1, 1) << 5
        h16 = torch.where(m != 0, s | ((m + eo) << 5), torch.zeros_like(m)).to(torch.int16)
        return h16.view(torch.float16).float()
    lb = torch.stack([(lo >> (4 * b)) & 0xF for b in range(2)], dim=-1).view(*hi.shape)
    c = (hi.int() << 4) | lb.int()
    return (c << 4).to(torch.int16).view(torch.float16).float()

B, H, D, n_gdn = 32, 16, 128, 18
g = torch.Generator(device="cuda").manual_seed(42)
s0_fp16 = (torch.randn(B, H, D, D, device="cuda", dtype=torch.float16, generator=g) * 0.5).contiguous()
s0_fp16[0, 0, 0, 0] = 12.0  # heavy-tail outlier test!
packed = torch.randn(B, 8192, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
cs0 = torch.randn(B, 6144, 4, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
cw = torch.randn(6144, 4, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
ba = torch.randn(B, 32, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
A_log = torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2 - 1.0
dt = torch.randn(16, device="cuda", dtype=torch.float32, generator=g) * 0.2
nw = torch.ones(128, device="cuda", dtype=torch.float32)
wk0 = torch.randn(B, H, 32, D, device="cuda", dtype=torch.float16, generator=g) * 0.1
wu0 = torch.randn(B, H, 32, D, device="cuda", dtype=torch.float16, generator=g) * 0.1
wg0 = -torch.linspace(0.5, 0.01, 32, device="cuda").view(1, 1, 32).expand(B, H, 32).contiguous()

for fmt, lo_w in ((10, 32), (12, 64)):
    hi = torch.empty(B, H, D, D, device="cuda", dtype=torch.uint8)
    lo = torch.empty(B, H, D, lo_w, device="cuda", dtype=torch.uint8)
    eb = torch.empty(B, H, device="cuda", dtype=torch.uint8)
    assert getattr(sf, f"pack_s0_fp{fmt}_launch")(ptr(s0_fp16), ptr(hi), ptr(lo), ptr(eb), B * H, stream()) == 0
    got = deq_fpn(hi, lo, eb, fmt)
    rel = ((got - s0_fp16.float()).norm() / s0_fp16.float().norm()).item()
    print(f"pack fp{fmt}: rel_l2={rel:.6f}  max_diff={(got-s0_fp16.float()).abs().max().item():.6f}  outlier={got[0,0,0,0].item():.4f}", flush=True)
    assert rel < 0.02

    for w_val in (0, 16, 31):
        wpos = torch.tensor([w_val], device="cuda", dtype=torch.int32)
        cs_r, wk_r, wu_r, wg_r = cs0.clone(), wk0.clone(), wu0.clone(), wg0.clone()
        cs_q, wk_q, wu_q, wg_q = cs0.clone(), wk0.clone(), wu0.clone(), wg0.clone()
        out_r = torch.empty(B, 2048, device="cuda", dtype=torch.bfloat16)
        out_q = torch.empty(B, 2048, device="cuda", dtype=torch.bfloat16)
        assert bk.gdn_mega_win32_b64_launch(ptr(packed), ptr(cs_r), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw), ptr(s0_fp16), ptr(wk_r), ptr(wu_r), ptr(wg_r), ptr(wpos), ptr(out_r), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), stream()) == 0
        assert getattr(sf, f"gdn_mega_win32_b64_fp{fmt}_launch")(ptr(packed), ptr(cs_q), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw), ptr(hi), ptr(lo), ptr(eb), ptr(wk_q), ptr(wu_q), ptr(wg_q), ptr(wpos), ptr(out_q), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), stream()) == 0
        r = ((out_q.float() - out_r.float()).norm() / out_r.float().norm()).item()
        print(f"  mega fp{fmt} w={w_val:2d}: out_rel_l2={r:.6f}", flush=True)
        assert r < 0.02

    s_f_r = s0_fp16.clone()
    hi_f, lo_f, eb_f = hi.clone(), lo.clone(), eb.clone()
    wpos = torch.tensor([31], device="cuda", dtype=torch.int32)
    assert bk.gdn_win32_flush_all18_launch(ptr(s_f_r), ptr(wk0), ptr(wu0), ptr(wg0), ptr(wpos), B, 1, stream()) == 0
    assert getattr(sf, f"gdn_win32_flush_all18_fp{fmt}_launch")(ptr(hi_f), ptr(lo_f), ptr(eb_f), ptr(wk0), ptr(wu0), ptr(wg0), ptr(wpos), B, 1, stream()) == 0
    rf = ((deq_fpn(hi_f, lo_f, eb_f, fmt) - s_f_r.float()).norm() / s_f_r.float().norm()).item()
    print(f"  flush fp{fmt}: rel_l2={rf:.6f}", flush=True)
    assert rf < 0.02

# 18-layer B=32 timing benchmark
s0_all = (torch.randn(n_gdn, B, H, D, D, device="cuda", dtype=torch.float16, generator=g) * 0.5).contiguous()
hi10 = torch.empty(n_gdn, B, H, D, D, device="cuda", dtype=torch.uint8)
lo10 = torch.empty(n_gdn, B, H, D, 32, device="cuda", dtype=torch.uint8)
eb10 = torch.empty(n_gdn, B, H, device="cuda", dtype=torch.uint8)
hi12 = torch.empty(n_gdn, B, H, D, D, device="cuda", dtype=torch.uint8)
lo12 = torch.empty(n_gdn, B, H, D, 64, device="cuda", dtype=torch.uint8)
eb12 = torch.empty(n_gdn, B, H, device="cuda", dtype=torch.uint8)
sf.pack_s0_fp10_launch(ptr(s0_all), ptr(hi10), ptr(lo10), ptr(eb10), n_gdn * B * H, stream())
sf.pack_s0_fp12_launch(ptr(s0_all), ptr(hi12), ptr(lo12), ptr(eb12), n_gdn * B * H, stream())
wk_a = wk0.unsqueeze(0).expand(n_gdn, -1, -1, -1, -1).contiguous()
wu_a = wu0.unsqueeze(0).expand(n_gdn, -1, -1, -1, -1).contiguous()
wg_a = wg0.unsqueeze(0).expand(n_gdn, -1, -1, -1).contiguous()
out_q = torch.empty(B, 2048, device="cuda", dtype=torch.bfloat16)

for w_val in (0, 16, 31):
    wpos = torch.tensor([w_val], device="cuda", dtype=torch.int32)
    ts = {}
    for nm, fn in (
        ("fp16", lambda: [bk.gdn_mega_win32_b64_launch(ptr(packed), ptr(cs0), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw), ptr(s0_all[l]), ptr(wk_a[l]), ptr(wu_a[l]), ptr(wg_a[l]), ptr(wpos), ptr(out_q), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), stream()) for l in range(n_gdn)]),
        ("fp12", lambda: [sf.gdn_mega_win32_b64_fp12_launch(ptr(packed), ptr(cs0), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw), ptr(hi12[l]), ptr(lo12[l]), ptr(eb12[l]), ptr(wk_a[l]), ptr(wu_a[l]), ptr(wg_a[l]), ptr(wpos), ptr(out_q), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), stream()) for l in range(n_gdn)]),
        ("fp10", lambda: [sf.gdn_mega_win32_b64_fp10_launch(ptr(packed), ptr(cs0), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw), ptr(hi10[l]), ptr(lo10[l]), ptr(eb10[l]), ptr(wk_a[l]), ptr(wu_a[l]), ptr(wg_a[l]), ptr(wpos), ptr(out_q), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), stream()) for l in range(n_gdn)]),
    ):
        arr = []
        for it in range(10):
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            e0.record(); fn(); e1.record(); e1.synchronize()
            if it >= 2: arr.append(e0.elapsed_time(e1))
        ts[nm] = median(arr)
    print(f"18L B=32 w={w_val:2d}: fp16={ts['fp16']:.3f}ms  fp12={ts['fp12']:.3f}ms (save {ts['fp16']-ts['fp12']:.3f}, *32={32*(ts['fp16']-ts['fp12']):.1f}ms)  fp10={ts['fp10']:.3f}ms (save {ts['fp16']-ts['fp10']:.3f}, *32={32*(ts['fp16']-ts['fp10']):.1f}ms)", flush=True)
