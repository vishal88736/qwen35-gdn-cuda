"""Verify and benchmark s0_win32_q.cu (INT9/INT10 g64_k) vs FP16 gdn_mega_win32_b64 + flush."""
import ctypes
from statistics import median
import torch
from gdnbench.cuda import load_cuda, ptr, stream

bk = load_cuda(["experiments/.build/compact21/backbone_kernels.cu"], name="bk_s0t")
sq = load_cuda(["experiments/s0_win32_q.cu"], name="sq_s0t")
for fn in ("gdn_mega_win32_b64_launch", "gdn_win32_flush_all18_launch"):
    getattr(bk, fn).restype = ctypes.c_int
for fn in (
    "pack_s0_i9_g64_launch", "pack_s0_i10_g64_launch",
    "gdn_mega_win32_b64_i9_launch", "gdn_mega_win32_b64_i10_launch",
    "gdn_win32_flush_all18_i9_launch", "gdn_win32_flush_all18_i10_launch",
):
    getattr(sq, fn).restype = ctypes.c_int

def deq_py(lo, hi, sc, bits):
    qmax = (1 << (bits - 1)) - 1
    if bits == 9:
        hb = torch.stack([(hi >> b) & 1 for b in range(8)], dim=-1).view(*lo.shape)
    else:
        hb = torch.stack([(hi >> (2 * b)) & 3 for b in range(4)], dim=-1).view(*lo.shape)
    q = (lo.int() | (hb.int() << 8)) - qmax
    return (q.float().view(*lo.shape[:-2], 2, 64, 128) * sc.float().unsqueeze(-2)).view(*lo.shape)

def ref_q(s, bits):
    qmax = (1 << (bits - 1)) - 1
    xg = s.float().view(*s.shape[:-2], 2, 64, 128)
    sc = (xg.abs().amax(dim=-2, keepdim=True).clamp_min(1e-12) / qmax).half().float().clamp_min(1e-30)
    return ((xg / sc).round().clamp(-qmax, qmax) * sc).view(s.shape)

B, H, D, n_gdn = 32, 16, 128, 18
g = torch.Generator(device="cuda").manual_seed(42)
s0_fp16 = (torch.randn(B, H, D, D, device="cuda", dtype=torch.float16, generator=g) * 1.5).contiguous()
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

for bits, hi_w in ((9, 16), (10, 32)):
    lo = torch.empty(B, H, D, D, device="cuda", dtype=torch.uint8)
    hi = torch.empty(B, H, D, hi_w, device="cuda", dtype=torch.uint8)
    sc = torch.empty(B, H, 2, D, device="cuda", dtype=torch.float16)
    pack_fn = getattr(sq, f"pack_s0_i{bits}_g64_launch")
    assert pack_fn(ptr(s0_fp16), ptr(lo), ptr(hi), ptr(sc), B * H, stream()) == 0
    got = deq_py(lo, hi, sc, bits)
    exp = ref_q(s0_fp16, bits)
    print(f"pack i{bits}: max_diff={(got-exp).abs().max().item():.6f}  rel_l2={((got-exp).norm()/exp.norm()).item():.6f}", flush=True)
    assert ((got - exp).norm() / exp.norm()).item() < 1e-4

    # Verify decode mega-kernel parity at w=0, w=16, w=31
    for w_val in (0, 16, 31):
        wpos = torch.tensor([w_val], device="cuda", dtype=torch.int32)
        cs_r, wk_r, wu_r, wg_r = cs0.clone(), wk0.clone(), wu0.clone(), wg0.clone()
        cs_q, wk_q, wu_q, wg_q = cs0.clone(), wk0.clone(), wu0.clone(), wg0.clone()
        out_r = torch.empty(B, 2048, device="cuda", dtype=torch.bfloat16)
        out_q = torch.empty(B, 2048, device="cuda", dtype=torch.bfloat16)
        assert bk.gdn_mega_win32_b64_launch(
            ptr(packed), ptr(cs_r), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw),
            ptr(s0_fp16), ptr(wk_r), ptr(wu_r), ptr(wg_r), ptr(wpos), ptr(out_r), ctypes.c_void_p(0),
            B, 8192, 6144, ctypes.c_float(1e-6), stream(),
        ) == 0
        mega_fn = getattr(sq, f"gdn_mega_win32_b64_i{bits}_launch")
        assert mega_fn(
            ptr(packed), ptr(cs_q), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw),
            ptr(lo), ptr(hi), ptr(sc), ptr(wk_q), ptr(wu_q), ptr(wg_q), ptr(wpos), ptr(out_q), ctypes.c_void_p(0),
            B, 8192, 6144, ctypes.c_float(1e-6), stream(),
        ) == 0
        rel = ((out_q.float() - out_r.float()).norm() / out_r.float().norm()).item()
        print(f"  mega i{bits} w={w_val:2d}: out_rel_l2={rel:.6f}", flush=True)
        assert rel < 0.01

    # Verify flush parity (at w=31)
    s_f_r = s0_fp16.clone()
    lo_f, hi_f, sc_f = lo.clone(), hi.clone(), sc.clone()
    wpos = torch.tensor([31], device="cuda", dtype=torch.int32)
    assert bk.gdn_win32_flush_all18_launch(ptr(s_f_r), ptr(wk0), ptr(wu0), ptr(wg0), ptr(wpos), B, 1, stream()) == 0
    fl_fn = getattr(sq, f"gdn_win32_flush_all18_i{bits}_launch")
    assert fl_fn(ptr(lo_f), ptr(hi_f), ptr(sc_f), ptr(wk0), ptr(wu0), ptr(wg0), ptr(wpos), B, 1, stream()) == 0
    got_f = deq_py(lo_f, hi_f, sc_f, bits)
    rel_f = ((got_f - s_f_r.float()).norm() / s_f_r.float().norm()).item()
    print(f"  flush i{bits}: rel_l2={rel_f:.6f}", flush=True)
    assert rel_f < 0.01

# Isolated benchmark across 18 layers (cold L2 via distinct layers!)
s0_all = (torch.randn(n_gdn, B, H, D, D, device="cuda", dtype=torch.float16, generator=g) * 1.0).contiguous()
lo9 = torch.empty(n_gdn, B, H, D, D, device="cuda", dtype=torch.uint8)
hi9 = torch.empty(n_gdn, B, H, D, 16, device="cuda", dtype=torch.uint8)
sc9 = torch.empty(n_gdn, B, H, 2, D, device="cuda", dtype=torch.float16)
lo10 = torch.empty(n_gdn, B, H, D, D, device="cuda", dtype=torch.uint8)
hi10 = torch.empty(n_gdn, B, H, D, 32, device="cuda", dtype=torch.uint8)
sc10 = torch.empty(n_gdn, B, H, 2, D, device="cuda", dtype=torch.float16)
sq.pack_s0_i9_g64_launch(ptr(s0_all), ptr(lo9), ptr(hi9), ptr(sc9), n_gdn * B * H, stream())
sq.pack_s0_i10_g64_launch(ptr(s0_all), ptr(lo10), ptr(hi10), ptr(sc10), n_gdn * B * H, stream())
wk_a = wk0.unsqueeze(0).expand(n_gdn, -1, -1, -1, -1).contiguous()
wu_a = wu0.unsqueeze(0).expand(n_gdn, -1, -1, -1, -1).contiguous()
wg_a = wg0.unsqueeze(0).expand(n_gdn, -1, -1, -1).contiguous()
out_q = torch.empty(B, 2048, device="cuda", dtype=torch.bfloat16)

for w_val in (0, 16, 31):
    wpos = torch.tensor([w_val], device="cuda", dtype=torch.int32)
    def run_fp16():
        for l in range(n_gdn):
            bk.gdn_mega_win32_b64_launch(ptr(packed), ptr(cs0), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw), ptr(s0_all[l]), ptr(wk_a[l]), ptr(wu_a[l]), ptr(wg_a[l]), ptr(wpos), ptr(out_q), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), stream())
    def run_i10():
        for l in range(n_gdn):
            sq.gdn_mega_win32_b64_i10_launch(ptr(packed), ptr(cs0), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw), ptr(lo10[l]), ptr(hi10[l]), ptr(sc10[l]), ptr(wk_a[l]), ptr(wu_a[l]), ptr(wg_a[l]), ptr(wpos), ptr(out_q), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), stream())
    def run_i9():
        for l in range(n_gdn):
            sq.gdn_mega_win32_b64_i9_launch(ptr(packed), ptr(cs0), ptr(cw), ptr(ba), ptr(A_log), ptr(dt), ptr(nw), ptr(lo9[l]), ptr(hi9[l]), ptr(sc9[l]), ptr(wk_a[l]), ptr(wu_a[l]), ptr(wg_a[l]), ptr(wpos), ptr(out_q), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), stream())
    ts = {}
    for nm, fn in (("fp16", run_fp16), ("i10", run_i10), ("i9", run_i9)):
        arr = []
        for it in range(10):
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            e0.record(); fn(); e1.record(); e1.synchronize()
            if it >= 2: arr.append(e0.elapsed_time(e1))
        ts[nm] = median(arr)
    print(f"18L B=32 w={w_val:2d}: fp16={ts['fp16']:.3f}ms  i10={ts['i10']:.3f}ms (save {ts['fp16']-ts['i10']:.3f}, *32={32*(ts['fp16']-ts['i10']):.1f}ms)  i9={ts['i9']:.3f}ms (save {ts['fp16']-ts['i9']:.3f}, *32={32*(ts['fp16']-ts['i9']):.1f}ms)", flush=True)
