"""Fast local preflight: fp16_mma flush parity & timing vs fp16_orig/fp12_mma + paired 32x256x32 & 1x4096x0 check."""
import ctypes
import gc
import json
import sys
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import load_dims, load_submission
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.weights import load_weights

CAND = Path("experiments/.build/s32/s33_fla16_e8_fp16")


def test_fp16_mma():
    bk = load_cuda([str(CAND / "backbone_kernels.cu")], name="s33_chk_bk")
    f16m = load_cuda([str(CAND / "fp16_mma_win32_s33.cu")], name="s33_chk_f16m")
    sf = load_cuda([str(CAND / "s0_fp10_win32.cu")], name="s33_chk_sf")
    for lib, fn in [
        (bk, "gdn_win32_flush_all18_launch"),
        (f16m, "gdn_win32_flush_all18_fp16_mma_launch"),
        (sf, "pack_s0_fp12_launch"),
        (sf, "gdn_win32_flush_all18_fp12_launch"),
    ]:
        getattr(lib, fn).restype = ctypes.c_int

    n_gdn, B, H, D = 18, 32, 16, 128
    g = torch.Generator(device="cuda").manual_seed(3301)
    s0_ref = torch.randn((n_gdn, B, H, D, D), device="cuda", dtype=torch.float16, generator=g) * 0.1
    wk = torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16, generator=g) * 0.1
    wu = torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16, generator=g) * 0.1
    wg = -torch.rand((n_gdn, B, H, 32), device="cuda", dtype=torch.float32, generator=g).cumsum(-1) * 0.05
    wp = torch.tensor([31], device="cuda", dtype=torch.int32)

    s_orig = s0_ref.clone()
    s_mma = s0_ref.clone()
    assert bk.gdn_win32_flush_all18_launch(ptr(s_orig), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()) == 0
    assert f16m.gdn_win32_flush_all18_fp16_mma_launch(ptr(s_mma), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()) == 0
    torch.cuda.synchronize()
    rel = ((s_mma.float() - s_orig.float()).norm() / s_orig.float().norm()).item()
    mx = (s_mma.float() - s_orig.float()).abs().max().item()
    print(f"[fp16_mma parity] rel_l2={rel:.6f} max_abs={mx:.6f} finite={bool(torch.isfinite(s_mma).all())}", flush=True)
    assert torch.isfinite(s_mma).all() and rel < 1e-3

    hi = torch.empty((n_gdn, B, H, D, D), device="cuda", dtype=torch.uint8)
    lo = torch.empty((n_gdn, B, H, D, 64), device="cuda", dtype=torch.uint8)
    eb = torch.empty((n_gdn, B, H), device="cuda", dtype=torch.uint8)
    sf.pack_s0_fp12_launch(ptr(s0_ref), ptr(hi), ptr(lo), ptr(eb), n_gdn * B * H, stream())

    def time_fn(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(15):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        return median(ts)

    t_orig = time_fn(lambda: bk.gdn_win32_flush_all18_launch(ptr(s_orig), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()))
    t_fp12 = time_fn(lambda: sf.gdn_win32_flush_all18_fp12_launch(ptr(hi), ptr(lo), ptr(eb), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()))
    t_mma = time_fn(lambda: f16m.gdn_win32_flush_all18_fp16_mma_launch(ptr(s_mma), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()))
    print(f"[flush 18L B=32 RTX4050] fp16_orig={t_orig:.3f} ms | fp12_mma={t_fp12:.3f} ms | fp16_mma={t_mma:.3f} ms", flush=True)
    return {"rel_l2": rel, "max_abs": mx, "fp16_orig_ms": t_orig, "fp12_mma_ms": t_fp12, "fp16_mma_ms": t_mma}


def unload(sub_dir: Path):
    r = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(r):
            del sys.modules[k]


@torch.no_grad()
def pair_quick(tag_a, tag_b, shapes):
    dims = load_dims()
    weights = load_weights()
    da = Path("experiments/.build/s32") / tag_a
    db = Path("experiments/.build/s32") / tag_b
    ma = load_submission(str(da)).backbone({k: v.clone() for k, v in weights.items()}, dims)
    unload(da)
    mb = load_submission(str(db)).backbone({k: v.clone() for k, v in weights.items()}, dims)
    unload(db)
    del weights
    out = {}
    for lbl, B, T, steps in shapes:
        ta, tb = [], []
        for it in range(5):
            g = torch.Generator(device="cuda").manual_seed(99 + B + T + it)
            p = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
            ids = torch.randint(1000, 150000, (steps, B), device="cuda", generator=g).unbind() if steps else ()
            for who in (("a", "b") if it % 2 == 0 else ("b", "a")):
                m = ma if who == "a" else mb
                m._release_workspace()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                if steps == 0:
                    torch.cuda.synchronize()
                    e0.record()
                    o = m.prefill(p, T)
                    e1.record()
                    e1.synchronize()
                else:
                    m.prefill(p, T + steps)
                    m.decode(ids[0])
                    m.decode(ids[1])
                    m.prefill(p, T + steps)
                    torch.cuda.synchronize()
                    e0.record()
                    for tok in ids:
                        o = m.decode(tok)
                    e1.record()
                    e1.synchronize()
                assert torch.isfinite(o).all()
                if it >= 1:
                    (ta if who == "a" else tb).append(e0.elapsed_time(e1))
                m._release_workspace()
        ma_m, mb_m = median(ta), median(tb)
        out[lbl] = dict(a=ma_m, b=mb_m, sp=ma_m / mb_m, wins=sum(b < a for a, b in zip(ta, tb)))
        print(f"[pair {tag_a} -> {tag_b}] {lbl:12s} {ma_m:.3f} -> {mb_m:.3f} ms  sp={ma_m/mb_m:.4f}x  wins={out[lbl]['wins']}/4", flush=True)
    del ma, mb
    gc.collect()
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    res = {"flush": test_fp16_mma()}
    if "--pair" in sys.argv:
        res["pair_e8"] = pair_quick("s32_cand_e8_nt", "s33_fla16_e8_fp16", [("32x256x32", 32, 256, 32), ("1x4096x32", 1, 4096, 32)])
    Path("experiments/results/stage33/local_preflight.json").write_text(json.dumps(res, indent=2))
