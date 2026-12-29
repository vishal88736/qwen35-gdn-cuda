"""Unit parity (incl. odd shapes), long-context, >32-step & odd-shape E2E parity for Stage 36."""
import ctypes
import gc
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import baseline_slots, load_dims, load_submission
from gdnbench.backbone import SlotBackbone
from gdnbench.cuda import ptr, stream
from gdnbench.e2e_bench import _compare
from gdnbench.weights import load_weights

BUILD_ROOT = Path("experiments/.build/s36")
OUT_UNIT = Path("experiments/results/stage36/unit_parity_4050.json")
OUT_LONG = Path("experiments/results/stage36/long_odd_4050.json")
OUT_UNIT.parent.mkdir(parents=True, exist_ok=True)


def unload(sub_dir: Path):
    r = sub_dir.resolve()
    for k, mod in list(sys.modules.items()):
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(r):
            del sys.modules[k]


@torch.no_grad()
def unit_parity():
    print("=== Stage 36 unit parity (incl. odd shapes) ===", flush=True)
    res = {"b1_stream": {}, "no_h3584": {}}
    # Load s34_ref and s36_b1_stream libs directly via dummy weights check? Better: load_submission & unload
    dims = load_dims()
    weights = load_weights()

    m_ref = load_submission(str(BUILD_ROOT / "s34_ref")).backbone(dict(weights), dims)
    bb_ref = sys.modules[m_ref.__class__.__module__]
    bk_r, w6_r, w4_r = bb_ref._bk_lib, bb_ref._w6b_lib, bb_ref._w4_lib
    unload(BUILD_ROOT / "s34_ref")

    m_b1 = load_submission(str(BUILD_ROOT / "s36_b1_stream")).backbone(dict(weights), dims)
    bb_b1 = sys.modules[m_b1.__class__.__module__]
    bk_b1, w6_b1, w4_b1 = bb_b1._bk_lib, bb_b1._w6b_lib, bb_b1._w4_lib
    assert bk_r is not bk_b1 and w6_r is not w6_b1 and w4_r is not w4_b1, "Module isolation failed!"
    unload(BUILD_ROOT / "s36_b1_stream")

    s = stream()
    g = torch.Generator(device="cuda").manual_seed(36500)
    # Test aligned & odd N for w8g128_gemm_a16 (B=1)
    for N, K in [(7168, 1024), (1024, 3584), (1024, 2048), (5120, 1024), (1025, 1024), (1023, 2048), (19, 3584), (1, 1024)]:
        x = torch.randn((1, K), device="cuda", dtype=torch.bfloat16, generator=g)
        wq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8, generator=g)
        wsc = torch.rand((N, K // 128), device="cuda", dtype=torch.float32, generator=g) * 0.02
        or_ = torch.empty((1, N), device="cuda", dtype=torch.bfloat16)
        oc_ = torch.empty((1, N), device="cuda", dtype=torch.bfloat16)
        bk_r.w8g128_gemm_a16_launch(ptr(x), ptr(wq), ptr(wsc), ptr(or_), 1, N, K, s)
        bk_b1.w8g128_gemm_a16_launch(ptr(x), ptr(wq), ptr(wsc), ptr(oc_), 1, N, K, s)
        torch.cuda.synchronize()
        diff = (or_.float() - oc_.float()).abs().max().item()
        res["b1_stream"][f"w8_{N}x{K}"] = dict(max_abs=diff, bitwise=bool(torch.equal(or_, oc_)))
        assert diff <= 1e-2, f"w8 {N}x{K} diff={diff}"
        print(f"  w8 {N:4d}x{K}: max_abs={diff:.6f} bitwise={torch.equal(or_, oc_)}", flush=True)

    # w6_down_g64 & w4_lm
    x35 = torch.randn((1, 3584), device="cuda", dtype=torch.bfloat16, generator=g)
    dl, dh, ds = m_ref.layers[8]["dn6"]
    or6, oc6 = torch.empty((1, 1024), device="cuda", dtype=torch.bfloat16), torch.empty((1, 1024), device="cuda", dtype=torch.bfloat16)
    w6_r.w6_down_g64_launch(ptr(x35), ptr(dl), ptr(dh), ptr(ds), ptr(or6), s)
    w6_b1.w6_down_g64_launch(ptr(x35), ptr(dl), ptr(dh), ptr(ds), ptr(oc6), s)
    torch.cuda.synchronize()
    assert torch.equal(or6, oc6), "w6_down mismatch!"
    res["b1_stream"]["w6_down_1024x3584"] = dict(max_abs=0.0, bitwise=True)
    print("  w6_down 1024x3584: bitwise=True", flush=True)

    x1 = torch.randn((1, 1024), device="cuda", dtype=torch.bfloat16, generator=g)
    olm_r = torch.empty((1, dims.vocab), device="cuda", dtype=torch.bfloat16)
    olm_c = torch.empty((1, dims.vocab), device="cuda", dtype=torch.bfloat16)
    w4_r.w4g64_lm_gemv_launch(ptr(x1), ptr(m_ref.lm4), ptr(m_ref.sc4), ptr(olm_r), 1, dims.vocab, s)
    w4_b1.w4g64_lm_gemv_launch(ptr(x1), ptr(m_b1.lm4), ptr(m_b1.sc4), ptr(olm_c), 1, dims.vocab, s)
    torch.cuda.synchronize()
    assert torch.equal(olm_r, olm_c), "w4_lm mismatch!"
    res["b1_stream"]["w4_lm_248320x1024"] = dict(max_abs=0.0, bitwise=True)
    print("  w4_lm 248320x1024: bitwise=True", flush=True)

    # w8g128_qkvz_ba_a16 (B=1)
    oq_r, ob_r = torch.empty((1, 8192), device="cuda", dtype=torch.bfloat16), torch.empty((1, 32), device="cuda", dtype=torch.bfloat16)
    oq_c, ob_c = torch.empty((1, 8192), device="cuda", dtype=torch.bfloat16), torch.empty((1, 32), device="cuda", dtype=torch.bfloat16)
    L0 = m_ref.layers[0]
    bk_r.w8g128_qkvz_ba_a16_launch(ptr(x1), ptr(L0["w_qkvz_q"]), ptr(L0["w_qkvz_sc"]), ptr(L0["w_ba"]), ptr(oq_r), ptr(ob_r), 1, s)
    bk_b1.w8g128_qkvz_ba_a16_launch(ptr(x1), ptr(L0["w_qkvz_q"]), ptr(L0["w_qkvz_sc"]), ptr(L0["w_ba"]), ptr(oq_c), ptr(ob_c), 1, s)
    torch.cuda.synchronize()
    assert torch.equal(oq_r, oq_c) and torch.equal(ob_r, ob_c), "w8_qkvz_ba mismatch!"
    res["b1_stream"]["w8_qkvz_ba_8192x1024"] = dict(max_abs=0.0, bitwise=True)
    print("  w8_qkvz_ba 8192x1024: bitwise=True", flush=True)

    # w8a8_ag128_brow_gemm incl odd M, N
    del m_ref, m_b1
    gc.collect(); torch.cuda.empty_cache()
    m_nh = load_submission(str(BUILD_ROOT / "s36_no_h3584")).backbone(dict(weights), dims)
    bb_nh = sys.modules[m_nh.__class__.__module__]
    ag_fn = bb_nh.w8a8_ag128_brow_gemm
    unload(BUILD_ROOT / "s36_no_h3584")
    for M, N, K in [(4096, 1024, 3584), (4099, 1024, 3584), (2051, 1024, 3584), (1025, 1024, 3584), (259, 1025, 2048), (137, 1024, 3584), (37, 1024, 2048)]:
        aq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8, generator=g)
        asc = torch.rand((M, K // 128), device="cuda", dtype=torch.float32, generator=g) * 0.05 + 1e-4
        bq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8, generator=g)
        bsc = torch.rand((N,), device="cuda", dtype=torch.float32, generator=g) * 0.05 + 1e-4
        h0 = torch.randn((M, N), device="cuda", dtype=torch.bfloat16, generator=g)
        out = h0.clone()
        ag_fn(aq, asc, bq, bsc, out, add_res=True)
        torch.cuda.synchronize()
        ref = (aq.float().view(M, K // 128, 128) * asc.unsqueeze(-1)).view(M, K) @ (bq.float() * bsc.unsqueeze(-1)).t()
        got = (out - h0).float()
        rel = ((got - ref).norm() / ref.norm()).item()
        res["no_h3584"][f"{M}x{N}x{K}"] = dict(rel_l2_vs_fp32=round(rel, 6), finite=bool(torch.isfinite(out).all()))
        assert rel < 0.01 and torch.isfinite(out).all()
        print(f"  ag128_brow {M:4d}x{N:4d}x{K}: rel_l2_vs_fp32={rel:.6f}", flush=True)

    del m_nh, weights
    gc.collect(); torch.cuda.empty_cache()
    OUT_UNIT.write_text(json.dumps(res, indent=2))
    print(f"[done] saved {OUT_UNIT}", flush=True)


@torch.no_grad()
def long_odd(cands):
    print("\n=== Stage 36 long-context, >32-step & odd-shape parity ===", flush=True)
    dims = load_dims()
    weights = load_weights()
    tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    seq = (tokens * ((4200 // len(tokens)) + 1))[:4128]
    scenarios = [
        ("1x1024+8", torch.tensor([seq[:1024]], device="cuda"), torch.tensor([seq[1024:1032]], device="cuda")),
        ("1x4096+8", torch.tensor([seq[:4096]], device="cuda"), torch.tensor([seq[4096:4104]], device="cuda")),
        ("32x64+36", torch.tensor([seq[i * 64:(i + 1) * 64] for i in range(32)], device="cuda"),
         torch.tensor([seq[(i + 1) * 64:(i + 1) * 64 + 36] for i in range(32)], device="cuda")),
    ]
    odd_shapes = [(1, 137), (3, 513), (2, 1025), (1, 2051)]

    ref_bb = SlotBackbone(weights, dims, baseline_slots())
    refs = {}
    for nm, p, c in scenarios:
        y = ref_bb.prefill(p, p.shape[1] + c.shape[1])
        buf = [y.cpu()]
        for j in range(c.shape[1]):
            buf.append(ref_bb.decode(c[:, j]).cpu())
        refs[nm] = buf
        ref_bb.cache = None
    del ref_bb
    gc.collect(); torch.cuda.empty_cache()

    out = {}
    for cand in cands:
        sd = BUILD_ROOT / cand
        m = load_submission(str(sd)).backbone(dict(weights), dims)
        row = {}
        for nm, p, c in scenarios:
            m._release_workspace()
            y = m.prefill(p, p.shape[1] + c.shape[1])
            n = e = 0
            kls = 0.0
            for j in range(len(refs[nm])):
                if j > 0:
                    y = m.decode(c[:, j - 1])
                ok, _, kl, fin = _compare(refs[nm][j].cuda(), y, dims.vocab)
                assert fin, f"non-finite {cand} {nm} j={j}"
                n += len(ok)
                e += int((~ok).sum())
                kls += float(kl.sum())
            row[nm] = dict(n=n, misses=e, top1=round(1.0 - e / n, 6), kl=round(kls / n, 6))
        for B, T in odd_shapes:
            m._release_workspace()
            p_odd = torch.tensor([seq[:T]] * B, device="cuda")
            y = m.prefill(p_odd, T + 2)
            assert y.shape == (B, dims.vocab) and torch.isfinite(y).all()
            y2 = m.decode(torch.tensor([seq[T]] * B, device="cuda"))
            assert y2.shape == (B, dims.vocab) and torch.isfinite(y2).all()
        row["odd_shapes_checked"] = [f"{b}x{t}" for b, t in odd_shapes]
        row["odd_shapes_ok"] = True
        out[cand] = row
        print(
            f"[long/odd] {cand:16s} "
            + " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.6f})" for k, v in row.items() if isinstance(v, dict))
            + " odd=OK",
            flush=True,
        )
        m._release_workspace()
        del m
        unload(sd)
        gc.collect(); torch.cuda.empty_cache()

    OUT_LONG.write_text(json.dumps(out, indent=2))
    print(f"[done] saved {OUT_LONG}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "long":
        long_odd(sys.argv[2:] or ["s34_ref", "s36_b1_stream", "s36_no_h3584", "s36_win16", "s36_comb"])
    else:
        unit_parity()
        long_odd(["s34_ref", "s36_b1_stream", "s36_no_h3584", "s36_win16", "s36_comb"])
