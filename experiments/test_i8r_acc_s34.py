"""Test accuracy of prefill-only per-row INT8 (H_128 vs H_1024/H_2048) + no_sage vs W8g128.

Uses frozen ref0..25.pt in experiments/.build/s32/. Keep decode strictly W8g128!
"""
import json
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path("experiments/.build/s32")
CAND = ROOT / "s32_cand_e8_nt"
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(CAND))

from gdnbench import load_dims, load_submission
from gdnbench.e2e_bench import _compare, load_test_set, make_test_set
from gdnbench.weights import load_weights


def make_h(n, device):
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    k = 1
    while k < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        k *= 2
    return (h * (n ** -0.5)).contiguous()


def iter_cases():
    tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    for i, (p, c) in enumerate(load_test_set()):
        yield i, "dev", p, c[:, :-1], True
    idx = len(load_test_set())
    def emit(name, batches):
        nonlocal idx
        for bc in batches:
            yield idx, name, torch.tensor(bc["prompt"], device="cuda"), torch.tensor(bc["continuation"], device="cuda"), False
            idx += 1
    yield from emit("b1_stress", make_test_set([tokens], [(1, t, 256) for t in (64, 192, 384, 512)], seed=4201)["batches"])
    yield from emit("b1_stress_2", json.loads(Path("experiments/heldout32.json").read_text())["batches"])
    for seed in (810, 1234, 2025, 31415):
        yield from emit(f"s32_{seed}", make_test_set([tokens], [(32, 256, 96)], seed=seed)["batches"])


def run_mode(mode: str, weights, dims, cases):
    """Simulate exact prefill-only per-row INT8 via H_blk rotation while decode stays W8g128."""
    # Modes:
    #   "ref": unmodified s32_cand_e8_nt
    #   "no_sage_512": BF16 SDPA for T <= 512
    #   "h128_r_all": H_128 per-row INT8 on all prefill linear layers (A and W)
    #   "h128_r_k1024": H_128 per-row INT8 only on K=1024 prefill (qkvz, qkv, gu)
    #   "h1024_r_k1024": H_1024 per-row INT8 on K=1024 prefill (qkvz, qkv, gu)
    #   "h1024_r_all": H_1024 on K=1024, H_2048 on K=2048, H_512 on K=3584 (prefill only!)
    #   "h1024_r_all_nosage": same + BF16 SDPA for T <= 512
    #   "no_sage_all": BF16 SDPA for all T
    sub = load_submission(str(CAND))
    bb_mod = sys.modules[sub.backbone.__module__]
    src = (CAND / "backbone.py").read_text()
    if "nosage" in mode or "no_sage_512" in mode:
        src = src.replace("use_sage = T >= 128", "use_sage = T > 512", 1)
    elif mode == "no_sage_all":
        src = src.replace("use_sage = T >= 128", "use_sage = False", 1)

    ns = dict(bb_mod.__dict__)
    exec(src, ns)
    bb = ns["Backbone"](weights, dims)

    if "_r_" in mode:
        use_full_h = "h1024" in mode
        only_k1024 = "k1024" in mode
        h128 = make_h(128, bb.device)
        h512 = make_h(512, bb.device)
        h1024 = make_h(1024, bb.device)
        h2048 = make_h(2048, bb.device)
        refine = ns["_refine_scale"]

        # Map original w_q data_ptr -> prefill per-row quantized (wq_r, wsc_r) in chosen H space
        # And store what H transform to apply to activation (from H_128 -> H_target via H_128^T @ H_target!)
        # Actually easier: dequantize a_q*a_sc back to H_128 space, unrotate H_128, rotate H_target, quantize per-row!
        w_map = {}
        def pack_w(raw_w, is_k1024):
            N, K = raw_w.shape
            if only_k1024 and not is_k1024:
                return None, 128
            if use_full_h:
                bh = 1024 if K == 1024 else (2048 if K == 2048 else 512)
                h = {512: h512, 1024: h1024, 2048: h2048}[bh]
            else:
                bh = 128
                h = h128
            wr = (raw_w.float().view(N, K // bh, bh) @ h).view(N, K)
            sc = refine(wr, 127)[:, None]
            qr = (wr / sc).round().clamp(-127, 127).to(torch.int8)
            return (qr, sc.squeeze(1)), bh

        for i, L in enumerate(bb.layers):
            p = f"layers.{i}."
            wg_raw = weights[p + "mlp.gate_proj.weight"]
            wu_raw = weights[p + "mlp.up_proj.weight"]
            wd_raw = weights[p + "mlp.down_proj.weight"]
            val, bh = pack_w(wg_raw, True)
            if val is not None:
                w_map[L["wg_q"].data_ptr()] = (val, bh)
            val, bh = pack_w(wu_raw, True)
            if val is not None:
                w_map[L["wu_q"].data_ptr()] = (val, bh)
            val, bh = pack_w(wd_raw, False)
            if val is not None:
                w_map[L["w_dn_q"].data_ptr()] = (val, bh)
            if L["type"] == "linear_attention":
                q = p + "linear_attn."
                wqkvz = torch.cat([weights[q + "in_proj_qkv.weight"], weights[q + "in_proj_z.weight"]], dim=0)
                val, bh = pack_w(wqkvz, True)
                if val is not None:
                    w_map[L["w_qkvz_q"].data_ptr()] = (val, bh)
                val, bh = pack_w(weights[q + "out_proj.weight"], False)
                if val is not None:
                    w_map[L["w_out_q"].data_ptr()] = (val, bh)
            else:
                q = p + "self_attn."
                wqkv = torch.cat([weights[q + "q_proj.weight"], weights[q + "k_proj.weight"], weights[q + "v_proj.weight"]], dim=0)
                val, bh = pack_w(wqkv, True)
                if val is not None:
                    w_map[L["w_qkv_q"].data_ptr()] = (val, bh)
                val, bh = pack_w(weights[q + "o_proj.weight"], False)
                if val is not None:
                    w_map[L["w_o_q"].data_ptr()] = (val, bh)

        def to_row_act(aq, asc, bh):
            M, K = aq.shape
            af = (aq.float().view(M, K // 128, 128) * asc.unsqueeze(-1))
            if bh != 128:
                # Undo H_128, apply H_bh
                af = (af @ h128).view(M, K // bh, bh) @ {512: h512, 1024: h1024, 2048: h2048}[bh]
            ar = af.view(M, K)
            sc = ar.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
            qr = (ar / sc).round().clamp(-127, 127).to(torch.int8)
            return qr, sc.squeeze(1)

        orig_gemm = ns["w8a8_g128_gemm"]
        orig_mlp = ns["w8a8_g128_mlp_swiglu_h128_q8"]

        def _gemm(aq, asc, bq, bsc, out, add_res=False):
            hit = w_map.get(bq.data_ptr())
            if hit is None:
                return orig_gemm(aq, asc, bq, bsc, out, add_res=add_res)
            (qr, wsc), bh = hit
            aqr, sa = to_row_act(aq, asc, bh)
            # exact int32 matmul via chunked _int_mm
            M = aqr.shape[0]
            bt = qr.t()
            for s0 in range(0, M, 1024):
                s1 = min(s0 + 1024, M)
                mm = (torch._int_mm(aqr[s0:s1], bt).float() if (s1 - s0) > 16 else (aqr[s0:s1].float() @ bt.float()))
                p = mm * (sa[s0:s1, None] * wsc[None, :])
                if add_res:
                    p = p.to(torch.bfloat16).float() + out[s0:s1].float()
                out[s0:s1].copy_(p.to(torch.bfloat16))
            return out

        def _mlp(aq, asc, wgq, wgsc, wuq, wusc, hsign, oq, osc):
            hit_g = w_map.get(wgq.data_ptr())
            hit_u = w_map.get(wuq.data_ptr())
            if hit_g is None or hit_u is None:
                return orig_mlp(aq, asc, wgq, wgsc, wuq, wusc, hsign, oq, osc)
            (gr, gsc), bh = hit_g
            (ur, usc), _ = hit_u
            aqr, sa = to_row_act(aq, asc, bh)
            M = aqr.shape[0]
            for s0 in range(0, M, 1024):
                s1 = min(s0 + 1024, M)
                mg = torch._int_mm(aqr[s0:s1], gr.t()).float() if (s1 - s0) > 16 else (aqr[s0:s1].float() @ gr.float().t())
                mu = torch._int_mm(aqr[s0:s1], ur.t()).float() if (s1 - s0) > 16 else (aqr[s0:s1].float() @ ur.float().t())
                g = mg * (sa[s0:s1, None] * gsc[None, :])
                u = mu * (sa[s0:s1, None] * usc[None, :])
                y = F.silu(g) * u
                yr = (y.view(s1 - s0, -1, 128) @ h128).view(s1 - s0, -1, 128)
                sc = yr.abs().amax(-1).clamp_min(1e-12) / 127.0
                oq[s0:s1].copy_((yr / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(s1 - s0, -1))
                osc[s0:s1].copy_(sc)
            return oq, osc

        # Rebind globals inside bb._prefill_chunk by patching ns dict used by exec'd Backbone
        bb._prefill_chunk.__globals__["w8a8_g128_gemm"] = _gemm
        bb._prefill_chunk.__globals__["w8a8_g128_mlp_swiglu_h128_q8"] = _mlp

    stats = {}
    for i, name, p, c, pre in cases:
        bb._release_workspace()
        data = torch.load(ROOT / f"ref{i}.pt", map_location="cpu", weights_only=True, mmap=True)
        y = bb.prefill(p, p.shape[1] + c.shape[1] + int(pre))
        for j in range(len(data)):
            if j >= int(pre):
                y = bb.decode(c[:, j - int(pre)])
            ok, _, kl, fin = _compare(data[j].cuda(), y, dims.vocab)
            assert fin
            r = stats.setdefault(name, [0, 0, 0.0])
            r[0] += len(ok)
            r[1] += int((~ok).sum())
            r[2] += float(kl.sum())
        del data, y
    bb._release_workspace()
    del bb
    torch.cuda.empty_cache()
    rep = {k: dict(n=n, misses=e, top1=1.0 - e / n, kl=kls / n, passed=(1.0 - e / n >= 0.984 and kls / n <= 0.005)) for k, (n, e, kls) in stats.items()}
    all_ok = all(v["passed"] for v in rep.values())
    s_txt = " ".join(f"{k}={v['misses']}/{v['n']}({v['kl']:.5f})" for k, v in rep.items())
    print(f"{mode:22s} {'PASS' if all_ok else 'FAIL'}  {s_txt}", flush=True)
    return dict(all_passed=all_ok, groups=rep)


@torch.no_grad()
def main():
    dims = load_dims()
    weights = load_weights()
    cases = list(iter_cases())
    modes = sys.argv[1:] or ["no_sage_512", "h128_r_k1024", "h1024_r_k1024", "h1024_r_all", "h1024_r_all_nosage"]
    out_path = Path("experiments/results/stage34/i8r_acc.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    for m in modes:
        res[m] = run_mode(m, weights, dims, cases)
        out_path.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
