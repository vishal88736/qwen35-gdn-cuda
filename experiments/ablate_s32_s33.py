"""Fast local ablation on frozen s32_810..31415 refs (ref22..25.pt) to pinpoint KL/miss drivers."""
import ctypes
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("experiments/.build/s32")
CAND = ROOT / "s32_cand_e8_nt"
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(CAND))

from gdnbench import load_dims, load_submission
from gdnbench.cuda import ptr, stream
from gdnbench.e2e_bench import _compare, make_test_set
from gdnbench.weights import load_weights


def load_s32_cases():
    tokens = json.loads(Path("data/eval_tokens.json").read_text())["token_ids"]
    cases = []
    for idx, seed in enumerate((810, 1234, 2025, 31415), start=22):
        bc = make_test_set([tokens], [(32, 256, 96)], seed=seed)["batches"][0]
        cases.append((
            f"s32_{seed}",
            idx,
            torch.tensor(bc["prompt"], device="cuda"),
            torch.tensor(bc["continuation"], device="cuda"),
        ))
    return cases


def patch_backbone(bb, mod, mode: str):
    orig_prefill_chunk = bb._prefill_chunk
    orig_decode_lin = bb._decode_lin
    orig_ensure_ws = bb._ensure_workspace
    orig_decode_body = bb._decode_step_body

    # Restore exact FP16 S0 + FP16 flush for B>=32
    def patch_fp16_s0():
        def _new_prefill(ids_sub, max_len, b0, norm_last_out):
            bb._s0_hi_all = None
            return orig_prefill_chunk(ids_sub, max_len, b0, norm_last_out)

        def _new_ensure(B, max_len):
            orig_ensure_ws(B, max_len)
            if B >= 32 and bb.ssm_states is None:
                d = bb.dims
                n_gdn = len(bb._gdn_layer_ids)
                bb._s0_hi_all = None
                bb._s0_lo_all = None
                bb._s0_eb_all = None
                bb._win_s0_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, d.lin_dv), device=bb.device, dtype=torch.float16)
                bb.ssm_states = [bb._win_s0_all[g] for g in range(n_gdn)]

        # Patch win32 launch pointers cleanly by wrapping _sf_lib
        orig_sf = mod._sf_lib

        class _SFProxy:
            def __getattr__(self, name):
                if name == "pack_s0_fp12_launch":
                    return lambda *a, **kw: 0
                if name == "gdn_mega_win32_b64_fp12_launch":
                    def fn(packed, cs, cw, ba, al, dtb, nw, hi, lo, eb, wk, wu, wg, wp, oq, osc, B, rs, zo, eps, st):
                        # find slot via pointer match on wk
                        slot = next(g for g in range(len(bb.win_k)) if bb.win_k[g].data_ptr() == wk.value)
                        return mod._bk_lib.gdn_mega_win32_b64_launch(
                            packed, cs, cw, ba, al, dtb, nw, ptr(bb._win_s0_all[slot]),
                            wk, wu, wg, wp, oq, osc, B, rs, zo, eps, st
                        )
                    return fn
                if name == "gdn_win32_flush_all18_fp12_launch":
                    def fn(hi, lo, eb, wka, wua, wga, wp, B, n_gdn, st):
                        return mod._bk_lib.gdn_win32_flush_all18_launch(
                            ptr(bb._win_s0_all), wka, wua, wga, wp, B, n_gdn, st
                        )
                    return fn
                return getattr(orig_sf, name)

        # Even simpler: rewrite _prefill_chunk's s_dst logic directly via a helper flag
        bb._ensure_workspace = _new_ensure
        orig_sf_saved = mod._sf_lib

        class _SafeSF:
            def __getattr__(self, name):
                if name == "gdn_mega_win32_b64_fp12_launch":
                    def fn(packed, cs, cw, ba, al, dtb, nw, hi, lo, eb, wk, wu, wg, wp, oq, osc, B, rs, zo, eps, st):
                        slot = next(g for g in range(len(bb.win_k)) if bb.win_k[g].data_ptr() == wk.value)
                        return mod._bk_lib.gdn_mega_win32_b64_launch(
                            packed, cs, cw, ba, al, dtb, nw, ptr(bb._win_s0_all[slot]),
                            wk, wu, wg, wp, oq, osc, B, rs, zo, eps, st
                        )
                    return fn
                if name == "gdn_win32_flush_all18_fp12_launch":
                    def fn(hi, lo, eb, wka, wua, wga, wp, B, n_gdn, st):
                        return mod._bk_lib.gdn_win32_flush_all18_launch(
                            ptr(bb._win_s0_all), wka, wua, wga, wp, B, n_gdn, st
                        )
                    return fn
                return getattr(orig_sf_saved, name)

        def _fp16_decode_step():
            # Temporarily swap dummy non-None tensors so _decode_step_body's ptr(self._s0_hi_all[slot]) succeeds
            dummy = torch.empty((len(bb._gdn_layer_ids), 1), device=bb.device, dtype=torch.uint8)
            bb._s0_hi_all = dummy
            bb._s0_lo_all = dummy
            bb._s0_eb_all = dummy
            mod._sf_lib = _SafeSF()
            try:
                orig_decode_body()
            finally:
                mod._sf_lib = orig_sf_saved
                bb._s0_hi_all = None
                bb._s0_lo_all = None
                bb._s0_eb_all = None

        bb._prefill_chunk = _new_prefill
        bb._decode_step_body = _fp16_decode_step
        bb._ws_key = None

    if mode == "fp12_ref":
        pass
    elif mode == "fp16_s0":
        patch_fp16_s0()
    elif mode == "fp16_s0_no_win":
        # Full immediate FP16 state update (no win32 deferring at all)
        def _new_ensure(B, max_len):
            orig_ensure_ws(B, max_len)
            if B >= 32:
                d = bb.dims
                n_gdn = len(bb._gdn_layer_ids)
                bb._s0_hi_all = None
                bb._s0_lo_all = None
                bb._s0_eb_all = None
                bb.win_k = None
                bb.win_u = None
                bb.win_g = None
                bb.win_pos = None
                bb._win_s0_all = None
                bb.ssm_states = [torch.empty((B, d.lin_heads, d.lin_dk, d.lin_dv), device=bb.device, dtype=torch.float16) for _ in range(n_gdn)]
        bb._ensure_workspace = _new_ensure
        bb._ws_key = None
    elif mode == "no_sage":
        orig_gqa = mod.sage_attn_prefill_gqa
        def _bf16_attn(q_unused, k_tmp, v_tmp, sq, sqs, sk, sks, sv, q_attn, **kw):
            return F.scaled_dot_product_attention(q_attn, k_tmp, v_tmp, is_causal=True, enable_gqa=True, scale=0.0625)
        # Force use_sage False by setting attn_prep_prefill_sage_launch -> fallback
        # Easier: patch _prefill_chunk via source hack in module? No, just flip T >= 128 check in a quick flag.
        def _no_sage_prefill(ids_sub, max_len, b0, norm_last_out):
            orig_fn = orig_prefill_chunk
            # Replace code global? No, attn_prep_prefill_sage_launch still computes k_tmp, v_tmp and doesn't fill q_attn.
            # So replace sage_attn_prefill_gqa isn't enough; we instead run a copy of _prefill_chunk with use_sage=False.
            raise RuntimeError("use dedicated script edit")
    elif mode == "lm_w8":
        orig_prefill = bb.prefill
        def _w8_prefill(input_ids, max_len):
            logits = orig_prefill(input_ids, max_len)
            return logits
        # Actually just set margin=3.5 / w8a16 LM head on decode? Wait: base already showed identical misses 50/39/45/37!
    elif mode == "w8_a8_dec":
        # Test w8a8_g128_gemm accuracy at B=32 (quantize x to int8 g128 per call)
        from quant_gemm import w8a8_g128_gemm
        def _quant_act(x):
            B, K = x.shape
            xg = x.float().view(B, K // 128, 128)
            sc = xg.abs().amax(-1).clamp_min_(1e-12) / 127.0
            q = (xg / sc.unsqueeze(-1)).round_().clamp_(-127, 127).to(torch.int8).view(B, K)
            return q.contiguous(), sc.contiguous()
        def _dec_a8(x, w_q, w_sc, out, B, N, K, s):
            if B == 32 and (K % 128 == 0):
                aq, asc = _quant_act(x)
                w8a8_g128_gemm(aq, asc, w_q, w_sc, out)
            else:
                orig_decode_lin(x, w_q, w_sc, out, B, N, K, s)
        bb._decode_lin = _dec_a8


@torch.no_grad()
def run(modes):
    dims = load_dims()
    weights = load_weights()
    cases = load_s32_cases()
    results = {}
    for mode in modes:
        sub = load_submission(str(CAND))
        # grab backbone module
        bb = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)
        import sys as _s
        bb_mod = _s.modules[bb.__class__.__module__]
        if mode == "no_sage":
            # Disable sage via inspecting function code replacement
            src = Path(CAND / "backbone.py").read_text().replace("use_sage = T >= 128", "use_sage = False", 1)
            ns = dict(bb_mod.__dict__)
            exec(src, ns)
            bb = ns["Backbone"]({k: v.clone() for k, v in weights.items()}, dims)
        elif mode == "gdn_pre_bt32":
            # Force BT=32 w8 s3 on B=32 prefill (normally BT=16 since B*H=512 > num_sms)
            src = (CAND / "gdn_fused_epilogue.py").read_text().replace(
                "if B * H <= _get_num_sms(qkv.device):",
                "if True:",
                1,
            )
            gmod = types.ModuleType("gdn_fe_bt32")
            gmod.__file__ = str(CAND / "gdn_fused_epilogue.py")
            exec(src, gmod.__dict__)
            bb_mod.gdn_prefill_fused_gated_q8 = gmod.gdn_prefill_fused_gated_q8
        elif mode == "gdn_pre_unfused":
            src = (CAND / "backbone.py").read_text().replace(
                "if should_use_fused_gdn_q8(B, T, dev):",
                "if False:",
                1,
            )
            ns = dict(bb_mod.__dict__)
            exec(src, ns)
            bb = ns["Backbone"]({k: v.clone() for k, v in weights.items()}, dims)
        elif mode == "no_sage_fp16_s0":
            src = (CAND / "backbone.py").read_text().replace("use_sage = T >= 128", "use_sage = False", 1)
            ns = dict(bb_mod.__dict__)
            exec(src, ns)
            bb = ns["Backbone"]({k: v.clone() for k, v in weights.items()}, dims)
            patch_backbone(bb, bb_mod, "fp16_s0")
        elif mode == "fp32_gdn_pre_fp16_dec":
            # Just fp16 immediate + unfused gdn prefill
            src = (CAND / "backbone.py").read_text().replace(
                "if should_use_fused_gdn_q8(B, T, dev):", "if False:", 1
            )
            ns = dict(bb_mod.__dict__)
            exec(src, ns)
            bb = ns["Backbone"]({k: v.clone() for k, v in weights.items()}, dims)
            patch_backbone(bb, bb_mod, "fp16_s0_no_win")
        else:
            patch_backbone(bb, bb_mod, mode)

        rep = {}
        for name, ref_idx, p, c in cases:
            bb._release_workspace()
            data = torch.load(ROOT / f"ref{ref_idx}.pt", map_location="cpu", weights_only=True, mmap=True)
            y = bb.prefill(p, p.shape[1] + c.shape[1])
            n = e = 0
            kls = 0.0
            for j in range(len(data)):
                y = bb.decode(c[:, j])
                ok, _, kl, fin = _compare(data[j].cuda(), y, dims.vocab)
                assert fin, f"non-finite {mode} {name} j={j}"
                n += len(ok)
                e += int((~ok).sum())
                kls += float(kl.sum())
            del data, y
            rep[name] = dict(misses=e, top1=1.0 - e / n, kl=kls / n)
        bb._release_workspace()
        del bb
        torch.cuda.empty_cache()
        results[mode] = rep
        line = " ".join(f"{k}={v['misses']}({v['kl']:.5f})" for k, v in rep.items())
        print(f"{mode:22s}  {line}", flush=True)
    out = Path("experiments/results/stage33/ablate_s32.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    modes = sys.argv[1:] or ["fp12_ref", "fp16_s0", "fp16_s0_no_win", "no_sage", "gdn_pre_bt32", "gdn_pre_unfused", "w8_a8_dec"]
    run(modes)
