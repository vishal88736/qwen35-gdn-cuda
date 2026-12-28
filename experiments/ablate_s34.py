"""Stage 34 principled KL/miss attribution on frozen s32_810..31415 refs (ref22..25.pt).

Measures KL across ALL 4 s32 seeds to avoid overfitting to discrete argmax flips on one seed.
"""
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
from gdnbench.cuda import ptr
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


def build_bb_with_src(cand_dir: Path, weights, dims, src_edits=None, gdn_edits=None):
    sub = load_submission(str(cand_dir))
    bb_mod = sys.modules[sub.backbone.__module__]
    if src_edits:
        src = (cand_dir / "backbone.py").read_text()
        for old, new in src_edits:
            assert src.count(old) == 1, f"edit not unique: {old[:60]}"
            src = src.replace(old, new, 1)
        ns = dict(bb_mod.__dict__)
        exec(src, ns)
        bb = ns["Backbone"](weights, dims)
        bb_mod = types.SimpleNamespace(**ns)
    else:
        bb = sub.backbone(weights, dims)
    if gdn_edits:
        import importlib.util
        gsrc = (cand_dir / "gdn_fused_epilogue.py").read_text()
        for old, new in gdn_edits:
            assert gsrc.count(old) == 1, f"gdn edit not unique: {old[:60]}"
            gsrc = gsrc.replace(old, new, 1)
        tmp_gdn = Path("/tmp/gdn_fe_s34_abl.py")
        tmp_gdn.write_text(gsrc)
        spec = importlib.util.spec_from_file_location("gdn_fe_s34_abl", str(tmp_gdn))
        gmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gmod)
        bb._prefill_chunk.__globals__["gdn_prefill_fused_gated_q8"] = gmod.gdn_prefill_fused_gated_q8
    return bb, bb_mod


def patch_fp16_s0_no_win(bb):
    orig_ensure_ws = bb._ensure_workspace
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


def patch_fp32_gdn_decode(bb):
    # Immediate FP32 SSM state via gdn_prefill-equivalent or torch fallback for diag ONLY
    orig_ensure_ws = bb._ensure_workspace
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
            bb.ssm_states = [torch.empty((B, d.lin_heads, d.lin_dk, d.lin_dv), device=bb.device, dtype=torch.float32) for _ in range(n_gdn)]
    bb._ensure_workspace = _new_ensure
    bb._ws_key = None


def patch_bf16_lm(bb):
    orig_decode = bb._decode_step_body
    def _dec():
        orig_decode()
        # Overwrite logits with exact BF16 norm_buf @ embed.T
        torch.mm(bb.norm_buf, bb.embed.t(), out=bb.decode_logits_buf)
    bb._decode_step_body = _dec


def patch_w8_body_fp32_ref(bb, raw_weights, mode: str):
    """Compare W8g128 vs exact BF16 weights on decode or prefill GEMMs (diag only)."""
    g = bb._prefill_chunk.__globals__
    orig_w8a8 = g["w8a8_g128_gemm"]
    orig_mlp = g["w8a8_g128_mlp_swiglu_h128_q8"]
    orig_w8a16 = g["w8a16_g128_gemm"]

    def deq_g128(wq, wsc):
        N, K = wq.shape
        return (wq.float().view(N, K // 128, 128) * wsc.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)

    if mode == "fp32_w8a8_pre":
        # Exact dequantized W8g128 @ dequantized A8g128 in FP32 -> BF16 (checks accumulator/Triton rounding)
        def _w8a8(aq, asc, bq, bsc, out, add_res=False):
            M, K = aq.shape
            N = bq.shape[0]
            a = (aq.float().view(M, K // 128, 128) * asc.float().unsqueeze(-1)).view(M, K)
            b = (bq.float().view(N, K // 128, 128) * bsc.float().unsqueeze(-1)).view(N, K)
            c = a @ b.t()
            if add_res:
                c = c.to(torch.bfloat16).float() + out.float()
            out.copy_(c.to(torch.bfloat16))
            return out
        g["w8a8_g128_gemm"] = _w8a8
    elif mode == "bf16_a_pre":
        # Exact BF16 matmul with dequantized W8g128 weights (tests A8 activation quant error in prefill!)
        # Actually hook _decode_lin? No, in prefill, norm_q is already quantized from norm_bf.
        pass
    elif mode == "bf16_w8a16_dec":
        def _dec_lin(x, wq, wsc, out, B, N, K, s):
            if B == 32:
                torch.mm(x, deq_g128(wq, wsc).t(), out=out)
            else:
                orig_w8a16(x, wq, wsc, out)
        bb._decode_lin = _dec_lin
    elif mode == "bf16_w_dec":
        # Map w_q data_ptr to exact rotated BF16 weight
        ptr_map = {}
        h128 = g["_make_hadamard_128"](bb.device)
        rot = g["_rotate_bf16"]
        for i, L in enumerate(bb.layers):
            p = f"layers.{i}."
            w_gu = torch.cat([raw_weights[p + "mlp.gate_proj.weight"], raw_weights[p + "mlp.up_proj.weight"]], dim=0)
            ptr_map[L["w_gu_q"].data_ptr()] = rot(w_gu, h128)
            ptr_map[L["w_dn_q"].data_ptr()] = rot(raw_weights[p + "mlp.down_proj.weight"], h128)
            if L["type"] == "linear_attention":
                q = p + "linear_attn."
                w_qkvz = torch.cat([raw_weights[q + "in_proj_qkv.weight"], raw_weights[q + "in_proj_z.weight"]], dim=0)
                ptr_map[L["w_qkvz_q"].data_ptr()] = rot(w_qkvz, h128)
                ptr_map[L["w_out_q"].data_ptr()] = rot(raw_weights[q + "out_proj.weight"], h128)
            else:
                q = p + "self_attn."
                w_qkv = torch.cat([raw_weights[q + "q_proj.weight"], raw_weights[q + "k_proj.weight"], raw_weights[q + "v_proj.weight"]], dim=0)
                ptr_map[L["w_qkv_q"].data_ptr()] = rot(w_qkv, h128)
                ptr_map[L["w_o_q"].data_ptr()] = rot(raw_weights[q + "o_proj.weight"], h128)
        def _dec_lin(x, wq, wsc, out, B, N, K, s):
            wb = ptr_map.get(wq.data_ptr())
            if B == 32 and wb is not None:
                torch.mm(x, wb.t(), out=out)
            else:
                orig_w8a16(x, wq, wsc, out)
        bb._decode_lin = _dec_lin


def patch_lm_w5_or_w8(bb, lm_mode):
    orig_decode = bb._decode_step_body
    if lm_mode == "w8_lm":
        def _dec():
            orig_decode()
            bb._decode_lin(bb.norm_buf, bb.lm_q, bb.lm_sc, bb.decode_logits_buf, bb._ws_key[0], bb.dims.vocab, bb.dims.hidden, None)
            # exact rerank margin 3.5 via rerank_fast_launch
            g = bb._decode_step_body.__globals__
            from gdnbench.cuda import stream as _st
            g["_rr_lib"].rerank_fast_launch(
                ptr(bb.norm_buf), ptr(bb.embed), ptr(bb.lm_chunk_max), ptr(bb.decode_logits_buf),
                ctypes.c_int(bb._ws_key[0]), ctypes.c_int(bb.dims.vocab), ctypes.c_float(3.5), _st(),
            )
        import ctypes
        bb._decode_step_body = _dec
    elif lm_mode == "w4_c1024":
        pass


@torch.no_grad()
def run(modes):
    dims = load_dims()
    weights = load_weights()
    cases = load_s32_cases()
    results = {}
    out_path = Path("experiments/results/stage34/ablate_s32.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        results = json.loads(out_path.read_text())

    for mode in modes:
        if mode == "fp12_ref":
            bb, _ = build_bb_with_src(CAND, weights, dims)
        elif mode == "no_sage":
            bb, _ = build_bb_with_src(CAND, weights, dims, src_edits=[("use_sage = T >= 128", "use_sage = False")])
        elif mode == "gdn_pre_bt32":
            bb, _ = build_bb_with_src(CAND, weights, dims, gdn_edits=[("if B * H <= _get_num_sms(qkv.device):", "if True:")])
        elif mode == "gdn_pre_unfused":
            bb, _ = build_bb_with_src(CAND, weights, dims, src_edits=[("if should_use_fused_gdn_q8(B, T, dev):", "if False:")])
        elif mode == "fp16_s0_no_win":
            bb, _ = build_bb_with_src(CAND, weights, dims)
            patch_fp16_s0_no_win(bb)
        elif mode == "no_sage_fp16_nowin":
            bb, _ = build_bb_with_src(CAND, weights, dims, src_edits=[("use_sage = T >= 128", "use_sage = False")])
            patch_fp16_s0_no_win(bb)
        elif mode == "bf16_lm":
            bb, _ = build_bb_with_src(CAND, weights, dims)
            patch_bf16_lm(bb)
        elif mode == "bf16_lm_no_sage":
            bb, _ = build_bb_with_src(CAND, weights, dims, src_edits=[("use_sage = T >= 128", "use_sage = False")])
            patch_bf16_lm(bb)
        elif mode == "bf16_w_dec":
            bb, _ = build_bb_with_src(CAND, weights, dims)
            patch_w8_body_fp32_ref(bb, weights, "bf16_w_dec")
        elif mode == "bf16_w8a16_dec":
            bb, _ = build_bb_with_src(CAND, weights, dims)
            patch_w8_body_fp32_ref(bb, weights, "bf16_w8a16_dec")
        elif mode == "fp32_w8a8_pre":
            bb, _ = build_bb_with_src(CAND, weights, dims)
            patch_w8_body_fp32_ref(bb, weights, "fp32_w8a8_pre")
        elif mode == "w8_g64_body":
            # Replace g128 weight quant with tighter g128 grid (more deltas)? Test delta sweep!
            bb, _ = build_bb_with_src(CAND, weights, dims, src_edits=[
                ("for delta in (-1., -0.5, 0., 0.5, 1., 1.5, 2.):",
                 "for delta in (-2., -1.5, -1., -0.5, 0., 0.5, 1., 1.5, 2., 3., 4., 5., 6., 8.):")
            ])
        else:
            raise ValueError(f"unknown mode {mode}")

        # Disable CUDA graph when monkey-patching Python decode_step_body for bf16_lm/bf16_w_dec
        if mode in ("bf16_lm", "bf16_lm_no_sage", "bf16_w_dec", "bf16_w8a16_dec", "fp32_w8a8_pre"):
            orig_d = bb._decode_step_body
            def _nog(ids):
                bb.decode_ids_buf.copy_(ids)
                orig_d()
                return bb.decode_logits_buf
            bb.decode = _nog

        rep = {}
        tot_m = 0
        tot_kl = 0.0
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
            tot_m += e
            tot_kl += kls / n
        rep["_tot_misses"] = tot_m
        rep["_mean_kl"] = tot_kl / 4.0
        bb._release_workspace()
        del bb
        torch.cuda.empty_cache()
        results[mode] = rep
        line = " ".join(f"{k}={v['misses']}({v['kl']:.5f})" for k, v in rep.items() if not k.startswith("_"))
        print(f"{mode:20s}  tot={tot_m:3d} kl={tot_kl/4:.5f}  {line}", flush=True)
        out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    modes = sys.argv[1:] or [
        "fp12_ref", "no_sage", "gdn_pre_bt32", "gdn_pre_unfused",
        "fp16_s0_no_win", "bf16_lm", "bf16_w_dec", "w8_g64_body",
    ]
    run(modes)
