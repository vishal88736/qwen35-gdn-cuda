# qwen35-gdn-cuda

Custom **CUDA C++** and **Triton** kernels plus an end-to-end quantized inference backbone for **`Qwen/Qwen3.5-0.8B`** (18 Gated DeltaNet layers + 6 full-attention GQA layers).

Achieves **`5.31x` end-to-end geometric mean speedup** (and up to **`25.99x` on `conv1d_prefill`**, **`15.18x` on `gdn_prefill`**, **`6.65x` on `gated_rmsnorm`**, **`4.98x` on `gdn_decode`**, **`4.36x` on `conv1d_decode`**) on an RTX 4050 Laptop GPU (6 GB VRAM, `sm_89`) while preserving **`0.9854` dev / `0.9877` combined (3,248-pos) / `0.9888` B=64 (2,048-pos) tie-aware top-1 agreement** and **`1.74e-03` mean KL divergence** against the exact BF16 reference.

---

## Architecture Highlights

### Part 1 — Standalone Kernels (`my_submission/`)
- **`conv1d_prefill` / `conv1d_decode` (`elem_conv_kernels.cu`):** Vectorized BF16 causal depthwise Conv1D (`K=4`) + SiLU with zero-transpose `[B, T, C]` native layout, register sliding window (prefill, 54 regs, 0 B smem, bit-exact state), and 128-bit `bf16x8` in-place shift-left state update (decode, 22 regs, 0 B smem, bit-exact state).
- **`gated_rmsnorm` (`elem_conv_kernels.cu`):** Single-pass half-warp (`16 lanes x 8 elems = D=128`) fused RMSNorm + SiLU output gate with 0 B shared memory, 0 barriers, and unconditional warp shuffles (39 regs, 0 spills).
- **`gdn_decode` (`gdn_decode.cu`):** Single-launch fused L2-norm, softplus/decay, delta update, and output projection with `Dv`-contiguous `float4` coalesced access, `v_tile` split (`B*16*4` CTAs), and register-resident `rS[8]` state tile (65 regs, 1,584 B smem, 0 spills).
- **`gdn_prefill` (`gdn_prefill.py`, `solve_tril.cu`):** 3-stage chunkwise WY Gated DeltaNet (`BT=64`): Triton base-2 log-domain KKT builder, CUDA C++ bank-conflict-free shared-memory `64x64` triangular inverter (`solve_tril_64_bf16_fast_kernel`, 40 regs, 20,864 B smem, 0 spills), and SM-aware Triton state scan (`BV=32` / `BV=64`) with `acc=` dot fusion.

### Part 2 — End-to-End Backbone (`my_submission/backbone.py`, `backbone_kernels.cu`, `gdn_fused_epilogue.py`, `quant_gemm.py`, `sage_attn.py`)
- **Non-mutating quantized weight store:** Direct reference to `embed_tokens.weight` (no 509 MB clone). Block-128 Sylvester Walsh-Hadamard rotation (`H_128`) folded offline into symmetric `W8g128` body weights; zero-smem/zero-HBM register butterfly FWHT-128 fused into producer norms/gates. GDN scalar gates (`in_proj_b`, `in_proj_a`) remain exact BF16.
- **Exact coarse-to-fine LM head:** `W6g128` (4+2 split) rotated LM GEMV for `B <= 2` (`margin=2.5`), `W8g128` for `B > 2` (`margin=1.0`), reranked against unrotated `embed_tokens.weight` (1-pass smem-cached `lm_rerank_bf16_1pass` for `B >= 8`).
- **Fused prefill, epilogue fusion & SageAttention2:** Zero-copy aliased scratch buffers, `ADD_RES` bit-exact BF16-rounded residual-add epilogue in `w8a8_g128_gemm` (eliminates `res_tmp` and 47 `add_rmsnorm` writes), Backbone-only `gdn_prefill_fused_gated_q8` (`BT=16, BV=64` 2-half head CTA, 33.6 KB smem = 2 CTAs/SM, Sylvester `H_64` decomposition of `H_128`, eliminates 134 MB `o_gdn` round-trip and saves 304 MB peak VRAM at `8x4096`), fused `w8a8_g128_mlp_swiglu_h128_q8`, and deterministic fused `attn_prep_prefill_sage_kernel<16>` + `attn_sage_reduce_kv_stats_kernel` feeding SageAttention2 (INT8 `QK^T` + FP8 E4M3 `PV`, `K`-smoothing, `V_IS_AMAX` fast path).
- **Small-batch (`B <= 4`) & large-batch (`B >= 64`) GDN decode:** Streaming `__ldcs` per-group-scaled `w8g128_gemm_a16` (`WARPS=8`, 48 regs at `B=1`, 180.1 GB/s, 0 spills); 3-stage head-local `gdn_mega_fp16_b1_kernel` (128 threads, 165 regs, 5,928 B smem, 0 spills) fusing Conv1D+SiLU, in-place FP16 GDN, GatedRMSNorm, and FWHT-128 for `B <= 4` (`-36` launches/step, `1.15x` cold-L2); and 4-stage `gdn_mega_win32_b64_kernel` (72 regs, 10,428 B smem, 0 spills) fusing Conv1D+SiLU, `W=32` read-only FP16 `S0` GDN, BF16-rounded GatedRMSNorm, FWHT-128, and INT8 g128 quant with streaming `__ldcs`/`__stcs` cache hints + single persistent-256 `gdn_win32_flush_all18` flush kernel for `B >= 64`.
- **INT8 KV cache & Split-KV FlashDecoding:** Group-64 symmetric INT8 KV cache decoded via `attn_decode_splitkv_stage1_q8_kernel<TILE>` with hardware `__dp4a` `Q.K`, exact `__byte_perm` FP32-magic `V` unpacking, streaming `__ldcs` loads, and `TILE=16` (`B >= 32`, 56 regs) / `TILE=8` (`B < 32`, 48 regs) dispatch with SM-aware `num_splits` and CUDA Graph capture (zero host-device syncs).

---

## Benchmarks (RTX 4050 Laptop GPU, 20 SMs, `sm_89`)

### Part 1 — Standalone Kernels (`evaluate.py --share-weights --quick`)

| Kernel | Correctness | Geomean Speedup |
| :--- | :---: | :---: |
| `conv1d_prefill` | 10/10 PASS | **25.99x** |
| `conv1d_decode` | 11/11 PASS | **4.36x** |
| `gdn_prefill` | 10/10 PASS | **15.18x** |
| `gdn_decode` | 11/11 PASS | **4.98x** |
| `gated_rmsnorm` | 16/16 PASS | **6.65x** |

### Part 2 — End-to-End Scenarios

| Scenario | Baseline (ms) | Submission (ms) | Speedup | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `prefill_b1_t4096` | 945.18 | **145.41** | **6.48x** | `evaluate.py` |
| `prefill_b8_t512` | 931.51 | **127.20** | **7.32x** | `evaluate.py` |
| `decode_b1_ctx512` | 14.53 | **4.30** | **3.37x** | `evaluate.py` |
| `decode_b32_ctx256` | 46.06 | **9.26** | **4.98x** | `evaluate.py` |
| **Geomean (4 scenarios)** | — | — | **5.31x** | `dev` top-1 **0.9854**, KL **1.73e-03** |
| `prefill_b8_t4096` | — | **1134.50** | — | Standalone probe (3,199 MB alloc) |
| `decode_b1_ctx4096` (32 steps) | — | **142.51** (`4.45/step`) | — | Standalone probe (1,467 MB alloc) |
| `decode_b64_ctx1024` (32 steps) | — | **415.75** (`12.99/step`) | — | Standalone probe (2,978 MB alloc) |

### Accuracy Verification
- `dev_test_set.json` (1,712 pos): **0.9854** tie-aware top-1 (`25` misses, strict `0.9749`), KL mean **`1.73e-03`**
- `eval_tokens.json` OOS (1,536 pos): **0.9902** tie-aware top-1 (`15` misses, strict `0.9798`), KL mean **`1.75e-03`**
- Combined (3,248 pos): **0.9877** tie-aware top-1 (`40` misses), KL mean **`1.74e-03`**
- Long-context `B=1, T=4096, D=32`: **1.0000** (`0/32` misses), KL mean **`8.66e-07`**
- Large-batch `B=64, T=256, D=32` (2,048 pos): **0.9888** (`23` misses), KL mean **`1.98e-03`**

---

## Repository Layout

- `my_submission/` — Final CUDA C++ / Triton kernels, quantized `Backbone`, and `docs/*.pdf` (6 one-page technical sheets)
- `gdnbench/` — Reference model, reference ops, CUDA build helper, and timing/correctness harness
- `evaluate.py`, `profile_slots.py` — Evaluation and profiling CLIs
- `local_4050_probe.py`, `l4_scoring_probe.py`, `modal_eval.py` — Extended shape/accuracy probes and Modal L4 runner
- `build_docs.py` — Reproducible Tectonic generator for the 6 one-page PDFs in `my_submission/docs/`
- `data/`, `examples/`, `submission_template/` — Evaluation token sets and starter examples

---

## Quick Start

```bash
pip install -r requirements.txt

# Evaluate Part 1 kernels + Part 2 end-to-end (quick mode)
python evaluate.py my_submission --share-weights --quick

# Run standalone extended-shape and long-context probe (fits in 6 GB VRAM)
python local_4050_probe.py my_submission --out local_4050_probe_final.json

# Run on Modal NVIDIA L4
modal run modal_eval.py --mode eval --args "my_submission --quick"
modal run modal_eval.py --mode probe

# Regenerate all 6 one-page technical PDFs (requires tectonic + pdfinfo)
python build_docs.py
```

## Attribution

All custom CUDA C++ kernels, Triton kernels, and backbone orchestration inside `my_submission/` are original work. Built using PyTorch, Triton, and `gdnbench.cuda`.
