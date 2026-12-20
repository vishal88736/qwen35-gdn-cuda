# qwen35-gdn-cuda

Custom **CUDA C++** and **Triton** kernels plus an end-to-end quantized inference backbone for **`Qwen/Qwen3.5-0.8B`** (18 Gated DeltaNet layers + 6 full-attention GQA layers).

Achieves **`5.33x` end-to-end geometric mean speedup** (and up to **`26.01x` on `conv1d_prefill`**, **`15.16x` on `gdn_prefill`**, **`6.68x` on `gated_rmsnorm`**, **`5.00x` on `gdn_decode`**, **`4.37x` on `conv1d_decode`**) on an RTX 4050 Laptop GPU (6 GB VRAM, `sm_89`) while preserving **`0.9854` dev / `0.9883` combined (3,248-pos) / `0.9854` B=64 (2,048-pos) tie-aware top-1 agreement** and **`1.73e-03` mean KL divergence** against the exact BF16 reference.

---

## Architecture Highlights

### Part 1 — Standalone Kernels (`my_submission/`)
- **`conv1d_prefill` / `conv1d_decode` (`elem_conv_kernels.cu`):** Vectorized BF16 causal depthwise Conv1D (`K=4`) + SiLU with zero-transpose `[B, T, C]` native layout, register sliding window (prefill, 54 regs, 0 B smem, bit-exact state), and 128-bit `bf16x8` in-place shift-left state update (decode, 22 regs, 0 B smem, bit-exact state).
- **`gated_rmsnorm` (`elem_conv_kernels.cu`):** Single-pass half-warp (`16 lanes x 8 elems = D=128`) fused RMSNorm + SiLU output gate with 0 B shared memory, 0 barriers, and unconditional warp shuffles (39 regs, 0 spills).
- **`gdn_decode` (`gdn_decode.cu`):** Single-launch fused L2-norm, softplus/decay, delta update, and output projection with `Dv`-contiguous `float4` coalesced access, `v_tile` split (`B*16*4` CTAs), and register-resident `rS[8]` state tile (65 regs, 1,584 B smem, 0 spills).
- **`gdn_prefill` (`gdn_prefill.py`, `solve_tril.cu`):** 3-stage chunkwise WY Gated DeltaNet (`BT=64`): Triton base-2 log-domain KKT builder, CUDA C++ bank-conflict-free shared-memory `64x64` triangular inverter (`solve_tril_64_bf16_fast_kernel`, 40 regs, 20,864 B smem, 0 spills), and SM-aware Triton state scan (`BV=32` / `BV=64`) with `acc=` dot fusion.

### Part 2 — End-to-End Backbone (`my_submission/backbone.py`, `backbone_kernels.cu`, `quant_gemm.py`, `sage_attn.py`)
- **Non-mutating quantized weight store:** Direct reference to `embed_tokens.weight` (no 509 MB clone). Block-128 Sylvester Walsh-Hadamard rotation (`H_128`) folded offline into symmetric `W8g128` body weights; zero-smem/zero-HBM register butterfly FWHT-128 fused into producer norms/gates. GDN scalar gates (`in_proj_b`, `in_proj_a`) remain exact BF16.
- **Exact coarse-to-fine LM head:** `W6g128` (4+2 split) rotated LM GEMV for `B <= 2` (`margin=2.5`), `W8g128` for `B > 2` (`margin=1.0`), reranked against unrotated `embed_tokens.weight` (1-pass smem-cached `lm_rerank_bf16_1pass` for `B >= 8`).
- **Fused prefill & SageAttention2:** Zero-copy aliased scratch buffers, `add_rmsnorm_1024_q8_g128`, fused `w8a8_g128_mlp_swiglu_h128_q8`, and deterministic fused `attn_prep_prefill_sage_kernel<16>` + `attn_sage_reduce_kv_stats_kernel` feeding SageAttention2 (INT8 `QK^T` + FP8 E4M3 `PV`, `K`-smoothing, `V_IS_AMAX` fast path).
- **Large-batch (`B >= 64`) decode:** 4-stage head-local `gdn_mega_win32_b64_kernel` (72 regs, 10,428 B smem, 0 spills) fusing Conv1D+SiLU, `W=32` read-only FP16 `S0` GDN, BF16-rounded GatedRMSNorm, FWHT-128, and INT8 g128 quant with streaming `__ldcs`/`__stcs` cache hints + single persistent-256 `gdn_win32_flush_all18` flush kernel.
- **INT8 KV cache & Split-KV FlashDecoding:** Group-64 symmetric INT8 KV cache decoded via `attn_decode_splitkv_stage1_q8_kernel<TILE>` with hardware `__dp4a` `Q.K`, exact `__byte_perm` FP32-magic `V` unpacking, streaming `__ldcs` loads, and `TILE=16` (`B >= 32`, 56 regs) / `TILE=8` (`B < 32`, 48 regs) dispatch with SM-aware `num_splits` and CUDA Graph capture (zero host-device syncs).

---

## Benchmarks (RTX 4050 Laptop GPU, 20 SMs, `sm_89`)

### Part 1 — Standalone Kernels (`evaluate.py --share-weights --quick`)

| Kernel | Correctness | Geomean Speedup |
| :--- | :---: | :---: |
| `conv1d_prefill` | 10/10 PASS | **26.01x** |
| `conv1d_decode` | 11/11 PASS | **4.37x** |
| `gdn_prefill` | 10/10 PASS | **15.16x** |
| `gdn_decode` | 11/11 PASS | **5.00x** |
| `gated_rmsnorm` | 16/16 PASS | **6.68x** |

### Part 2 — End-to-End Scenarios

| Scenario | Baseline (ms) | Submission (ms) | Speedup | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `prefill_b1_t4096` | 943.61 | **146.53** | **6.44x** | `evaluate.py` |
| `prefill_b8_t512` | 929.80 | **139.73** | **6.65x** | `evaluate.py` |
| `decode_b1_ctx512` | 16.56 | **4.38** | **3.77x** | `evaluate.py` |
| `decode_b32_ctx256` | 46.23 | **9.27** | **4.99x** | `evaluate.py` |
| **Geomean (4 scenarios)** | — | — | **5.33x** | `dev` top-1 **0.9854**, KL **1.73e-03** |
| `prefill_b8_t4096` | — | **1214.34** | — | Standalone probe (3,567 MB alloc) |
| `decode_b1_ctx4096` (32 steps) | — | **144.72** (`4.52/step`) | — | Standalone probe (1,467 MB alloc) |
| `decode_b64_ctx1024` (32 steps) | — | **414.80** (`12.96/step`) | — | Standalone probe (2,978 MB alloc) |

### Accuracy Verification
- `dev_test_set.json` (1,712 pos): **0.9854** tie-aware top-1 (`25` misses, strict `0.9737`), KL mean **`1.73e-03`**
- `eval_tokens.json` OOS (1,536 pos): **0.9915** tie-aware top-1 (`13` misses, strict `0.9824`), KL mean **`1.73e-03`**
- Combined (3,248 pos): **0.9883** tie-aware top-1 (`38` misses), KL mean **`1.73e-03`**
- Long-context `B=1, T=4096, D=32`: **1.0000** (`0/32` misses), KL mean **`1.26e-06`**
- Large-batch `B=64, T=256, D=32` (2,048 pos): **0.9854** (`30` misses), KL mean **`1.95e-03`**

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
