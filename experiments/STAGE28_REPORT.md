# Stage 28 Report — Reproducible 6.10× (6.00× Normalized) on RTX 4050

All measurements are **local NVIDIA GeForce RTX 4050 Laptop GPU** (20 SMs, 6141 MiB VRAM, Torch 2.16.0+cu132). No paid GPU / Modal jobs were started; L4 numbers remain pending user authorization. Frozen `my_submission/score.json`, `evaluate.py`, `gdnbench/`, and `../scratch_stage18/shared_fp8` were left untouched.

## Winning Candidate: `experiments/.build/stage28_w4_dn_fp10`

Full evaluation report: [stage28_w4_dn_fp10_full.json](results/stage28_w4_dn_fp10_full.json) (vs baseline `compact21`: [compact21_full.json](results/compact21_full.json)).

| Scenario | `compact21` ms | `stage28_w4_dn_fp10` ms | Baseline ms (`stage28`) | Speedup (`stage28`) | Norm to `compact21` B1 (`15.415 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prefill_b1_t4096` | 146.392 | **140.187** | 941.378 | **6.7352×** | 6.7352× |
| `prefill_b8_t512` | 130.834 | **128.176** | 931.018 | **7.2441×** | 7.2441× |
| `decode_b1_ctx512` | 4.061 | **3.668** | 16.582 | **4.5042×** | 4.2026× |
| `decode_b32_ctx256` | 7.955 | **7.300** | 46.138 | **6.3209×** | 6.3209× |
| **Geomean (4 dev)** | 5.6467× | — | — | **6.1050×** | **6.0001×** |

### Accuracy & Stress Gates (strict limits: dev Top-1 ≥ 0.9854 / ≤24 misses, mean KL ≤ 0.00174; B32 stress ≤44 misses / 3,072, mean KL ≤ 0.00174)

| Variant | `dev` (1,712) | `s32_810` (3,072) | `s32_1234` (3,072) | `s32_2025` (3,072) | `b1_stress` (1,024) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `compact21` (ref) | 0.001719 (21) | 0.001647 (36) | — | — | 0.003333 (17) | PASS |
| **`stage28_w4_dn_fp10`** | **0.001733 (22)** | **0.001715 (42)** | **0.001707 (41)** | **0.001714 (39)** | **0.003801 (21)** | **PASS** |
| `stage28_w5_k512_dn_fp10` | 0.001716 (22) | 0.001715 (42) | 0.001707 (41) | 0.001714 (39) | 0.003783 (21) | PASS (random_eval KL < 0.0062) |
| `stage28_w4_dn_fp12` | 0.001702 (23) | 0.001590 (41) | 0.001552 (40) | 0.001571 (44) | 0.003801 (21) | PASS (full FP16 range, zero `ebias`) |
| `stage28_w5_k1024_dngt_fp12` | 0.001710 (23) | 0.001590 (41) | 0.001552 (40) | 0.001571 (44) | 0.004253 (16) | PASS (s1 beats W8) |
| `stage28_w5_k1024_dngt_fp10` | 0.001742 (22) | 0.001715 (42) | 0.001707 (41) | 0.001714 (39) | 0.004253 (16) | FAIL (dev KL +0.000002) |

Caveat noted honestly: `W4g64 k=2048` LM head has uniform-random-token `random_eval` KL `0.01270` (> 0.01) though all real-text sets are `0.00177–0.00312`; if strict uniform-random resilience is preferred, `stage28_w5_k512_dn_fp10` keeps `random_eval` KL at `0.00616 (< 0.01)` and passes every gate (`dev=0.001716`). Similarly, `stage28_w4_dn_fp12` removes the per-head exponent window `ebias` entirely while retaining better-than-FP16 KL (`0.001552–0.001590`). On 256-step B32 decode (8 flushes), `stage28_w4_dn_fp10` saturated at most 1 element out of 151M per flush (`[0, 0, 0, 1, 0, 0, 0, 0]`, `eb` min/max/mean `1/4/1.15`).

### Paired Interleaved & Competition-Shape Timings (`stage28_w4_dn_fp10` vs `compact21`)

| Shape | `compact21` ms | `stage28_w4_dn_fp10` ms | Speedup | Wins |
| --- | ---: | ---: | ---: | ---: |
| `1x4096x0` | 145.150 ± 1.500 | 141.500 ± 0.734 | **1.0258×** | 6/6 |
| `8x512x0` | 128.842 ± 0.566 | 129.487 ± 0.821 | 0.9950× | 3/6 |
| `8x4096x0` | 1096.927 ± 1.953 | 1097.702 ± 2.160 | 0.9993× | 2/6 |
| `1x512x32` | 129.859 ± 0.136 | 117.253 ± 0.093 | **1.1075×** | 6/6 |
| `1x4096x32` | 134.808 ± 0.247 | 122.072 ± 0.095 | **1.1043×** | 6/6 |
| `32x256x32` | 261.426 ± 0.136 | 241.398 ± 0.032 | **1.0830×** | 6/6 |
| `64x1024x32` (cooled single-model) | 415.273 ± 0.216 | 383.795 ± 0.401 | **1.0820×** | — |

Raw JSON: [paired25_stage28_w4_dn_fp10.json](results/paired25_stage28_w4_dn_fp10.json), [b64_single.json](results/b64_single.json), [stage28_acc.json](results/stage28_acc.json).

### All 5 Kernel Correctness Suites (58/58 Passed)
- `conv1d_prefill`: 10/10, **26.00×**
- `conv1d_decode`: 11/11, **4.20×**
- `gdn_prefill`: 10/10, **15.39×**
- `gdn_decode`: 11/11, **5.00×**
- `gated_rmsnorm`: 16/16, **6.63×**

## Retained Changes (and Measured Basis)
1. **`__ldcs` + `__ldg` in `w6a16_g128_lm_gemv_kernel`**: bit-exact, +5.5% BW (`149.8 → 158.1 GB/s`, [w6_ldcs25.json](results/w6_ldcs25.json)).
2. **`rerank25_fast.cu` (`w8_margin = 3.5` for `B >= 3`)**: bit-exact vs original (`maxDiff = 0.0000`), fixes 7,760-barrier overflow bug (49–157× faster isolated, [rerank25_fast.json](results/rerank25_fast.json)).
3. **`W4g64` LM head + histogram-capped exact reranker (`k=2048`) + `W6g64` `down_proj` at `B=1`**: `135.1 MB` vs `194.7 MB` LM head, distribution-invariant cap ([w5_lm25.json](results/w5_lm25.json)), **1.1075×** on `1x512x32` and **1.1043×** on `1x4096x32` (6/6 wins).
4. **Fused GDN `BT=16` epilogue for `B=1, T>=512`** (`should_use_fused_gdn_q8`): **1.0258×** on `1x4096x0` (6/6 wins), zero accuracy loss (improved `b1_stress` 22→21).
5. **`W8A16 M=32` row-major coalesced `32x64_w4_s3` (strictly `16 < M <= 32`)**: **−2.4 to −3.1 ms / 32 steps** (12/12 wins in paired Stage 26 runs vs `nom32rm` 0.9984×); `M=4096 MLP s3` (`−0.58 ms` interleaved) and `M<=64 MLP 64x128_w8_s2` (0 spills vs 2).
6. **Scale-free `FP10 E4M5` `win32` `S0` state (`B >= 32`) with coalesced full-row `flush`** ([s0_fp10_win32.cu](s0_fp10_win32.cu)): exploits the 35× heavy tail of `S0` (`max=12.05`, `p99.9=0.345`) with 1-byte per-head `ebias` (zero `sc` arrays/amax reductions), shrinking `S0` from `302.0 MB → 188.75 MB` at B32 (`604 → 377.5 MB` at B64). Fixing `flush` from `vx=tid&3` (4× sector-waste RMW) to `vx=tid&15` (`__half` shared `s_wk/s_wu`, `__stcs`) cut `flush` from **14.095 ms → 5.849 ms (2.41×)** and `fp12` flush from **9.358 ms → 6.053 ms (1.55×)**, delivering **261.4 → 241.4 ms (1.0830×, 6/6 wins)** on `32x256x32` and **415.3 → 383.8 ms (1.0820×)** on `64x1024x32`.

## Rejected Experiments (and Why)
- **Non-interleaved `gemm_tune25.py` prefill tile changes**: clock drift fooled `MLP M=4096 g4` (`1.388 ms` non-interleaved vs `1.603 ms` interleaved vs `1.590 ms` `s3_g8`); reverted.
- **`kkt_solve_16_bf16_launch` inside `fused_bt16`**: 0.26–0.40 ms slower across `B1 T4096`, `B8 T512`, `B2 T2048` in [m32_bw_probe.py](m32_bw_probe.py).
- **`gdn_mega_win32_b64` warp shuffle**: shifted `s32` misses 36→43.
- **`layers.3,7` BF16 `qkv` prefill** (`attn37_qkv_bf16`): pushed `s32` misses 36→50 ([stage26_acc.json](results/stage26_acc.json)).
- **`w8a8` at `B=32`**: pushed `dev` KL to `0.001766 (27)` and `s32` KL to `0.001832 (37)`.
- **`W6g64` `out_proj`/`o_proj` at `B=1`**: jumped `b1_stress` KL from `0.004407 → 0.005143`.
- **Uniform `INT8`/`INT9`/`INT10` `S0` and `FP8 E4M3`/`E5M2` `S0`**: heavy-tailed `S0` (`max=12.05`, `p99.9=0.345`) caused `FP8` and `INT8` to fail strict KL, and `stage27_w4_dn_i10` hit `810=48/44` misses ([s0_i8_probe.json](results/s0_i8_probe.json), [s0_nbits_probe.json](results/s0_nbits_probe.json)).
- **`m32_rowmaj` extended to `M=64`**: slowed `B64 ctx1024` by 2.65 ms; fixed to strictly `16 < M <= 32`.
- **Earlier rejections**: 28-CTA fused B1 `gu_swiglu`, `kkt_solve_64`, `gdn_mega_fp16_b1` warp shuffle, Triton inline `conv+gdn`, `w8a16` factoring `ws` outside `tl.dot`.

## Pending / Next Steps (for L4 & 7×)
1. Authorize and run `modal_eval.py` on a real **NVIDIA L4 (58 SMs)** comparing `compact21`, `stage28_w4_dn_fp10`, `stage28_w5_k512_dn_fp10`, and `stage28_w4_dn_fp12` (including `B64 ctx1024` and `B1 ctx4096`).
2. Add **Tensor-Core `mma.sync.m16n8k16`** to `gdn_win32_flush_all18_fpn_kernel` (cuts remaining scalar rank-32 outer product from `5.85 ms → ~3.3 ms`) and **2-pass Split-T** for `B=1, T=4096` GDN prefill (especially critical on 58-SM L4 where 16 CTAs leave 42 SMs idle!).
3. Add dynamic `eb` update on `flush` in `s0_fp10_win32.cu` if deploying `fp10` for arbitrarily long decode streams, or prefer `stage28_w4_dn_fp12` (zero `ebias`, full FP16 dynamic range).
4. Git note: `ada-lab/.git` is a worktree pointer referencing a path outside the sandbox; commit validated files (`experiments/build_stage28.py`, `experiments/s0_fp10_win32.cu`, `experiments/STAGE28_REPORT.md`, and selected JSONs) once outside the sandbox or authorized.
