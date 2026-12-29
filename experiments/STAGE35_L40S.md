# Stage 35 L40S 2x2 Ablation Report — Experimental (`s35_comb` Additive `+0.36%` 5-Scored / `+0.48%` 4-Dev Paired, `7/7` Gate PASS, `< 10x`)

> **Status — Experimental Only (Canonical `my_submission/` Untouched, No Promotion):** Inside the single authorized Modal **`NVIDIA L40S`** session (`ap-hd0eZA95XVX8ntSwSSCx9l`, `timeout=1200`, `retries=0`, ONE remote call total, `545.6 s` wall, `runner_returncode=0`, `errors={}`), all 4 variants of the Stage 35 2x2 ablation built from exact committed [experiments/stage34_candidate/](stage34_candidate/) (`7d1fdc1`) passed **58/58 kernel checks** and **7/7 accuracy groups** (`>= 98.40%` tie-aware top-1 and mean KL `<= 0.005` on each group) with **0 miss changes** and KL differences `< 2e-7` across all 7 groups.
>
> - **Both changes are small, real, orthogonal wins on their target paths:**
>   1. **`gemm128`** (`128x128_w8_s3` in `w8a8_i8_row_gemm` for aligned `1024 <= M <= 8192`): `-0.388 ms` (`1.0153x`, `5/5`) on `1x4096x0` and `-0.110 ms` (`1.0053x`, `pair_ratio_med=1.0155x`, `5/5`) on `8x512x0` in `s35_s34_base -> s35_gemm128`; in `evaluate.py` submission latencies, `prefill_b1_t4096` dropped `25.630 -> 25.071 / 25.039 ms` (`-0.559 / -0.591 ms`) and `prefill_b8_t512` dropped `20.704 -> 20.192 / 20.173 ms` (`-0.512 / -0.531 ms`).
>   2. **`fg256`** (FP12 Win32 all18 flush grid cap `512 -> 256` in `gdn_win32_flush_all18_fp12_launch`): `-0.377 ms` (`1.0045x`, `5/5`) and `-0.422 ms` (`1.0051x`, `4/5`) on `32x256x32`, and `-0.274 ms` (`1.0022x`, `4/5`) and `-0.278 ms` (`1.0022x`, `4/5`) on `64x1024x32` across the two factorial arms; in `evaluate.py`, `decode_b32_ctx256` dropped `2.561 / 2.559 -> 2.554 / 2.550 ms/step`.
> - **Combined (`s35_s34_base -> s35_comb`):** paired `4-dev = 1.004828x` (`pair_ratio_med=1.006311x`), `5-scored = 1.003579x` (`pair_ratio_med=1.004954x`), `7-shape = 1.004404x` (`pair_ratio_med=1.005456x`), with `32x256x32` improving `-1.080 ms` (`1.0130x`, `5/5`).
> - **`> 10x` was NOT reached** (raw in-session `evaluate.py` geomeans: `s35_s34_base=8.905924x`, `s35_gemm128=8.952147x`, `s35_comb=8.766545x`, `s35_fg256=8.737810x` — see Section 3 for the eager-baseline drift disclosure). No projections are made. No promotion to `my_submission/`.

> **GPU & Environment Distinction:** This report covers **ONLY** Modal **`NVIDIA L40S`** (`142 SMs`, `45,508.6 MiB`, `96.0 MB L2`, `sm_89`, driver `620.70.10`, container `CUDA Version 13.0.2`, `nvcc 13.0`, `torch 2.14.0+cu130`, `cuda 13.0`, `triton 3.8.0`) — **NOT** NVIDIA L4 and **NOT** local RTX 4050. Separate local-only RTX Stage 35 work was not accessed or modified.

Raw evidence & scripts (exclusive Stage 35 cloud paths):
- Raw Modal L40S JSON: [l40s_stage35.json](results/stage35_l40s/l40s_stage35.json)
- Live Modal log: [modal_l40s.log](results/stage35_l40s/modal_l40s.log)
- Progress log: [PROGRESS.md](results/stage35_l40s/PROGRESS.md)
- Builder / runner / Modal entrypoint: [build_s35_cloud.py](build_s35_cloud.py), [l40s_s35_runner.py](l40s_s35_runner.py), [modal_s35_l40s.py](modal_s35_l40s.py)
- Build manifest & variants (gitignored/build output): `experiments/.build/s35_cloud/`

## 1. Research Motivations

- **Shape-tuned fused INT8 tile dispatch:** [arXiv:2606.14598](https://arxiv.org/abs/2606.14598) motivates shape-tuned fused INT8 kernel selection; here, Stage 34's L40S microbench (`l40s_stage34.json`) directly showed `i8r_128x128_w8` (`num_stages=3`) beating `64x128_w4` and `128x64_w4` on all 4 `M=4096` shapes (`8192x1024`: `0.2560 -> 0.2427 ms`, `5120x1024`: `0.1638 -> 0.1587 ms`, `1024x2048 r=1`: `0.0809 -> 0.0737 ms`, `1024x3584 r=1`: `0.1101 -> 0.1039 ms`) while losing heavily at `M=32768`.
- **DeltaLog deferred merge (already present):** [arXiv:2608.15533](https://arxiv.org/abs/2608.15533) motivates the deferred-merge concept already implemented in `s0_fp10_win32.cu` (FP12 base checkpoint + 32-step window buffers flushed via rank-32 Tensor-Core `mma.sync`). Stage 35 tests only capping the `gdn_win32_flush_all18_fp12_launch` grid at `256` instead of `512`, after Stage 34's L40S microbench showed `grid512` regressed `17%` vs `grid256` (`B=32: 0.9232 vs 1.0829 ms`, `B=64: 1.8417 vs 2.1555 ms`).
- **Persistent GDN / split `d_v` (`sm_100` context only):** [arXiv:2611.36424](https://arxiv.org/abs/2611.36424) explores persistent GDN with split `d_v` targeting `sm_100` (Blackwell) rather than directly portable to Ada `sm_89`; credited here as architectural context only, not implemented.

*(Citations credit the conceptual motivation only; no unverified figures from those papers are quoted or claimed.)*

## 2. Exact 2x2 Ablation Design & Verified Diffs

Base source: exact committed [experiments/stage34_candidate/](stage34_candidate/) (`git diff 7d1fdc1 -- experiments/stage34_candidate/` empty; 17 `.py`/`.cu` files per variant, zero prebuilt artifacts uploaded).

| Variant | Changed files | `gemm128` (`1024<=M<=8192`) | `fp10_cap` | `fp12_cap` | `sm_89` `s0` hash12 |
|---|---|---:|---:|---:|---|
| `s35_s34_base` | *(none — exact Stage 34)* | `False` | `512` | `512` | `012782589a2c` |
| `s35_gemm128` | `quant_gemm.py` | `True` | `512` | `512` | `012782589a2c` |
| `s35_fg256` | `s0_fp10_win32.cu` | `False` | `512` | `256` | `1e65858a9e51` |
| `s35_comb` | `quant_gemm.py`, `s0_fp10_win32.cu` | `True` | `512` | `256` | `1e65858a9e51` |

Exact unified diffs generated by [build_s35_cloud.py](build_s35_cloud.py):

```diff
--- s35_s34_base/quant_gemm.py
+++ s35_gemm128/quant_gemm.py (and s35_comb/quant_gemm.py)
@@ -205,6 +205,8 @@
     N = b_q.shape[0]
     if M <= 64:
         BM, BN, nw, ns = 32, 64, 4, 3
+    elif 1024 <= M <= 8192 and N >= 128 and (M % 128 == 0) and (N % 128 == 0) and (K % 128 == 0):
+        BM, BN, nw, ns = 128, 128, 8, 3
     elif N >= 5120:
         BM, BN, nw, ns = 64, 128, 4, 3
     elif M >= 8192 and N >= 2048:
```

```diff
--- s35_s34_base/s0_fp10_win32.cu
+++ s35_fg256/s0_fp10_win32.cu (and s35_comb/s0_fp10_win32.cu)
@@ -669,7 +669,7 @@
 ) {
     const int total_bh = n_gdn * B * 16;
     if (total_bh <= 0) return 0;
-    const int grid = (total_bh < 512) ? total_bh : 512;
+    const int grid = (total_bh < 256) ? total_bh : 256;
     gdn_win32_flush_all18_fpn_mma_kernel<12><<<static_cast<unsigned int>(grid), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
```

Preflight verified (CPU-only, zero local GPU used): syntax compilation of 31 `.py` files, 29-shape `w8a8_i8_row_gemm` dispatch unit test (confirming exact `128x128 w8 s3 EVEN_MN=True` for aligned `1024 <= M <= 8192, N >= 128` and safe fallback to exact Stage 34 tiles for `M=512, 1023, 1025, 4097, 8193, 32768, 65536`, `N=64, 127, 1025`, and `K=1025`), `gdn_win32_flush_all18_fp10_launch` unchanged at `512`, `modal_s35_l40s.py` constraints (`gpu="L40S"`, `timeout=1200`, `retries=0`, 1 `.remote(` call), and clean upload list (`evaluate.py`, `gdnbench/` 12 `.py`, `data/` 3 files, `experiments/heldout32.json`, `l40s_s35_runner.py`, and 4 clean 17-file variant dirs).

Runtime module audit inside `l40s_s35_runner.py` confirmed unique `sys.modules` + `sys.path` isolation, distinct `backbone.__init__.__globals__`, `w8a8_i8_row_gemm`, and `ctypes.CDLL` `_sf_lib` objects for every loaded pair, exact AST `has_128_rule` check, exact `quant_gemm.py` SHA-256 (`382b1123c374` vs `1d576f73b5ba`), and exact `gdnbench/cuda.py` `<hash12>` match on the loaded `.so` (`012782589a2c` for `fp12_cap=512` vs `1e65858a9e51` for `fp12_cap=256`).

## 3. Official Full `evaluate.py` Results on Modal `NVIDIA L40S` (Private Weights, 58/58 Cases PASS)

All 4 variants ran inside the same Modal `NVIDIA L40S` session (`shared_weights=False`, `own_backbone=True`, `5/5` kernels, `58/58` cases PASS on every build; `s35_s34_base` ran first in `101.8 s`, then `73.7 s`, `68.2 s`, `68.1 s`):

| Variant | `prefill_b1_t4096` (`base`) | `prefill_b8_t512` (`base`) | `decode_b1_ctx512` (`base`) | `decode_b32_ctx256` (`base`) | **Raw Geomean** | vs `base` raw | `dev` (1,712) |
|---|---:|---:|---:|---:|---:|---:|---|
| `s35_s34_base` | `25.630 ms` (`8.8366x`, `226.788`) | `20.704 ms` (`8.3571x`, `172.924`) | `1.286 ms` (`12.7041x`, `16.253`) | `2.561 ms` (`6.7055x`, `17.293`) | `8.905924x` | `0.00%` | `20` (`0.002053`) |
| `s35_comb` | **`25.039 ms`** (`9.0603x`, `226.558`) | **`20.173 ms`** (`8.5753x`, `172.987`) | `1.274 ms` (`11.9281x`, **`15.151`**) | `2.554 ms` (`6.3731x`, **`16.189`**) | `8.766545x` | `-1.57%` | `20` (`0.002053`) |
| `s35_gemm128` | `25.071 ms` (`9.0268x`, `226.156`) | `20.192 ms` (`8.5808x`, `173.015`) | `1.275 ms` (`12.6561x`, `16.149`) | `2.559 ms` (`6.5516x`, `16.973`) | **`8.952147x`** | `+0.52%` | `20` (`0.002053`) |
| `s35_fg256` | `25.368 ms` (`8.8902x`, `225.800`) | `20.575 ms` (`8.3854x`, `172.684`) | **`1.270 ms`** (`12.0853x`, **`15.309`**) | **`2.550 ms`** (`6.4702x`, **`16.349`**) | `8.737810x` | `-1.89%` | `20` (`0.002053`) |

> **Honest eager-baseline drift disclosure:** In `s35_comb` and `s35_fg256`, the eager PyTorch `decode_b1_ctx512` and `decode_b32_ctx256` baselines ran `~0.94–1.10 ms` faster (`15.151–15.309` and `16.189–16.349 ms` vs `16.149–16.253` and `16.973–17.293 ms` in `s35_s34_base` / `s35_gemm128`). Submission latency of `s35_comb` was actually **faster than `s35_s34_base` on all 4 scenarios** (`-0.591 ms`, `-0.531 ms`, `-0.012 ms/step`, `-0.007 ms/step`). Therefore use the drift-free paired table (Section 4) for causal conclusions. Note that `s35_s34_base` reproduced Stage 34's `s34_i8r_e8_ns_n1024` latencies closely (`25.630/20.704/1.286/2.561` vs Stage 34's `25.597/20.841/1.293/2.560 ms`, `8.905924x` vs `8.754120x` where Stage 34's `d1` baseline ran `15.226 ms`).

Standalone kernel speedups (`10/10`, `11/11`, `10/10`, `11/11`, `16/16` = `58/58` PASS on all 4):
- `s35_s34_base`: `conv1d_pre 23.49x`, `conv1d_dec 4.32x`, `gdn_pre 17.91x`, `gdn_dec 4.67x`, `gated_rms 6.10x`
- `s35_comb`: `conv1d_pre 23.45x`, `conv1d_dec 4.39x`, `gdn_pre 17.88x`, `gdn_dec 4.72x`, `gated_rms 6.15x`
- `s35_gemm128`: `conv1d_pre 23.49x`, `conv1d_dec 4.32x`, `gdn_pre 17.88x`, `gdn_dec 4.69x`, `gated_rms 6.09x`
- `s35_fg256`: `conv1d_pre 23.50x`, `conv1d_dec 4.32x`, `gdn_pre 17.98x`, `gdn_dec 4.67x`, `gated_rms 6.20x`

## 4. Paired Interleaved Timing on Modal `NVIDIA L40S` (Full 2x2 Factorial, 5 Scored + 2 Dev Shapes)

`warmup=2`, `reps=5` (`reps=4` for `8x4096x0`), alternating execution order per iteration. Unrelated microbenches were skipped. `s35_s34_base_vs_s35_comb` ran first. `sp = base_med / cand_med`; `pmed` = median of per-iteration `b / c` ratios.

| Shape | `base -> comb` (ms, sp, w/t/l) | `base -> gemm128` *(iso tile)* | `base -> fg256` *(iso flush)* | `fg256 -> comb` *(tile \| fg256)* | `gemm128 -> comb` *(flush \| g128)* |
|---|---|---|---|---|---|
| `1x4096x0` *(scored)* | `25.636±0.225 -> 25.353±0.023` (`1.0112x`, `pmed 1.0137x`, 5/0/0) | `25.706±0.019 -> 25.318±0.152` (`1.0153x`, `pmed 1.0150x`, 5/0/0) | `26.357±0.054 -> 26.236±0.063` (`1.0046x`, `pmed 1.0018x`, 3/0/2) | `25.794±0.153 -> 25.508±0.098` (`1.0112x`, `pmed 1.0091x`, 4/0/1) | `25.168±0.144 -> 25.264±0.068` (`0.9962x`, `pmed 1.0004x`, 3/0/2) |
| `8x512x0` *(scored)* | `20.968±0.034 -> 21.068±0.197` (`0.9953x`, `pmed 0.9981x`, 2/0/3) | `20.860±0.039 -> 20.749±0.252` (`1.0053x`, `pmed 1.0155x`, 5/0/0) | `21.624±0.085 -> 21.675±0.026` (`0.9977x`, `pmed 0.9950x`, 1/0/4) | `21.381±0.059 -> 21.318±0.149` (`1.0029x`, `pmed 1.0010x`, 3/0/2) | `20.623±0.076 -> 20.557±0.034` (`1.0032x`, `pmed 1.0013x`, 3/0/2) |
| `8x4096x0` *(scored)* | `195.231±0.397 -> 194.611±0.191` (`1.0032x`, `pmed 1.0033x`, 3/0/1) | `196.248±0.195 -> 196.251±0.332` (`1.0000x`, `pmed 0.9985x`, 1/0/3) | `197.570±0.198 -> 197.330±0.054` (`1.0012x`, `pmed 1.0012x`, 3/0/1) | `197.751±0.266 -> 197.656±0.076` (`1.0005x`, `pmed 1.0011x`, 2/0/2) | `198.477±0.279 -> 198.668±0.111` (`0.9990x`, `pmed 0.9990x`, 2/0/2) |
| `1x512x32` *(dev)* | `39.862±0.036 -> 39.863±0.010` (`1.0000x`, `pmed 0.9999x`, 2/0/3) | `39.912±0.010 -> 39.929±0.026` (`0.9996x`, `pmed 0.9999x`, 1/0/4) | `39.870±0.032 -> 39.884±0.022` (`0.9997x`, `pmed 0.9997x`, 0/1/4) | `39.903±0.032 -> 39.876±0.026` (`1.0007x`, `pmed 1.0006x`, 4/0/1) | `39.898±0.036 -> 39.889±0.034` (`1.0002x`, `pmed 1.0002x`, 4/1/0) |
| `1x4096x32` *(scored)* | `42.695±0.026 -> 42.450±0.018` (`1.0058x`, `pmed 1.0071x`, 5/0/0) | `42.768±0.067 -> 42.404±0.057` (`1.0086x`, `pmed 1.0086x`, 5/0/0) | `42.994±0.020 -> 42.977±0.021` (`1.0004x`, `pmed 1.0007x`, 4/0/1) | `42.971±0.040 -> 42.505±0.120` (`1.0110x`, `pmed 1.0088x`, 5/0/0) | `42.459±0.143 -> 42.477±0.105` (`0.9996x`, `pmed 0.9993x`, 2/0/3) |
| `32x256x32` *(dev)* | `84.115±0.087 -> 83.035±0.022` (`1.0130x`, `pmed 1.0136x`, 5/0/0) | `84.231±0.111 -> 83.587±0.050` (`1.0077x`, `pmed 1.0080x`, 5/0/0) | `84.309±0.103 -> 83.932±0.018` (`1.0045x`, `pmed 1.0058x`, 5/0/0) | `84.223±0.117 -> 83.144±0.027` (`1.0130x`, `pmed 1.0127x`, 5/0/0) | `83.780±0.089 -> 83.358±0.014` (`1.0051x`, `pmed 1.0016x`, 4/0/1) |
| `64x1024x32` *(scored)* | `124.111±0.305 -> 123.792±0.307` (`1.0026x`, `pmed 1.0026x`, 3/0/2) | `124.216±0.093 -> 124.281±0.096` (`0.9995x`, `pmed 0.9988x`, 1/0/4) | `124.320±0.255 -> 124.045±0.007` (`1.0022x`, `pmed 1.0022x`, 4/0/1) | `124.047±0.078 -> 124.007±0.056` (`1.0003x`, `pmed 1.0003x`, 3/1/1) | `124.394±0.103 -> 124.117±0.154` (`1.0022x`, `pmed 1.0023x`, 4/0/1) |
| **4-dev geomean** | `1.004828x` (`pmed 1.006311x`) | `1.006973x` (`pmed 1.009583x`) | `1.001605x` (`pmed 1.000580x`) | `1.006942x` (`pmed 1.005843x`) | `1.001172x` (`pmed 1.000875x`) |
| **5-scored geomean** | `1.003579x` (`pmed 1.004954x`) | `1.005727x` (`pmed 1.007247x`) | `1.001216x` (`pmed 1.000177x`) | `1.005170x` (`pmed 1.004061x`) | `1.000053x` (`pmed 1.000463x`) |
| **7-shape geomean** | `1.004404x` (`pmed 1.005456x`) | `1.005130x` (`pmed 1.006302x`) | `1.001462x` (`pmed 1.000912x`) | `1.005641x` (`pmed 1.004799x`) | `1.000793x` (`pmed 1.000587x`) |

`4-dev` = `(1x4096x0, 8x512x0, 1x512x32, 32x256x32)`; `5-scored` = `(1x4096x0, 8x512x0, 8x4096x0, 1x4096x32, 64x1024x32)`.

### Key Observations & Honest Caveats
1. **`32x256x32` additivity:** `s35_comb` saved **`-1.080 ms` (`5/5`)** vs `s35_s34_base`, closely matching the sum of isolated `gemm128` (`-0.644 ms`, `5/5`) and `fg256` (`-0.377 ms`, `5/5`).
2. **Prefill-to-decode carryover observation (caveat):** `w8a8_i8_row_gemm` is called **only inside `_prefill_chunk`** (never inside `_decode_step_body`). Yet in the paired harness (where `m.prefill` runs immediately before `torch.cuda.synchronize(); e0.record()`), `gemm128` produced `15/15` wins on `1x4096x32` (`-0.365 / -0.466 ms`) and `15/15` wins on `32x256x32` (`-0.644 / -1.079 ms`), while remaining flat on `1x512x32` (`M=512`) and `64x1024x32` (`M=65536`). A similar carryover appeared in Stage 34's `s34_g128_nt_ns_vs_s34_i8r_nt_ns_n1024` (`64x1024x32`: `-1.269 ms`, `5/5`). By contrast, inside `evaluate.py`'s `_paired_decode` (which alternates eager baseline between steps), `s35_gemm128` was nearly flat on `decode_b32_ctx256` (`2.561 -> 2.559 ms/step`, `-0.002 ms/step`) while `s35_fg256` improved `-0.011 ms/step` (`2.561 -> 2.550 ms/step`). Therefore the `gemm128` gains on `1x4096x32` and `32x256x32` paired decode should **not** be attributed to faster decode arithmetic; they likely reflect post-prefill L2/power/clock state carryover (not isolated here).
3. **`8x512x0` noise in `base -> comb`:** Raw `s35_comb` times on `8x512x0` were `[21.395, 21.068, 21.076, 20.871, 20.705]` vs base `[20.964, 21.028, 21.007, 20.934, 20.968]` (`0.9953x`, `2/5` due to iter 0 spike `21.395 ms`), whereas `base -> gemm128` won `5/5` (`20.860 -> 20.749 ms`, `pair_ratio_med=1.0155x`), `fg256 -> comb` was `1.0029x` (`3/5`), and `evaluate.py` `prefill_b8_t512` was `20.173 ms` (`s35_comb`) / `20.192 ms` (`s35_gemm128`) vs `20.704 ms` (`s35_s34_base`).
4. **`fg256` matches Stage 34's microbench:** `64x1024x32` improved `-0.274 ms` (`base -> fg256`, `4/5`) and `-0.278 ms` (`gemm128 -> comb`, `4/5`), consistent with Stage 34's `B=64` isolated flush microbench (`2.1555 -> 1.8417 ms`, `-0.314 ms`). `32x256x32` improved `-0.377 / -0.422 ms` (`5/5` and `4/5`; `evaluate.py` `decode_b32_ctx256` moved `-0.007 / -0.011 ms/step`, i.e., `-0.22 / -0.35 ms` over 32 steps).
5. **Untargeted shapes stayed neutral:** `8x4096x0` (`M=32768 > 8192`) was `1.0000x` (`base -> gemm128`) and `1.0005x` (`fg256 -> comb`); `1x512x32` (`M=512 < 1024`) was `0.9996x–1.0007x` across all 5 pairs.

## 5. 7-Group Accuracy Gate & Extra Long-Context Parity (Modal `NVIDIA L40S`)

Hard gate: tie-aware top-1 `>= 0.984` (`<= 16/1024`, `<= 49/3072`) AND mean KL `<= 0.005` on **each** of the 7 independent groups.

| Variant | `dev` (1,712) | `b1_stress` (1,024) | `b1_stress_2` (1,024) | `s32_810` (3,072) | `s32_1234` | `s32_2025` | `s32_31415` | `s32` tot / KL | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s35_s34_base` | `20` (`0.002053`) | `15` (`0.002899`) | `7` (`0.002385`) | `44` (`0.002283`) | `24` (`0.002181`) | `48` (`0.002288`) | `36` (`0.002218`) | `152/12288` / `0.002243` | **7/7 PASS** |
| `s35_comb` | `20` (`0.002053`) | `15` (`0.002898`) | `7` (`0.002385`) | `44` (`0.002283`) | `24` (`0.002181`) | `48` (`0.002288`) | `36` (`0.002218`) | `152/12288` / `0.002243` | **7/7 PASS** |
| `s35_gemm128` | `20` (`0.002053`) | `15` (`0.002899`) | `7` (`0.002385`) | `44` (`0.002283`) | `24` (`0.002181`) | `48` (`0.002288`) | `36` (`0.002218`) | `152/12288` / `0.002243` | **7/7 PASS** |
| `s35_fg256` | `20` (`0.002053`) | `15` (`0.002899`) | `7` (`0.002385`) | `44` (`0.002283`) | `24` (`0.002181`) | `48` (`0.002288`) | `36` (`0.002218`) | `152/12288` / `0.002243` | **7/7 PASS** |

Exact deltas vs `s35_s34_base`: **0 miss changes** on every group for all 3 variants; max `|delta KL|` was `1.51e-7` (`s35_comb` `b1_stress_2`). Thin margins remain unchanged: `s32_2025 = 48/3072 = 98.4375%` (1-miss margin) and `b1_stress = 15/1024 = 98.5352%` (1-miss margin).

Extra long-context parity vs BF16 reference (all 4 variants **identical**, all finite):

| Variant | `1x4096+32` (`n=33`) | `8x512+8` (`n=72`) | `1x1024+8` (`n=9`) |
|---|---|---|---|
| `s35_s34_base` | `0/33` (`1.81e-6`) | `1/72` (`0.001983`) | `1/9` (`0.003825`) |
| `s35_comb` | `0/33` (`1.81e-6`) | `1/72` (`0.001983`) | `1/9` (`0.003825`) |
| `s35_gemm128` | `0/33` (`1.81e-6`) | `1/72` (`0.001983`) | `1/9` (`0.003825`) |
| `s35_fg256` | `0/33` (`1.81e-6`) | `1/72` (`0.001983`) | `1/9` (`0.003825`) |

*(Note: on L40S, `1x1024+8` recorded `1/9` with mean KL `0.003825 <= 0.005`, lower than Stage 34's RTX 4050 `1/9` / `0.005803` probe; `n=9` remains a small diagnostic sample.)*

## 6. Conclusion & Reproducibility

- Both isolated changes (`gemm128` and `fg256`) are validated on L40S as **accuracy-neutral (`0` miss delta, `< 2e-7` KL delta across 7/7 groups)** and **small positive speedups** on their target paths (`~-0.5 ms` on `M=4096` `evaluate.py` prefill from `gemm128`; `~-0.27 to -0.42 ms` on `B=32/64` paired 32-step decode from `fg256`; `s35_comb` delivers `1.004828x` 4-dev / `1.003579x` 5-scored / `1.004404x` 7-shape paired vs `s35_s34_base`, and `-0.591 / -0.531 ms` on `p1/p8` in `evaluate.py`).
- **Did NOT reach `> 10x`** and did **NOT** widen the 1-miss margins on `s32_2025` (`48/3072`) or `b1_stress` (`15/1024`). Canonical `my_submission/` remains untouched (no promotion).
- Exact cloud session already executed once — **do NOT re-run**: `modal run experiments/modal_s35_l40s.py` (`ap-hd0eZA95XVX8ntSwSSCx9l`).
- Next high-ROI targets (beyond these 2 tiny fixes) would require larger prefill/decode kernel changes (e.g., `B=1` decode weight bandwidth / `w6`, `conv1d_prefill`/`gdn_prefill` `8x512`, or `M=4096/32768` fused epilogue / tile tuning) plus accuracy-margin improvements for `s32_2025` and `b1_stress`.
