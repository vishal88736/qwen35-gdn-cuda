# Stage 32 Validation Report — Experimental / Held Back (Not Release-Ready)

Base / restored canonical source: frozen Stage 31 commit `090a69d` (`ada-lab/my_submission/` restored to `090a69d` in a follow-up commit).
Experimental Stage 32 candidate (`s32_cand_nt`): commit `04dde2d`, preserved on local branch `perf/stage32-l40s-experimental` and retrievable via `git archive 04dde2d:my_submission`.

> **HOLD / NOT RELEASE-READY:** Because the hard per-group gate requires **>= 98.40% top-1 and mean KL <= 0.005 on EACH of the 7 groups**, **neither Stage 32 nor the frozen Stage 31 fallback is release-ready.** On Modal `NVIDIA L40S` (`torch 2.14.0+cu130`), **both** Stage 32 candidates (`s32_cand_nt` and `s32_cand_e8_nt`) failed `s32_810` (`50/3072 = 98.37%`), so Stage 32 is **held back as experimental and NOT promoted**. Stage 31 (`090a69d`) also fails the gate locally (`b1_stress_2 = 29/1024 = 97.17%`) and on L40S (`b1_stress = 21/1024 = 97.95%`, `b1_stress_2 = 19/1024 = 98.14%`, `s32_810 = 50/3072 = 98.37%`).

`my_submission/score.json`, `my_submission/docs/`, `evaluate.py`, `gdnbench/`, `data/`, `l4_scoring_probe.py`, previous results, and `experiments/heldout32.json` were left untouched. No PDFs were generated. No push was performed.

> **GPU distinction:** Local runs used **NVIDIA GeForce RTX 4050 Laptop GPU** (6 GiB, `sm_89`, Torch `2.16.0+cu132`, Triton `3.9.0`). The single authorized Modal session (`ap-eRGSJ2ihVT7dHL01v1tB8d`, `timeout=1200`, `retries=0`, `374.7 s` wall) ran on **`NVIDIA L40S`** (142 SMs, 45.5 GiB, 96 MB L2, `sm_89`, Torch `2.14.0+cu130`, CUDA `13.0`, Triton `3.8.0`) — **NOT** NVIDIA L4 (24 GiB, 58 SMs). No L4 result is claimed.

## 1. Summary of Experimental Stage 32 Changes (`04dde2d`, Held Back)

1. **General B1 precision fix (`backbone.py`):** Restored W8g128 on all 24 layers for B1 QKV/QKVZ input projections and MLP down projections (dropping `proj6` / `dn6`). Root-cause ablation proved W6 QKV+down — not the LM head, FP16 GDN state, or SageAttention2 — caused Stage 31's `b1_stress_2` failure (`29/1024` misses locally; `21/1024` and `19/1024` on `torch 2.14.0`).
2. **W4g64 B1 LM head (`backbone.py`, `w4_lm25.cu`):** Uses packed W4g64 (`margin=16.0`, `rerank_hist_cap_launch` with `cap=512`) at `B == 1` instead of W5g64. Retains `cap=512` and passes all 8 `test_cap31.py` tie/budget cases.
3. **Batched W4g64×A8g64 LM head for `B >= 32` (`batched_lm32.py`, `backbone.py`):** Even/odd nibble split (`tl.dot(ae, we^T) + tl.dot(ao, wo^T)` on native `sm_89` INT8 Tensor Cores with precomputed group-64 `sum_x` bias correction and `eviction_policy="evict_first"` on packed weights), paired with `rerank_hist_cap_launch` (`margin=16.0`, `cap=512`). Used in both `prefill` and `decode` for `B >= 32` (general for any `B >= 32`, `K % 64 == 0`, `V % 8 == 0`).
4. **Kernel-local PTX L2 eviction hints (`backbone_kernels.cu`):** Added `createpolicy.fractional.L2::evict_last.b64 policy, 1.0` + `ld/st.global.L2::cache_hint.v4.u32` strictly on GDN state and `conv_state` loads/stores inside `gdn_mega_fp16_b1_kernel` (and `conv1d_pair_bf16_mega`). Zero process-global state or `cudaDeviceSetLimit` calls.

All 24 layers, all tokens, and full vocab `248,320` are preserved. Part 1 kernels (`conv1d_*`, `gdn_*`, `gated_rmsnorm`) are unchanged from Stage 31.

## 2. Drift Diagnosis & Ablation (Local RTX 4050, `experiments/ablate32.py`)

Raw JSON: [ablation32.json](results/stage32/ablation32.json). `base` = Stage 31 `090a69d`.

| Variant | `dev` (1,712) | `b1_stress` (1,024) | `b1_stress_2` (1,024) | `b1_stress_2` quarters |
|---|---:|---:|---:|---|
| `base` (W6 QKV 24L, W6 dn mid 16L, W5 LM) | 21 (0.00164) | 14 (0.00357) | **29 (0.00288) FAIL** | 7, 5, 8, 9 |
| `w8_lm` / `bf16_lm` | 21 (0.00161 / 0.00160) | 14 (0.00345 / 0.00343) | 29 (0.00278 / 0.00276) FAIL | 7, 5, 8, 9 |
| `fp32_gdn` | 25 (0.00166) | 16 (0.00357) | 26 (0.00287) FAIL | 7, 4, 7, 8 |
| `no_sage` | 22 (0.00165) | 18 (0.00350) | 23 (0.00283) FAIL | 7, 2, 7, 7 |
| `bf16_attn` | 17 (0.00154) | 18 (0.00350) | 22 (0.00275) FAIL | 4, 4, 7, 7 |
| `w8_qkv_mid16` | 22 (0.00161) | 18 (0.00274) | 18 (0.00218) FAIL | 5, 2, 4, 7 |
| `w8_qkv_ends4` | 23 (0.00161) | 11 (0.00305) | 22 (0.00260) FAIL | 5, 5, 6, 6 |
| `w8_dn` | 22 (0.00162) | 16 (0.00310) | 19 (0.00241) FAIL | 4, 3, 5, 7 |
| `w8_qkv` | 22 (0.00160) | 17 (0.00228) | 14 (0.00193) FAIL | 4, 3, 3, 4 |
| `w8_qkv_ends8` | 22 (0.00160) | 15 (0.00241) | 10 (0.00204) PASS | 2, 1, 3, 4 |
| **`w8_qkv_dn`** | **22 (0.00156)** | **15 (0.00177)** | **8 (0.00149) PASS** | 4, 1, 1, 2 |
| `bf16_proj_bf16lm` (reference ceiling) | 19 (0.00126) | 13 (0.00119) | 9 (0.00100) | 4, 0, 1, 4 |

Restoring W8 on B1 QKV + down cuts `b1_stress` KL by `50%` (`0.00357 -> 0.00177`) and `b1_stress_2` KL by `48%` (`0.00288 -> 0.00149`), bringing `w8_qkv_dn` within `~0.0005` KL of full BF16 projections + exact BF16 LM head.

## 3. 7-Group Accuracy Gate (`>= 98.40%` top-1, mean KL `<= 0.005` per group)

### 3.1 Local RTX 4050 (`torch 2.16.0+cu132`)

| Candidate | `dev` (1,712) | `b1_stress` (1,024) | `b1_stress_2` (1,024) | `s32_810` | `s32_1234` | `s32_2025` | `s32_31415` | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `base` (Stage 31) | 21 (0.00164) | 14 (0.00357) | **29 (0.00288)** | 41 (0.00162) | 38 (0.00159) | 45 (0.00160) | 33 (0.00160) | FAIL (6/7) |
| `w4` (B1 W4g64 only) | 21 (0.00171) | 14 (0.00403) | **29 (0.00329)** | 41 (0.00162) | 38 (0.00159) | 45 (0.00160) | 33 (0.00160) | FAIL (6/7) |
| `w8qd_w4` | 22 (0.00163) | 15 (0.00224) | 8 (0.00190) | 41 (0.00162) | 38 (0.00159) | 45 (0.00160) | 33 (0.00160) | PASS (7/7) |
| `w8qe8_w4` | 22 (0.00166) | 15 (0.00287) | 10 (0.00244) | 41 (0.00162) | 38 (0.00159) | 45 (0.00160) | 33 (0.00160) | PASS (7/7) |
| `w8qd_w4_u6m` (W6 up mid16) | 22 (0.00167) | 15 (0.00280) | 16 (0.00241) | 41 (0.00162) | 38 (0.00159) | 45 (0.00160) | 33 (0.00160) | PASS (0 margin) |
| `w8qd_w4_lm5b` (W5 B≥32, c512) | 22 (0.00168) | 15 (0.00224) | 8 (0.00190) | 41 (0.00172) | 38 (0.00170) | 45 (0.00170) | 33 (0.00170) | PASS (7/7) |
| `w8qd_w4_lm4b` (W4 B≥32, c512) | 22 (0.00186) | 15 (0.00224) | 8 (0.00190) | 41 (0.00215) | 38 (0.00213) | 45 (0.00214) | 33 (0.00211) | PASS (7/7) |
| `w8qd_w4_i8r_acc` (per-row INT8) | **31 (0.00233)** | **18 (0.00284)** | 14 (0.00241) | 44 (0.00218) | 47 (0.00209) | **58 (0.00216)** | **55 (0.00220)** | FAIL (3/7) |
| `s32_cand_d6b` (W6 dn B≥32) | 23 (0.00195) | 15 (0.00224) | 8 (0.00190) | 46 (0.00264) | **54 (0.00257)** | **52 (0.00262)** | 44 (0.00259) | FAIL (5/7) |
| `s32_cand_e8_nt` | 22 (0.00189) | 15 (0.00287) | 10 (0.00244) | 41 (0.00215) | 38 (0.00213) | 45 (0.00214) | 33 (0.00211) | PASS (7/7) |
| **`s32_cand_nt` (experimental, held back)** | **22 (0.00186)** | **15 (0.00224)** | **8 (0.00190)** | **41 (0.00215)** | **38 (0.00213)** | **45 (0.00214)** | **33 (0.00211)** | **PASS (7/7 local only)** |

### 3.2 Modal `NVIDIA L40S` (`torch 2.14.0+cu130`, NOT L4)

Raw JSON: [l40s_stage32.json](results/stage32/l40s_stage32.json).

| Candidate | `dev` (1,712) | `b1_stress` (1,024) | `b1_stress_2` (1,024) | `s32_810` (3,072) | `s32_1234` | `s32_2025` | `s32_31415` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (Stage 31) | 20 (0.00164) | **21 (0.00359) FAIL** | **19 (0.00276) FAIL** | **50 (0.00158) FAIL** | 39 (0.00155) | 45 (0.00162) | 37 (0.00163) |
| `s32_cand_e8_nt` | 21 (0.00188) | 14 (0.00292) PASS | 16 (0.00243) PASS | **50 (0.00212) FAIL** | 39 (0.00209) | 45 (0.00216) | 37 (0.00215) |
| **`s32_cand_nt` (experimental, held back)** | **20 (0.00184)** | **13 (0.00227) PASS** | **13 (0.00188) PASS** | **50 (0.00212) FAIL** | 39 (0.00209) | 45 (0.00216) | 37 (0.00215) |

Gate failure / hold-back status:
- On `torch 2.14.0`, **`base` (Stage 31) failed 3/7 groups** (`b1_stress = 21/1024 = 97.95%`, `b1_stress_2 = 19/1024 = 98.14%`, `s32_810 = 50/3072 = 98.37%`).
- **`s32_cand_nt` repaired both B1 groups on `torch 2.14.0`** (`13/1024 = 98.73%` each, `0.00055–0.00065` lower KL than `s32_cand_e8_nt`'s `14` and `16/1024`), **but both Stage 32 candidates still failed `s32_810` (`50/3072 = 98.37%`)** — identical miss counts (`50 / 39 / 45 / 37`) to `base` across all 12,288 `s32` positions. Because `>= 98.40%` is a hard gate on **each** of the 7 groups, **Stage 32 is held back as experimental (`04dde2d`, branch `perf/stage32-l40s-experimental`) and `ada-lab/my_submission/` is restored to `090a69d`. Neither Stage 31 nor Stage 32 is release-ready.**

## 4. Ordered Experiment Results & Negative Findings

1. **W4g64 B1 head (`w4_pairs.json`):** `1x4096x32` `126.207 -> 120.821 ms` (`-5.386 ms`, `4/4` wins, identical misses to `base`). **Kept.**
2. **Batched W5 / W4g64 LM heads (`batched_lm_bench.json`, `*_pairs.json`):**
   - Microbench (`B=32`): `w8a16=1.550 ms`, `w5g64=1.093 ms (1.42x)`, **`w4g64=0.879 ms (1.76x)`**.
   - Microbench (`B=64`): `w8a8=1.622 ms`, `w5g64=1.191 ms (1.36x)`, **`w4g64=1.121 ms (1.45x)`**.
   - E2E paired `64x1024x32` (`cap=512`): W5 (`m=12`) was `391.00 -> 391.18 ms` (2/4, rerank overhead ate W5 gain); **W4 (`m=16`) won `391.45 -> 385.99 ms` (`-5.46 ms`, 4/4)** locally and **`127.14 -> 124.60 ms` (`-2.54 ms`, 5/5)** on `L40S`. `cap=256, m=12` gained slightly more (`384.74 ms`), but we retained **`cap=512`** (`s32` KL `0.00211–0.00215` vs `0.00249–0.00255`). **W4g64 `cap=512` kept.**
   - `64x1024` single-step profile showed `w4g64` cut LM GEMM `1.832 -> 1.110 ms` (`-0.722 ms`), partially offset on 24 MB L2 by `rh_s1b_hist` (`0.196 ms`) + `rh_s2_rescore` (`0.297 ms`). On 96 MB L2 `L40S` and 48 MB L2 `L4`, logits stay L2-resident.
3. **Decode W6 up mid16 & batched W6 down mid16:**
   - `w8qd_w4_u6m` (W6g64 up layers 4–19, gate W8): pushed `b1_stress_2` `8 -> 16/1024` (`98.44%`, 0-miss margin) and KL `0.00190 -> 0.00241`. **Rejected.**
   - `s32_cand_d6b` (batched W6g64 down layers 4–19 at `B>=32`): failed `s32_1234` (`54/3072`) and `s32_2025` (`52/3072`), and regressed `32x256x32` `+25.2 ms` (`0/6`) and `64x1024x32` `+61.6 ms` (`0/6`). **Rejected.**
4. **Kernel-local PTX `L2::evict_last` (`ab_w8qd_w4_vs_w8qd_w4_l2.json`):** Direct paired `1x4096x32` **`129.269 ± 0.284 -> 128.370 ± 0.235 ms` (`-0.899 ms`, `1.0070x`, `6/6` wins)**, bit-exact. **Kept.**
5. **`8x4096x0` prefill profile (`prof_b8t4096.json`), FP8, per-row INT8, and g128 tile tune:**
   - W8A8 GEMMs were **`755.3 / 1127.1 ms` (`67.0%` > 45%)** (`w8a8_gemm` 39.5%, `w8a8_mlp_gu_fused` 27.5%), `gdn_prefill` `11.8%`, `sage_attn` `9.4%`, `conv1d` `7.7%`, `rmsnorm` `3.0%`.
   - **FP8 rejected:** Triton `fp8_row` was 24–37% slower than `i8_row` on `sm_89`; `torch._scaled_mm` was 2.5–3.0× slower (`prefill_gemm_bench.json`).
   - **Per-row INT8 rejected:** Although L2-chunked `torch._int_mm` + epilogue (`int_mm_bench.json`) beat `g128` (`1024x3584`: `5.20 -> 4.03 ms`; `5120x1024`: `7.86 -> 6.69 ms`), `w8qd_w4_i8r_acc` failed 4/7 groups (`dev=31`, `b1_stress=18`, `s32_2025=58`, `s32_31415=55`).
   - **g128 `K=2048` tile tune rejected:** Microbench (`ADD_RES=False`) favored `(64,128,4,3)` (`6.16 -> 5.28 ms`), but E2E paired `8x4096x0` (`ADD_RES=True`) regressed `1107.73 -> 1113.18 ms` (`0/4` wins, `ab_s32_cand_nt_vs_s32_cand.json`). `quant_gemm.py` kept untouched.

## 5. Final Paired & `evaluate.py` Results

### 5.1 Paired Interleaved Timing — `base` (Stage 31) vs `s32_cand_nt` (experimental Stage 32, held back)

| Shape | RTX 4050 `base -> s32_cand_nt` (ms) | RTX 4050 Sp (Wins) | **`L40S`** `base -> s32_cand_nt` (ms) | **`L40S`** Sp (Wins) |
|---|---:|---:|---:|---:|
| `1x4096x0` | `148.68 -> 144.97`* | `1.0256x` (2/4) | `32.142 -> 32.142` | `1.0000x` (3/5) |
| `8x512x0` | `133.84 -> 133.40`* | `1.0033x` (2/4) | `22.476 -> 22.642` | `0.9927x` (2/5) |
| `8x4096x0` | *(nt beat tuned 5.45 ms)* | — | `197.993 -> 197.970` | `1.0001x` (2/4) |
| `1x4096x32` | `125.97 -> 128.73`* | `0.9785x` (0/6) | `42.156 -> 43.077` | `0.9786x` (0/5) |
| `32x256x32` | **`245.28 -> 227.62`*** | **`1.0776x` (6/6)** | **`87.117 -> 84.858`** | **`1.0266x` (5/5)** |
| `64x1024x32` | **`390.91 -> 385.71`*** | **`1.0135x` (6/6)** | **`127.137 -> 124.595`** | **`1.0204x` (5/5)** |

*\*Local RTX 4050 `base -> s32_cand` column (`ab_base_vs_s32_cand.json`); `s32_cand_nt` differs only in keeping `(128,64,4,3)` for `M>64, K<=2048` prefill. For comparison, `s32_cand_e8_nt` paired on `L40S`: `1x4096x32` `42.098 -> 42.135` (0/5), `32x256x32` `87.280 -> 84.533` (5/5), `64x1024x32` `127.223 -> 124.765` (5/5).*

### 5.2 Final `evaluate.py` Checkpoints

| Run | `conv1d_pre` | `conv1d_dec` | `gdn_pre` | `gdn_dec` | `gated_rms` | `p1` ms | `p8` ms | `d1` ms | `d32` ms | E2E Geomean | `dev` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Local RTX 4050 `s32_cand_nt` (`04dde2d`, `--share-weights`, [my_submission_final.json](results/stage32/my_submission_final.json)) | 26.27× | 4.24× | 15.17× | 5.02× | 6.69× | 139.75 | 127.38 | 3.94 (b=17.14) | 7.04 | **6.16×** | PASS (22, 1.86e-3) |
| Modal **`L40S`** `s32_cand_nt` (private weights, [l40s_stage32.json](results/stage32/l40s_stage32.json)) | 23.56× | 4.36× | 17.90× | 4.69× | 6.20× | 32.71 | 21.85 | 1.30 (b=15.02) | 2.60 | **7.8525×** | PASS (20, 1.84e-3) |
| Modal **`L40S`** `base` (Stage 31, private weights) | 23.58× | 4.29× | 17.98× | 4.70× | 5.74× | 32.49 | 21.68 | 1.28 (b=14.93) | 2.68 | 7.9012× | PASS (20, 1.64e-3) |

All 58/58 kernel correctness cases and all 8/8 `test_cap31.py` checks passed on experimental `s32_cand_nt` (`04dde2d`).

## 6. Reproducibility & Recovery

- Retrieve experimental Stage 32 candidate: `git archive 04dde2d:my_submission` or branch `perf/stage32-l40s-experimental`
- Canonical `my_submission/` matches Stage 31 (`090a69d`): `git diff 090a69d HEAD -- my_submission`
- Drift ablation: `PYTHONPATH=$PWD ../.venv/bin/python experiments/ablate32.py`
- 7-group gate: `PYTHONPATH=$PWD ../.venv/bin/python experiments/gate32.py <tag>`
- Pair A/B timing: `PYTHONPATH=$PWD ../.venv/bin/python experiments/pair_ab32.py <tag_a> <tag_b> [shapes...]`
- Build experimental candidate: `PYTHONPATH=$PWD ../.venv/bin/python experiments/build32_comb.py s32_cand_nt`
- Local checkpoint (was run while `s32_cand_nt` was temporarily in `my_submission/`, commit `04dde2d`): `PYTHONPATH=$PWD ../.venv/bin/python evaluate.py experiments/.build/s32/s32_cand_nt --share-weights --out experiments/results/stage32/my_submission_final.json`
- Modal L40S sweep (already executed once): `modal run experiments/modal_s32_l40s.py`
