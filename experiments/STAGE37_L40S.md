# Stage 37 L40S Validation Report (2×2 Attention Ablation)

> **Device & Scope — NVIDIA L40S ONLY (No L4 Extrapolation, No Promotion):**
> All measurements below ran on **one single paid Modal `NVIDIA L40S`** session (`ap-U4GzipDyWmEG7Lgn2W9MXg`, app `gdn-stage37-l40s-once`, `gpu="L40S"`, `timeout=1200`, `retries=0`, single `.remote()` call, wall time **`581.8 s`**, `runner_returncode=0`, `errors={}`). No relaunch, no local GPU/model/compilation/tests, and **no promotion** (`my_submission/`, official files, and prior stage artifacts untouched). Do **not** extrapolate these L40S timings to L4 or RTX 4050 (different SM count, bandwidth, and L2 capacity).

Environment (`nvidia-smi` / PyTorch):
- GPU: `NVIDIA L40S` (`142` SMs, `46068 MiB` total / `45508.6 MiB` usable VRAM, **`96.0 MiB` L2 cache**, `cc 8.9`, driver `620.70.10`)
- Stack: `torch 2.14.0+cu130`, `CUDA 13.0`, `nvcc Build cuda_13.0.r13.0/compiler.36424714_0`, `triton 3.8.0`

Artifacts:
- Raw JSON: [l40s_stage37.json](results/stage37_l40s/l40s_stage37.json)
- Live Modal log: [modal_l40s.log](results/stage37_l40s/modal_l40s.log)
- Runner progress log: [runner_progress.log](results/stage37_l40s/runner_progress.log)
- Progress summary: [PROGRESS.md](results/stage37_l40s/PROGRESS.md)
- Scripts: [build_s37_cloud.py](build_s37_cloud.py), [modal_s37_l40s.py](modal_s37_l40s.py), [l40s_s37_runner.py](l40s_s37_runner.py)
- Build manifest (local `.build/`, not committed): `experiments/.build/s37_cloud/manifest.json`

## 1. Variants & Verified Module Isolation

Built from exact Stage 35 `s35_gemm128` (`1024 <= M <= 8192` tile rule in `w8a8_i8_row_gemm`, `fp10`/`fp12` flush caps both `512`). Every candidate uploaded 17 clean `.py`/`.cu` files and passed manifest SHA-256, `ctypes.CDLL` `hash12`, and attention-module (`sage_attn.py` path/SHA-256/function identity) isolation checks across `gate`, `paired`, and `long_parity`:

| Variant | `decode` | `prefill` | `bk` `so_hash12` | `backbone.py` sha12 | `sage_attn.py` sha12 | `quant_gemm.py` sha12 |
|---|---:|---:|---|---|---|---|
| `s37_base` | `False` | `False` | `b431be8adb66` | `bc7c52cde92b` | `f13fef9e767b` | `1d576f73b5ba` |
| `s37_comb` | `True` | `True` | `22307761787d` | `4c4e27f98ddd` | `984d6c63b9a1` | `1d576f73b5ba` |
| `s37_decode` | `True` | `False` | `22307761787d` | `4c4e27f98ddd` | `f13fef9e767b` | `1d576f73b5ba` |
| `s37_prefill` | `False` | `True` | `b431be8adb66` | `bc7c52cde92b` | `984d6c63b9a1` | `1d576f73b5ba` |

All 4 share `sf=012782589a2c`, `w6b=d21e3323d10f`, `w4=c329b8c6e63d`, `i8r=9605b88a672c`, `has_i8r=True`, `has_proj6=True`, and distinct per-candidate `.so` / module paths during paired runs.

- `decode=True`: conditional rescale in `attn_decode_splitkv_stage1_q8_kernel` (both full-tile and tail loops, `t != t_start && m_new == m`) + adaptive graph-safe `_choose_num_splits(B, num_sms, max_len)` (`cap = min(96, max(32, max_len // 64))` for `B <= 2` and `max_len >= 4096`; yields `ns=64` at `max_len=4096` and `4128`).
- `prefill=True`: `_sage2_attn_prefill_gqa_fold2_kernel` folding 2 adjacent Q heads sharing a KV head into `BM=128` (`2×64` time rows).

## 2. Full `evaluate.py` (All 4 Variants Passed 58/58 Kernel Checks + Dev E2E)

Kernel checks passed on all 4 builds (`conv1d_prefill 10/10`, `conv1d_decode 11/11`, `gdn_prefill 10/10`, `gdn_decode 11/11`, `gated_rmsnorm 16/16`). Dev E2E passed identically on all 4 (`20/1712` mismatches, tie-aware `0.988318`, strict `0.974299`, `KL_mean=0.002053`, `KL_max=0.016728`, `finite=True`).

| Variant | `prefill_b1_t4096` (base / sub) | `prefill_b8_t512` (base / sub) | `decode_b1_ctx512` (base / sub) | `decode_b32_ctx256` (base / sub) | Standalone Geomean* | Eval Time |
|---|---|---|---|---|---:|---:|
| `s37_base` | `227.446 / 24.826 ms` (`9.1742×`) | `172.751 / 20.131 ms` (`8.5868×`) | `18.713 / 1.274 ms` (`14.6944×`) | `20.462 / 2.557 ms` (`7.9981×`) | `9.8092×` | `113.3 s` |
| `s37_comb` | `227.060 / 24.543 ms` (`9.2520×`) | `172.555 / 20.098 ms` (`8.5894×`) | `18.429 / 1.272 ms` (`14.5251×`) | `19.659 / 2.553 ms` (`7.7339×`) | `9.7203×` | `75.6 s` |
| `s37_decode` | `227.025 / 24.712 ms` (`9.1928×`) | `172.647 / 20.104 ms` (`8.5938×`) | `18.375 / 1.275 ms` (`14.4638×`) | `19.580 / 2.551 ms` (`7.6821×`) | `9.6794×` | `74.0 s` |
| `s37_prefill` | `227.070 / 24.628 ms` (`9.2401×`) | `172.641 / 20.097 ms` (`8.5893×`) | `18.312 / 1.276 ms` (`14.3530×`) | `19.500 / 2.560 ms` (`7.6060×`) | `9.6479×` | `74.0 s` |

\*Standalone `evaluate.py` geomean is confounded by PyTorch BF16 baseline drift (`decode_b1_ctx512` baseline drifted `18.713 -> 18.312 ms`, `decode_b32_ctx256` baseline drifted `20.462 -> 19.500 ms`). Use **only** the interleaved paired timings in Section 4 to compare variants.

Kernel speedups across the 4 builds were consistent (`conv1d_prefill 23.52–23.58×`, `conv1d_decode 4.38×`, `gdn_prefill 19.61–19.86×`, `gdn_decode 4.62–4.65×`, `gated_rmsnorm 6.12–6.19×`).

## 3. Seven-Group Accuracy Gate (`top-1 >= 0.984`, `KL <= 0.005` on Each Group)

All 4 variants **PASS** all 7 groups with identical mismatch counts and identical 6-decimal mean KL:

| Group | `n` | Misses (all 4) | Tie-aware Top-1 | Mean KL | Margin vs `0.984` | Status |
|---|---:|---:|---:|---:|---:|---|
| `dev` | `1712` | `20` | `0.988318` | `0.002053` | `+0.004318` | PASS |
| `b1_stress` | `1024` | `15` | `0.985352` | `0.002899` | `+0.001352` | PASS |
| `b1_stress_2` (`heldout32.json`) | `1024` | `7` | `0.993164` | `0.002385` | `+0.009164` | PASS |
| `s32_810` | `3072` | `44` | `0.985677` | `0.002283` | `+0.001677` | PASS |
| `s32_1234` | `3072` | `24` | `0.992188` | `0.002181` | `+0.008188` | PASS |
| `s32_2025` | `3072` | `48` | `0.984375` | `0.002288` | **`+0.000375`** | PASS *(tight)* |
| `s32_31415` | `3072` | `36` | `0.988281` | `0.002218` | `+0.004281` | PASS |

**Numerical note:** `s32_2025` sits only `+0.000375` (~1 token) above the `0.984` threshold across all 4 variants (inherited unchanged from `s35_gemm128` base).

## 4. Interleaved Paired Timings (L40S; 5 Scored + 2 Dev Shapes)

Decode shapes measure **32 decode steps after untimed prefill** (two alternating warmup iterations per shape, `5` paired reps except `4` on `8x4096x0`). Times are `median ± MAD (ms)`; `sp = base_med / cand_med`; `pr = median(base_i / cand_i)`.

### `s37_base` vs `s37_comb` (`decode=True, prefill=True`)

| Shape | Base (ms) | Comb (ms) | `sp` | `pr` | Wins / Ties / Losses |
|---|---:|---:|---:|---:|---|
| `1x4096x0` | `24.802 ± 0.047` | `24.763 ± 0.059` | `1.0016×` | `1.0028×` | `4/0/1` |
| `8x512x0` | `20.347 ± 0.090` | `20.452 ± 0.140` | **`0.9948×`** | `0.9989×` | `2/0/3` *(reg/noise)* |
| `8x4096x0` *(dev)* | `196.947 ± 0.177` | `196.566 ± 0.066` | `1.0019×` | `1.0017×` | `4/0/0` |
| `1x512x32` | `39.874 ± 0.040` | `39.836 ± 0.020` | `1.0010×` | `1.0010×` | `5/0/0` |
| `1x4096x32` | `42.405 ± 0.012` | **`41.940 ± 0.031`** | **`1.0111×`** | `1.0112×` | **`5/0/0`** (`-0.465 ms`) |
| `32x256x32` | `83.674 ± 0.012` | `83.649 ± 0.225` | `1.0003×` | `0.9994×` | `2/0/3` *(neutral)* |
| `64x1024x32` *(dev)* | `124.443 ± 0.096` | `124.368 ± 0.135` | `1.0006×` | `0.9991×` | `2/0/3` *(neutral)* |

### `s37_base` vs `s37_decode` (`decode=True, prefill=False`)

| Shape | Base (ms) | Decode (ms) | `sp` | `pr` | Wins / Ties / Losses |
|---|---:|---:|---:|---:|---|
| `1x4096x0` | `25.000 ± 0.050` | `24.962 ± 0.052` | `1.0015×` | `1.0002×` | `3/0/2` |
| `8x512x0` | `20.796 ± 0.099` | `20.844 ± 0.119` | `0.9977×` | `0.9989×` | `2/0/3` *(noise)* |
| `8x4096x0` *(dev)* | `198.851 ± 0.162` | `198.831 ± 0.081` | `1.0001×` | `0.9991×` | `1/0/3` *(neutral)* |
| `1x512x32` | `39.860 ± 0.025` | `39.868 ± 0.020` | `0.9998×` | `0.9995×` | **`0/0/5`** *(tiny loss)* |
| `1x4096x32` | `42.796 ± 0.050` | **`42.355 ± 0.061`** | **`1.0104×`** | `1.0101×` | **`5/0/0`** (`-0.441 ms`) |
| `32x256x32` | `83.775 ± 0.050` | `83.650 ± 0.132` | `1.0015×` | `1.0020×` | `3/0/2` |
| `64x1024x32` *(dev)* | `124.614 ± 0.226` | `124.523 ± 0.132` | `1.0007×` | `1.0014×` | `3/0/2` |

### `s37_base` vs `s37_prefill` (`decode=False, prefill=True`)

| Shape | Base (ms) | Prefill (ms) | `sp` | `pr` | Wins / Ties / Losses |
|---|---:|---:|---:|---:|---|
| `1x4096x0` | `25.161 ± 0.019` | **`24.985 ± 0.069`** | **`1.0070×`** | `1.0055×` | **`5/0/0`** (`-0.176 ms`) |
| `8x512x0` | `20.680 ± 0.024` | `20.713 ± 0.036` | `0.9984×` | `1.0001×` | `3/0/2` *(neutral)* |
| `8x4096x0` *(dev)* | `199.304 ± 0.129` | `199.122 ± 0.253` | `1.0009×` | `1.0007×` | `3/0/1` |
| `1x512x32` | `39.850 ± 0.024` | `39.853 ± 0.031` | `0.9999×` | `0.9998×` | `1/0/4` *(neutral/neg)* |
| `1x4096x32` | `42.765 ± 0.063` | `42.801 ± 0.125` | `0.9992×` | `0.9992×` | `2/0/3` *(neutral/neg)* |
| `32x256x32` | `84.104 ± 0.006` | `83.932 ± 0.097` | `1.0020×` | `1.0020×` | `3/0/2` |
| `64x1024x32` *(dev)* | `124.708 ± 0.059` | `124.645 ± 0.035` | `1.0005×` | `1.0005×` | `3/0/2` |

### Optional Batched `>32` Decode Probe (`s37_base` vs `s37_comb`, 2 warmup, 4 reps)

| Shape | Base (ms) | Comb (ms) | `sp` | `pr` | Wins / Ties / Losses |
|---|---:|---:|---:|---:|---|
| `32x256x40` | `103.758 ± 0.139` | `103.439 ± 0.225` | `1.0031×` | `1.0030×` | `2/0/2` |
| `64x256x40` | `135.759 ± 0.223` | `135.887 ± 0.450` | `0.9991×` | `1.0015×` | `3/0/1` |

**Paired-timing takeaways & honest negatives:**
- The only consistent `>1%` end-to-end gain is **`1x4096x32`** from the **decode** patch (`+1.04%` standalone, `+1.11%` combined, both `5/5` wins, saving `~0.44–0.47 ms`).
- The **prefill** fold-2 patch shows a small clean gain on **`1x4096x0`** standalone (`1.0070×`, `5/5` wins, `-0.176 ms`), though smaller in `s37_comb` (`1.0016×`, `4/5` wins) — note cross-pair baseline thermal/clock drift of `~0.3–2.3 ms` on `8x512x0`, `1x4096x32`, and `8x4096x0` across the 3 pairs, so compare each candidate only against its interleaved `base`.
- Neutral/negative spots: `8x512x0` in `s37_comb` (`0.9948×`, `2/5` wins, `+0.105 ms`, overlapping MAD), `1x512x32` in `s37_decode` (`0.9998×`, `0/5` wins, `+0.008 ms`) and `s37_prefill` (`0.9999×`, `1/5` wins), `32x256x32`/`64x1024x32` `pr < 1.0` in `s37_comb` (`2/5` wins each), and `64x256x40` median `0.9991×`.

## 5. Long-Context & Batched `>32` Decode Parity Probes

All 4 variants are **finite** across all 5 probe shapes vs BF16 `SlotBackbone`:

| Probe | `s37_base` | `s37_comb` | `s37_decode` | `s37_prefill` |
|---|---|---|---|---|
| `1x4096+32` *(repeated stream)* | `0/33` (`KL=0.000002`) | `0/33` (`KL=0.000001`) | `0/33` (`KL=0.000001`) | `0/33` (`KL=0.000001`) |
| `8x512+8` | `1/72` (`0.986111`, `0.001983`) | `1/72` (`0.986111`, `0.001983`) | `1/72` (`0.986111`, `0.001983`) | `1/72` (`0.986111`, `0.001983`) |
| `1x1024+8` *(small-n)* | **`1/9` (`0.888889`, `0.003825`)** | `0/9` (`1.000000`, `0.003731`) | **`1/9` (`0.888889`, `0.003825`)** | `0/9` (`1.000000`, `0.003731`) |
| `32x64+40` | `19/1312` (`0.985518`, `0.002499`) | `19/1312` (`0.985518`, `0.002499`) | `19/1312` (`0.985518`, `0.002499`) | `19/1312` (`0.985518`, `0.002499`) |
| `64x64+40` | `33/2624` (`0.987424`, `0.002699`) | `33/2624` (`0.987424`, `0.002699`) | `33/2624` (`0.987424`, `0.002699`) | `33/2624` (`0.987424`, `0.002699`) |

**Numerical negatives:** `1x1024+8` misses `1/9` (`0.8889`, `KL=0.003825`) on `s37_base` and `s37_decode` (small-`n` slice; `fold2` in `s37_prefill`/`s37_comb` gets `0/9`, `KL=0.003731`). `1x4096+32` uses a repeated `eval_tokens.json` stream, explaining its tiny `KL (~1–2e-6)`.

## 6. Isolated CUDA Decode Split Sweep (`B=1, max_len=4096`, Incl. Merge)

Directly calls `attn_decode_gqa_gated_q8_launch` (stage 1 + `attn_decode_merge_gated_kernel`) from `s37_base` (`bk=b431be8adb66`) vs `s37_decode` (`bk=22307761787d`) on identical inputs, with **dedicated `(1, 8, ns, 256)` FP32 `partial_o` and `(1, 8, ns)` FP32 `partial_lse` scratch allocated per `ns`**.
- **Parity:** `out_max_abs = 0.0`, `partial_o_max_abs = 0.0`, `partial_lse_max_abs = 0.0`, `bitwise_eq = True` across **all 4 split counts** on both random KV and front-peak KV (forcing heavy `m_new == m` skips).
- **Vs `ns=32` baseline** (reduction-order rounding): `ns=64` `0.0`, `ns=96` `1.526e-05`, `ns=128` `4.883e-04`.
- **L2 note:** One layer's INT8 KV cache at `B=1, 4096` is `4 MiB` (`24 MiB` across 6 layers `< 96 MiB` L40S L2), so full-model L40S decode is closer to `warm_l2` (`inner=10`, 40 reps); `cold_l2` flushes a `128 MiB` tensor outside each event window (`inner=1`, 40 reps).

| `ns` | Scratch `partial_o` / `lse` | Warm-L2 Base → Cond (`µs`) | Warm `sp` / Wins | Cold-L2 Base → Cond (`µs`) | Cold `sp` / Wins |
|---:|---|---:|---|---:|---|
| `32` | `256 KiB / 1 KiB` | `18.33 ± 0.00 → 18.26 ± 0.05` | `1.0037×` (`28/10/2`) | `28.67 ± 0.08 → 28.67 ± 0.08` | `1.0000×` (`19/12/9`) |
| **`64`** | `512 KiB / 2 KiB` | **`16.90 ± 0.00 → 16.59 ± 0.00`** | **`1.0185×` (`40/0/0`)** | **`28.67 ± 0.46 → 27.65 ± 0.19`** | **`1.0370×` (`35/4/1`)** |
| `96` | `768 KiB / 3 KiB` | `20.17 ± 0.00 → 19.97 ± 0.01` | `1.0103×` (`39/0/1`) | `30.75 ± 0.18 → 30.72 ± 0.10` | `1.0010×` (`15/11/14`) |
| `128` | `1 MiB / 4 KiB` | `22.22 ± 0.01 → 21.39 ± 0.03` | `1.0391×` (`40/0/0`) | `30.72 ± 0.10 → 31.74 ± 0.42` | **`0.9677×` (`9/11/20`)** |

**Key finding:** On L40S, **`ns=64` is the optimum** (`16.59 µs` warm / `27.65 µs` cold; vs `ns=32` base: `1.1049×` warm, `1.0369×` cold — matching the `max_len // 64 = 64` heuristic). `ns=96` and `ns=128` are slower than `ns=64` in both warm and cold regimes, and `ns=128` conditional rescale **regresses** cold-L2 (`0.9677×`, `9/40` wins, `20/40` losses). Warm-L2 gain of `1.74 µs × 6 attn layers × 32 decode steps ≈ 0.334 ms` closely accounts for the observed `0.441 ms` end-to-end gain on `1x4096x32`.

## 7. Odd-`T` Prefill Parity Test for Folded GQA (`s37_prefill` vs `s37_base` & BF16 SDPA)

15 cases (`q_i8_ready=False` standalone + `q_i8_ready=True, v_amax` backbone path). All 15 cases are **finite** (`all_finite=True`).

| `B×T` | Path | Bitwise Eq | `base` vs `fold2` max / mean | `base` vs SDPA max / `rel_l2` | `fold2` vs SDPA max / `rel_l2` |
|---|---|---:|---:|---:|---:|
| `1×1` | standalone | `True` | `0 / 0` | `0 / 0.0000` | `0 / 0.0000` |
| `1×17` | standalone | `True` | `0 / 0` | `0.1094 / 0.0276` | `0.1094 / 0.0276` |
| `1×63` | standalone | `True` | `0 / 0` | `0.0938 / 0.0308` | `0.0938 / 0.0308` |
| `1×64` | standalone | `True` | `0 / 0` | `0.0938 / 0.0305` | `0.0938 / 0.0305` |
| `1×65` | standalone | `True` | `0 / 0` | `0.1406 / 0.0307` | `0.1406 / 0.0307` |
| `1×127` | standalone | `True` | `0 / 0` | `0.1016 / 0.0325` | `0.1016 / 0.0325` |
| `1×129` | standalone | **`False`** | `4.883e-04 / 1.848e-09` | `0.1094 / 0.0316` | `0.1094 / 0.0316` |
| `1×193` | standalone | **`False`** | `2.441e-04 / 6.177e-10` | `0.1016 / 0.0320` | `0.1016 / 0.0320` |
| `1×513` | standalone | `True` | `0 / 0` | `0.1250 / 0.0327` | `0.1250 / 0.0327` |
| `2×129` | standalone | **`False`** | **`9.766e-04 / 1.848e-09`** | `0.1094 / 0.0317` | `0.1094 / 0.0317` |
| `1×63` | `v_amax` | `True` | `0 / 0` | `0.1084 / 0.0308` | `0.1084 / 0.0308` |
| `1×65` | `v_amax` | `True` | `0 / 0` | `0.1118 / 0.0313` | `0.1118 / 0.0313` |
| `1×129` | `v_amax` | **`False`** | `1.221e-04 / 4.621e-10` | `0.1177 / 0.0322` | `0.1177 / 0.0322` |
| `1×513` | `v_amax` | **`False`** | `4.883e-04 / 4.648e-10` | `0.1094 / 0.0335` | `0.1094 / 0.0335` |
| `2×129` | `v_amax` | **`False`** | `2.441e-04 / 4.621e-10` | `0.1172 / 0.0319` | `0.1172 / 0.0319` |

**Numerical negatives:** 6/15 cases are not bitwise equal to `s37_base` (max `9.766e-04`, mean `<= 1.848e-09`, single-ULP-level BF16/tile-order difference). Both `base` and `fold2` exhibit identical `~2.8%–3.3%` `rel_l2` vs BF16 SDPA (up to `0.1406` max abs), inherent to SageAttention2 INT8/FP8 quantization.

## 8. Summary & Status

- **Completed in 1 paid L40S session** (`581.8 s`, `errors={}`, zero relaunch).
- **No promotion performed.** `my_submission/`, prior stages, and official files are untouched.
- **No L4 extrapolation.** Any decision to adopt `s37_decode` (`+1.04%` on `1x4096x32` on L40S) or `s37_prefill` (`+0.70%` standalone on `1x4096x0`, `+0.16%` in `s37_comb`) or tune `ns` requires direct validation on the target L4 environment.
