# Modal `NVIDIA L40S` Validation Report (Scoring Container: `torch 2.14.0 / CUDA 13.0.2 / sm_89`)

> **Important GPU distinction:** Every measurement in this report ran on **`NVIDIA L40S` (48 GB, 142 SMs, 96 MB L2, 864 GB/s, `sm_89` Ada)** — **NOT** an NVIDIA L4 (24 GB, 58 SMs). L4 results remain pending because Modal's L4 pool stayed at `0` containers even without `qwen35-weights` volume pinning (`ap-PVfAR6sUAYZ8eP15LArjzx`). `L40S` started in `< 5 s` with the exact scoring stack (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, Python 3.12, `torch==2.14.0+cu130`, `triton==3.8.0`).

Raw JSON: [l40s_unified_sweep.json](results/l40s_unified_sweep.json). Launcher: [modal_l40s_sweep.py](modal_l40s_sweep.py).

## 1. `evaluate.py` (Private Weights, 58/58 Kernel Cases Passed on All 4 Builds — `L40S`, 142 SMs)

| Build | `prefill_b1_t4096` | `prefill_b8_t512` | `decode_b1_ctx512` | `decode_b32_ctx256` | **`L40S` Geomean** | `dev` KL (misses ≤24) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`stage29_w5_k512_dn_fp12`** | **32.48 ms (7.04×)** | 22.05 ms (7.86×) | **1.265 ms (12.96×)** | 2.674 ms (6.44×) | **8.2436×** | **0.001667 (20/24)** |
| `stage29_w4_dn_fp12` | 32.58 ms (6.98×) | **21.97 ms (7.84×)** | 1.292 ms (12.18×) | 2.677 ms (6.39×) | 8.0786× | 0.001684 (20/24) |
| `stage28_w4_dn_fp10` | 39.13 ms (5.82×) | 22.86 ms (7.58×) | 1.297 ms (12.66×) | **2.630 ms (6.61×)** | 7.7938× | 0.001729 (19/24) |
| `stage29_w5_k512_dn_fp12_bt16` | 39.12 ms (5.79×) | 22.67 ms (7.62×) | 1.276 ms (12.89×) | 2.677 ms (6.44×) | 7.7796× | 0.001670 (19/24) |

Kernel speedups (`stage29_w5_k512_dn_fp12`, `L40S`, 58/58 PASS): `conv1d_prefill 23.69×`, `conv1d_decode 4.19×`, `gdn_prefill 17.89×`, `gdn_decode 4.52×`, `gated_rmsnorm 6.05×`.

## 2. Stress Accuracy Matrix on Exact Scoring Stack (`torch 2.14.0 / CUDA 13.0.2`)

| Build | `dev` (1,712) | `s32_810` (3,072) | `s32_1234` (3,072) | `s32_2025` (3,072) | `b1_stress` (1,024) |
| --- | --- | --- | --- | --- | --- |
| **`stage29_w5_k512_dn_fp12`** | **0.001667 (20)** | **0.001584** (50) | **0.001551 (39)** | **0.001623** (45) | **0.003744 (21)** |
| `stage29_w4_dn_fp12` | 0.001684 (20) | 0.001584 (50) | 0.001551 (39) | 0.001623 (45) | 0.003763 (21) |
| `stage29_w5_k512_dn_fp12_bt16` | 0.001670 (19) | 0.001584 (50) | 0.001551 (39) | 0.001623 (45) | 0.003777 (20) |
| `stage28_w4_dn_fp10` | 0.001729 (19) | **0.001742 (54)** | 0.001680 (39) | **0.001755 (55)** | 0.003796 (20) |

Key takeaways:
- **`stage28_w4_dn_fp10` failed our strict `s32` KL gate on `torch 2.14.0`** (`810 = 0.001742 / 54`, `2025 = 0.001755 / 55`), validating the `diag_chaos29` risk audit.
- **All three `fp12` builds keep `s32_810` KL at `0.001584`** (`0.000156` headroom) and **`dev` misses at `19–20/24`** (4–5 misses of buffer on the real scoring stack!). Note honestly that `s32_810` misses jumped `41 → 50` on `torch 2.14.0` across all three `fp12` builds despite *lower* KL (`0.001584` vs `0.001615`), while `dev` improved `24 → 20` and `1234`/`2025` stayed `39`/`45`.

## 3. Previously-OOM'd Part 1 Shapes & Part 2 Final E2E Shapes (`l4_scoring_probe.py`, `L40S` 48 GB)

All 10 Part 1 shapes passed on both `stage29_w4_dn_fp12` and `stage29_w5_k512_dn_fp12` (including the 3 shapes that OOM'd on 6 GB RTX 4050):
- `gdn_prefill 64x512`: **PASS** (`2.042 ms`, **`18.92×`**)
- `gdn_prefill 1x16384`: **PASS** (`1.631 ms`, **`17.35×`**)
- `gdn_decode 512`: **PASS** (`1.748 ms`, **`4.72×`**, `619.3 GB/s`)
- `gated_rmsnorm 1048576`: **PASS** (`1.236 ms`, **`10.97×`**, `651.6 GB/s`)
- `conv1d_prefill 64x512`: **PASS** (`1.314 ms`, **`26.23×`**, `615.4 GB/s`)
- `conv1d_decode 512`: **PASS** (`0.101 ms`, **`3.69×`**, `621.1 GB/s`)

Part 2 final E2E (`stage29_w5_k512_dn_fp12`, private weights, `L40S`):
- `prefill_b1_t4096`: `32.27 ms` (**`7.07×`**, VRAM `3.77 GB`)
- `prefill_b8_t512`: `21.53 ms` (**`7.94×`**, VRAM `3.77 GB`)
- `prefill_b8_t4096`: `207.32 ms` (**`8.35×`**, VRAM `5.09 GB` vs base `9.27 GB`) — `w4_dn_fp12` was `213.88 ms` (`8.06×`)
- `decode_b1_ctx4096`: `41.88 ms` (`1.31 ms/step`, **`11.56×`**)
- `decode_b64_ctx1024`: `127.45 ms` (`3.98 ms/step`, **`5.29×`**, VRAM `6.22 GB` vs base `19.74 GB`!)

Part 3 long-context drift (`stage29_w5_k512_dn_fp12`): `dev_test_set` PASS (`20/1712`, `1.67e-3`), `long_b1_t2048_d32` PASS (`0/32`, `5.24e-5`), `long_b1_t4096_d32` PASS (`0/32`, `1.26e-6`), `long_b8_t512_d32` PASS (`4/256`, `1.80e-3`), `long_b16_t1024_d16` PASS (`4/256`, `1.82e-3`); `long_b1_t1024_d32` FAIL (`1/32` = `0.9688`, `3.03e-3`). *(Part 4 threw on missing `**kwargs` in `l4_scoring_probe.py`'s `w_w8a8` wrapper; now fixed.)*

## 4. Paired Interleaved `L40S` Matrix
- **`stage28_w4_dn_fp10` → `stage29_w4_dn_fp12`**: `1x4096x0` **`1.2056×`** (`38.690 → 32.092 ms`, 5/5), `8x512x0` **`1.0415×`** (`23.542 → 22.603 ms`, 5/5), `8x4096x0` **`1.0159×`** (4/4), `1x512x32` `0.9995×`, `1x4096x32` `0.9985×`, `32x256x32` `0.9838×` (`86.53 → 87.95 ms`), `64x1024x32` `0.9851×` (`125.51 → 127.41 ms`).
- **`stage29_w4_dn_fp12` → `stage29_w5_k512_dn_fp12`**: `1x512x32` **`1.0156×`** (`40.188 → 39.571 ms`, 5/5), `1x4096x32` **`1.0173×`** (`42.592 → 41.866 ms`, 5/5); all other shapes tied (`0.9960–1.0007×`). **`w5_k512` is strictly faster AND safer than `w4_k2048` on `L40S`!**
- **`stage29_w5_k512_dn_fp12` (`BT=32`) → `bt16`**: `1x4096x0` **`0.8267×`** (`32.118 → 38.852 ms`, 0/5), `8x512x0` **`0.9678×`** (`23.053 → 23.821 ms`, 0/5), `8x4096x0` `0.9864×` (0/4). Because `B*H <= num_sms` automatically triggers `BT=32 w8 s3` for `B=8` on 142-SM `L40S` (128 ≤ 142), **`BT=32 w8 s3` wins across every prefill shape on wide Ada.**

## 5. `Split-T` & `FLA chunk_h` on 142-SM `L40S` (Biggest Stage 30 Opportunity!)

| Shape | `1pass_bt16_w4s2` | `1pass_bt32_w8s3` | **`splitt_p4_bt32`** | **`fla_bt64_bv32`** | Best Gain (18L) |
| --- | ---: | ---: | ---: | ---: | --- |
| `1x4096` | 1.0204 ms | 0.6687 ms (1.53×) | **0.4439 ms (2.30×)** | **0.4009 ms (2.55×)** | **`+11.15 ms` (`2.55×`)** |
| `1x16384` | 4.1272 ms | 2.6214 ms (1.57×) | **1.4888 ms (2.77×)** | 2.1775 ms (1.90×) | **`+47.49 ms` (`2.77×`)** |
| `2x4096` | 1.0834 ms | 0.7214 ms (1.50×) | **0.7014 ms (1.54×)** | 0.9421 ms (1.15×) | **`+6.88 ms` (`1.54×`)** |
| `8x512` | 0.1894 ms | **0.1633 ms (1.16×)** | *(not run)* | 0.3722 ms (0.51×) | **`+0.47 ms` (`1.16×`)** |

Parity on `(1, 4096)`: `splitt_p4_bt32` matches `1pass_bt32_w8s3` almost identically (`y_rel=0.009008, S_rel=0.002808` vs `0.009004, 0.002807`).
Adding **`splitt_p4_bt32`** for `T >= 4096` when `B * H <= num_sms` (keeping `1pass_bt32_w8s3` for `T < 4096` and `1pass_bt16_w4s2` when `B * H > num_sms`) is projected to cut `L40S` `prefill_b1_t4096` from `32.5 ms → ~28.4 ms` (`~8.1×`), and similarly boost 58-SM L4 where `B=1` leaves `42/58` SMs idle.
