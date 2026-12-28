# Stage 34 Validation Report — Experimental (First 7/7 L40S Gate PASS; `+3.42%` Paired Over Stage 33; `< 10x` Goal)

> **Status — Experimental Only (Canonical `my_submission/` Untouched):** Inside the single authorized Modal **`NVIDIA L40S`** session (`ap-PkLirRtPFbYhTcpOQ6I3dJ`, `torch 2.14.0+cu130`, `CUDA 13.0.2`), **both `i8_row` Stage 34 candidates (`s34_i8r_nt_ns_n1024` and `s34_i8r_e8_ns_n1024`) PASSED ALL 7/7 accuracy groups** (`>= 98.40%` tie-aware top-1 and mean KL `<= 0.005` on **each** group) — the **first builds in Stages 29–34 to clear 7/7 on L40S**. Winning candidate **`s34_i8r_e8_ns_n1024`** beat preserved Stage 33 `s33_fla16_e8_fp16` by **`+1.90%` in-session `evaluate.py`** (`8.590578x -> 8.754120x`) and **`+3.42%` drift-free 4-scenario paired** (`+3.51%` 5-scored paired; `5/5` wins on `1x4096x0`, `8x512x0`, `32x256x32`, `64x1024x32`, `4/4` on `8x4096x0`, `4/5` on `1x4096x32`). **However, the `> 10x` target was NOT reached** (raw `8.7541x`; Stage 33-baseline-normalized **`9.648x`**; Stage 29-baseline-normalized **`9.047x`**), and thin margins remain on `s32_2025` (`48/3072`) and `b1_stress` (`15/1024`). Canonical `ada-lab/my_submission/` and all official files remain untouched (Stage 31 `090a69d`). Exact tested source of `s34_i8r_e8_ns_n1024` is preserved in [experiments/stage34_candidate/](stage34_candidate/).

> **GPU distinction:** Local runs used **NVIDIA GeForce RTX 4050 Laptop GPU** (6 GiB, `sm_89`, Torch `2.16.0+cu132`, Triton `3.9.0`). The single authorized Modal session (`ap-PkLirRtPFbYhTcpOQ6I3dJ`, `timeout=1200`, `retries=0`, `545.8 s` wall, `rc=0`, `errors={}`) ran on **`NVIDIA L40S`** (`142 SMs`, `45,508.6 MiB`, `96.0 MB L2`, `sm_89`, driver `620.70.10`, container `CUDA Version 13.0.2` / `torch 2.14.0+cu130` / `cuda 13.0`, `nvcc 13.0`, `triton 3.8.0`) — **NOT** NVIDIA L4 (24 GiB, 58 SMs). No L4 result is claimed.

Raw evidence:
- Modal L40S JSON: [l40s_stage34.json](results/stage34/l40s_stage34.json)
- Modal L40S live log: [modal_l40s.log](results/stage34/modal_l40s.log)
- Progress log: [PROGRESS.md](results/stage34/PROGRESS.md)
- Exact preserved winning candidate source (17 `.py`/`.cu` files, SHA-256 matched to `experiments/.build/s32/s34_i8r_e8_ns_n1024`): [stage34_candidate/](stage34_candidate/)
- Local JSONs: [ablate_s32.json](results/stage34/ablate_s32.json), [i8r_acc.json](results/stage34/i8r_acc.json), [bench_prefill_gemm.json](results/stage34/bench_prefill_gemm.json), [bench_s34_quick.json](results/stage34/bench_s34_quick.json), [bench_s34_part2.json](results/stage34/bench_s34_part2.json), [bench_d32_sk.json](results/stage34/bench_d32_sk.json), [pair_4050.json](results/stage34/pair_4050.json), [long_odd_4050.json](results/stage34/long_odd_4050.json), [s34_g128_nt_ns_gate.json](results/stage34/s34_g128_nt_ns_gate.json), [s34_i8r_nt_ns_n1024_gate.json](results/stage34/s34_i8r_nt_ns_n1024_gate.json), [s34_i8r_e8_ns_n1024_gate.json](results/stage34/s34_i8r_e8_ns_n1024_gate.json) (plus rejected `N >= 128` local gates [s34_i8r_nt_ns_gate.json](results/stage34/s34_i8r_nt_ns_gate.json) and [s34_i8r_e8_ns_gate.json](results/stage34/s34_i8r_e8_ns_gate.json)).

## 1. Stage 34 Experimental Candidates (Built via `build_s33.py(..., fp16_s0=False, d32_evict_bn16=True)`)

All 3 Stage 34 candidates ([build_s34.py](build_s34.py)) share:
- **GDN prefill `fla_vn_bv16` + `splitt_p8` hybrid** (unchanged from Stage 33 `gdn_fe_s33.py`).
- **Stage 32 FP12 MMA S0** (`fp16_s0=False`, restoring fast `0.923 ms` flush vs `1.248 ms` FP16 MMA; Stage 34 tested `grid <= 512`, which regressed — see Section 5).
- **`d32_w8a16` `evict_first` + `BN=16 (nw=2)` for `N <= 1024`** (`d32_evict_bn16=True`, [quant_gemm_s34.py](quant_gemm_s34.py)).
- **`EVEN_MN` pointer-increment fast path** in Triton `w8a8_g128_gemm` (masked fallback preserved for arbitrary shapes; Stage 34 reverted the `128x64` override for `N>=4096, K=1024` after `pair_4050.json` showed `8x512x0` `0.9841x`).
- **BF16 SDPA prefill fallback for `T <= 512`** (`use_sage = T > 512`, SageAttention2 retained for `T > 512`).

Per-candidate differences:
1. **`s34_g128_nt_ns`**: All-W8 B1 decode (`s32_cand_nt` base) + `g128` prefill.
2. **`s34_i8r_nt_ns_n1024`**: Same + **pure Triton per-row INT8 prefill for `N >= 1024`** ([quant_gemm_s34.py](quant_gemm_s34.py), [i8_row_s34.cu](i8_row_s34.cu)):
   - Full-K `int32` inner accumulator (eliminates per-128-group `int32 -> fp32` rescaling inside the K-loop and avoids `torch._int_mm`'s `int32` HBM/L2 scratch round-trip).
   - Block-Hadamard rotations `H_1024` (on `K=1024` projections: `qkvz`, `qkv`, fused MLP `gate+up`), `H_2048` (`out_proj`, `o_proj`), and `H_128` (`down_proj`), with single-quant `rmsnorm_1024_q8_h1024_row_launch`, `h128_q8_to_h2048_i8r_launch`, and `h128_q8_to_row_i8_3584_launch`.
   - `OutOfResources` fallback (`num_stages=3 -> 2`) on `_w8a8_i8_row_mlp_swiglu_h128_q8_kernel`.
   - `N < 1024` falls back to exact `w8a8_g128` (prevents `b1_stress` failure seen at `N >= 128`).
3. **`s34_i8r_e8_ns_n1024`** *(winning experimental build, saved in [stage34_candidate/](stage34_candidate/))*: Same `i8_row` prefill + `e8` B1 decode (`s32_cand_e8_nt` base: W8 edges `0..7` and `16..23`, W6 mid `8..15`, W4g64 `cap=512` LM head, PTX `L2::evict_last`).

All 24 layers, all tokens, full vocabulary `248,320`, and arbitrary valid shapes are preserved; Part 1 standalone kernels are unchanged. No benchmark detection, caching, skipping, or global state changes.

## 2. Official Full `evaluate.py` Results on Modal `NVIDIA L40S` (Private Weights, 58/58 Kernel Cases PASS)

All 4 builds ran inside the same Modal `NVIDIA L40S` session (`shared_weights=False`, `5/5` kernels, `58/58` cases PASS on every build):

| Build | `prefill_b1_t4096` (`base`) | `prefill_b8_t512` (`base`) | `decode_b1_ctx512` (`base`) | `decode_b32_ctx256` (`base`) | **Session Geomean** | vs `s33` in-sess | `dev` (1,712) |
|---|---:|---:|---:|---:|---:|---:|---|
| `s33_fla16_e8_fp16` *(ref)* | `26.710 ms` (`8.5056x`, `227.19`) | `22.051 ms` (`7.8171x`, `172.05`) | **`1.278 ms`** (`12.8047x`, `16.31`) | `2.671 ms` (`6.3969x`, `17.07`) | `8.590578x` | `1.0000x` | `18` (`0.001906`) |
| `s34_g128_nt_ns` | `27.149 ms` (`8.3709x`, `227.50`) | `22.070 ms` (`7.8254x`, `171.70`) | `1.304 ms` (`12.6567x`, `16.50`) | **`2.554 ms`** (`6.5702x`, `17.04`) | `8.591014x` | `+0.01%` | `22` (`0.001825`) |
| `s34_i8r_nt_ns_n1024` | `25.774 ms` (`8.8198x`, `226.70`) | `20.852 ms` (`8.2556x`, `172.14`) | `1.319 ms` (`11.8028x`, `15.43`) | `2.571 ms` (`6.8141x`, `17.76`) | `8.747828x` | `+1.83%` | `20` (`0.002024`) |
| **`s34_i8r_e8_ns_n1024`** | **`25.597 ms` (`8.8712x`, `227.00`)** | **`20.841 ms` (`8.3086x`, `173.08`)** | `1.293 ms` (`11.8456x`, `15.23`) | `2.560 ms` (`6.7264x`, `17.22`) | **`8.754120x`** | **`+1.90%`** | `20` (`0.002053`) |

> **Honest baseline variance disclosure:** In Stage 33's L40S session, eager baselines ran `18.262–18.797 ms` (`decode_b1_ctx512`) and `19.222–20.259 ms` (`decode_b32_ctx256`), giving `s33_fla16_e8_fp16` **`9.3294862934x`**. In Stage 34's session, baselines ran `15.226–16.498 ms` and `17.035–17.762 ms`, so the **exact same** `s33_fla16_e8_fp16` scored `8.590578x` (nearly identical submission latencies `26.24/21.76/1.273/2.666` vs `26.71/22.05/1.278/2.671 ms`). Therefore the **drift-free** comparison is the paired interleaved table below: `s34_i8r_e8_ns_n1024` is **`1.034172x`** over `s33_fla16_e8_fp16` (`9.648x` normalized to Stage 33's `9.3295x` session; `9.047x` normalized to Stage 29's historical `8.2436x` using the recomputed `s33 vs s29` 4-scenario ratio `1.061154x` from `l40s_stage33.json`, note Stage 33 report text rounded/listed `1.0626x`). Neither raw nor baseline-normalized reaches `> 10x`.

Kernel speedups (`58/58` cases passed on all 4 builds):
- `s33_fla16_e8_fp16`: `conv1d_pre 23.56x`, `conv1d_dec 4.33x`, `gdn_pre 17.82x`, `gdn_dec 4.68x`, `gated_rms 6.19x`
- `s34_g128_nt_ns`: `conv1d_pre 23.52x`, `conv1d_dec 4.31x`, `gdn_pre 17.92x`, `gdn_dec 4.67x`, `gated_rms 6.17x`
- `s34_i8r_nt_ns_n1024`: `conv1d_pre 23.51x`, `conv1d_dec 4.35x`, `gdn_pre 18.12x`, `gdn_dec 4.67x`, `gated_rms 6.20x`
- `s34_i8r_e8_ns_n1024`: `conv1d_pre 23.52x`, `conv1d_dec 4.35x`, `gdn_pre 17.84x`, `gdn_dec 4.69x`, `gated_rms 6.03x`

Detail for `s34_i8r_e8_ns_n1024`: `conv1d_pre` (`1x4096: 0.1976 ms 21.59x`, `4x2048: 0.3625 ms 23.84x`, `1x16384: 0.6820 ms 25.26x`), `conv1d_dec` (`1: 5.24x`, `32: 4.45x`, `256: 3.53x`), `gdn_pre` (`1x4096: 0.3932 ms 16.14x`, `4x2048: 0.4127 ms 20.28x`, `1x16384: 1.6323 ms 17.33x`), `gdn_dec` (`1: 8.12x`, `32: 2.78x`, `256: 4.57x`), `gated_rmsnorm` (`16: 6.25x`, `4096: 4.24x`, `65536: 4.67x`, `262144: 10.69x`).

## 3. Paired Interleaved Timing on Modal `NVIDIA L40S`

| Shape | `s33 -> s34_g128_nt_ns` (ms, sp, wins) | `s33 -> s34_i8r_nt_ns_n1024` | **`s33 -> s34_i8r_e8_ns_n1024`** | `s34_g128_nt -> s34_i8r_nt` *(isolates `i8r`)* |
|---|---|---|---|---|
| `1x4096x0` | `27.179 -> 27.234` (`0.9980x`, 1/5) | `27.572 -> 26.487` (`1.0410x`, 5/5) | **`27.556 -> 26.512` (`1.0393x`, 5/5)** | `27.741 -> 26.636` (`1.0415x`, 5/5) |
| `8x512x0` | `22.879 -> 22.810` (`1.0030x`, 2/5) | `23.015 -> 21.842` (`1.0537x`, 5/5) | **`23.091 -> 21.880` (`1.0554x`, 5/5)** | `23.321 -> 22.146` (`1.0530x`, 5/5) |
| `8x4096x0` | `198.267 -> 197.201` (`1.0054x`, 4/4) | `200.695 -> 197.708` (`1.0151x`, 4/4) | **`202.017 -> 198.467` (`1.0179x`, 4/4)** | `201.525 -> 198.863` (`1.0134x`, 4/4) |
| `1x512x32` | `39.900 -> 40.860` (`0.9765x`, 0/5) | `39.923 -> 40.890` (`0.9763x`, 0/5) | `39.985 -> 40.046` (`0.9985x`, 0/5) | `40.824 -> 40.899` (`0.9982x`, 0/5) |
| `1x4096x32` | `42.913 -> 43.745` (`0.9810x`, 0/5) | `42.998 -> 43.849` (`0.9806x`, 0/5) | **`43.098 -> 43.006` (`1.0021x`, 4/5)** | `43.980 -> 43.830` (`1.0034x`, 4/5) |
| `32x256x32` | `87.654 -> 84.456` (`1.0379x`, 5/5) | `88.057 -> 84.467` (`1.0425x`, 5/5) | **`88.229 -> 84.478` (`1.0444x`, 5/5)** | `84.611 -> 84.627` (`0.9998x`, 2/5) |
| `64x1024x32` | `131.736 -> 125.051` (`1.0535x`, 5/5) | `132.034 -> 124.674` (`1.0590x`, 5/5) | **`132.265 -> 124.569` (`1.0618x`, 5/5)** | `125.924 -> 124.655` (`1.0102x`, 5/5) |
| **4-scen geomean** | `1.003604x` | `1.027922x` | **`1.034172x`** | `1.022832x` |
| **5-scored geomean** | `1.007880x` | `1.029472x` | **`1.035058x`** | `1.024119x` |
| **7-shape geomean** | `1.007549x` | `1.023545x` | **`1.031076x`** | `1.016875x` |

`4-scen` = `(1x4096x0, 8x512x0, 1x512x32, 32x256x32)`; `5-scored` = `(1x4096x0, 8x512x0, 8x4096x0, 1x4096x32, 64x1024x32)`. MADs on `s33 -> s34_i8r_e8_ns_n1024` were `<= 0.174 ms` (`0.006–0.116 ms` on candidate). Restoring `fp12_mma` + `d32_evict_bn16` gave `-3.751 ms` on `32x256x32` and `-7.696 ms` on `64x1024x32`; `i8_row` added `-1.105 ms` on `1x4096x0`, `-1.175 ms` on `8x512x0`, `-2.662 ms` on `8x4096x0`, and `-1.270 ms` on `64x1024x32`.

## 4. 7-Group Accuracy Gate & Long-Context Parity

Hard gate: `>= 98.40%` tie-aware top-1 (`<= 16/1024`, `<= 49/3072`) AND mean KL `<= 0.005` on **EACH** of the 7 groups.

### 4.1 Modal `NVIDIA L40S` (`torch 2.14.0+cu130`, Private-Run Checkpointed)

| Build | `dev` (1,712) | `b1_stress` (1,024) | `b1_stress_2` (1,024) | `s32_810` (3,072) | `s32_1234` | `s32_2025` | `s32_31415` | `s32` tot / KL | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s33_fla16_e8_fp16` | `18` (`0.00191`) | `14` (`0.00292`) | `16` (`0.00243`) | **`54` (`0.00216`) FAIL** | `35` (`0.00209`) | `49` (`0.00216`) | `30` (`0.00214`) | `168` / `0.002134` | **6/7** |
| `s34_g128_nt_ns` | `22` (`0.00183`) | `16` (`0.00225`) | `14` (`0.00187`) | **`52` (`0.00213`) FAIL** | `34` (`0.00207`) | `47` (`0.00214`) | `32` (`0.00211`) | `165` / `0.002112` | **6/7** |
| **`s34_i8r_nt_ns_n1024`** | `20` (`0.00202`) | `16` (`0.00225`) | `14` (`0.00187`) | **`44` (`0.00228`)** | **`24` (`0.00218`)** | `48` (`0.00229`) | `36` (`0.00222`) | **`152`** / `0.002243` | **7/7 PASS** |
| **`s34_i8r_e8_ns_n1024`** | `20` (`0.00205`) | **`15` (`0.00290`)** | **`7` (`0.00238`)** | **`44` (`0.00228`)** | **`24` (`0.00218`)** | `48` (`0.00229`) | `36` (`0.00222`) | **`152`** / `0.002243` | **7/7 PASS** |

Honest tradeoff: switching `N >= 1024` prefill from `g128` to `i8_row` (`H_1024`/`H_2048`/`H_128` with full-K `int32` accumulation) dropped `s32_810` `52 -> 44`, `s32_1234` `34 -> 24`, and total `s32` misses `165 -> 152` on L40S, **but** slightly raised mean `s32` KL (`0.002112 -> 0.002243`) and left thin top-1 margins: `s32_2025` is `48/3072 = 98.4375%` (1-miss margin), `s34_i8r_e8_ns_n1024` `b1_stress` is `15/1024 = 98.5352%` (1-miss margin), and `s34_i8r_nt_ns_n1024` `b1_stress` is `16/1024 = 98.4375%` (0-miss margin).

### 4.2 Long-Context & Odd-Shape Parity Probes (Including Small Long Probe Negative)

| Build | L40S `1x4096+32` (`n=33`) | L40S `8x512+8` (`n=72`) | 4050 `1x4096+8` (`n=9`) | **4050 `1x1024+8` (`n=9`)** | 4050 Odd (`1x137, 3x513, 2x1025`) |
|---|---|---|---|---|---|
| `s33_fla16_e8_fp16` | `0/33` (`1.21e-6`) | `1/72` (`0.001999`) | — | — | — |
| `s34_g128_nt_ns` | `0/33` (`1.75e-6`) | **`0/72` (`0.001711`)** | `0/9` (`2.24e-7`) | `1/9` (`0.002025`) | OK |
| `s34_i8r_nt_ns_n1024` | `0/33` (`2.14e-6`) | `1/72` (`0.001983`) | `0/9` (`5.16e-7`) | `1/9` (`0.004519`) | OK |
| `s34_i8r_e8_ns_n1024` | `0/33` (`1.81e-6`) | `1/72` (`0.001983`) | `0/9` (`4.38e-7`) | **`1/9` (`0.005803`) > 0.005** | OK |

> **Small long probe negative:** On the 9-token local RTX 4050 `1x1024+8` check (`long_odd_4050.json`), `s34_i8r_e8_ns_n1024` recorded `1/9` misses and mean KL **`0.005803`** (above `0.005` on that tiny sample; `s34_i8r_nt_ns_n1024` was `0.004519`, `s34_g128_nt_ns` was `0.002025`). Longer `1x4096+32` (`L40S`) and `8x512+8` (`L40S`) stayed well under `0.005` (`<= 1.98e-3`).

## 5. Microbench Results & Negative Findings

### 5.1 Modal `NVIDIA L40S` Microbenches (`l40s_stage34.json`)
- **Prefill GEMMs (`g128` vs `i8_row`, ms):**
  - `M=4096`: `8192x1024` `0.2867 -> 0.2560 (64x128)` / `0.2427 (128x128_w8)`; `5120x1024` `0.1838 -> 0.1638 / 0.1587`; `1024x2048 r=1` `0.0947 -> 0.0809 / 0.0737`; `1024x3584 r=1` `0.1357 -> 0.1101 / 0.1039`; **fused MLP `0.2452 -> 0.2181 (1.1244x)`**. *(Note: `128x128_w8` beats `64x128_w4` at `M=4096` on L40S — unused free win for Stage 35!)*
  - `M=32768`: `8192x1024` `2.0117 -> 2.0132` (tied, `128x128_w8=2.5539`); `5120x1024` `1.6927 -> 1.3056`; `1024x2048 r=1` `0.6589 -> 0.5207`; `1024x3584 r=1` `1.0880 -> 0.8253`; **fused MLP `2.3025 -> 1.8775 (1.2263x)`**.
- **BF16 SDPA vs SageAttention2 (6L delta):** `32x256`: `0.1085 vs 0.2104 ms` (`-0.611 ms` / 6L); `8x512`: `0.0870 vs 0.1597 ms` (`-0.436 ms` / 6L); `1x4096`: `0.4029 vs 0.3917 ms` (`+0.068 ms` / 6L — confirms `T > 512` guard).
- **NEGATIVE — `flush_grid=512` regressed on L40S:** `B=32`: `grid256=0.9232 ms` vs `grid512=1.0829 ms` (**`0.8525x`, 17.3% slower**); `B=64`: `grid256=1.8417 ms` vs `grid512=2.1555 ms` (**`0.8544x`, 17.0% slower**). Reverting `grid <= 512` back to `grid <= 256` recovers `~0.16 ms` (`B=32`) / `~0.31 ms` (`B=64`) immediately.
- **`d1_n1024_warps` (`WARPS=8` vs `4`):** Neutral on `1x1024x3584` (`0.0061/0.0061`) and `1x1024x2048` (`0.0060/0.0060`), neutral on `1x8192x1024` (`0.0072/0.0072`), `1.1206x` on `1x7168x1024` (`0.0092 -> 0.0082 ms`).

### 5.2 Other Negatives & Limitations
- **`1x512x32` slight regression:** `s34_i8r_e8_ns_n1024` `39.985 -> 40.046 ms` (`+0.060 ms`, `0.9985x`, `0/5` wins).
- **Extra weight memory for `i8_row`:** Keeping both `g128` (for `B < 1024` / decode) and `i8_row` (for `N >= 1024` prefill) body weights adds **`474.00 MiB` INT8 + `1.52 MiB` FP32 scales = `475.52 MiB`** (fine on 45.5 GiB L40S and 6 GiB RTX 4050, worth noting for tighter VRAM targets).
- **Rejected `i8_row` at `N >= 128`:** `s34_i8r_nt_ns` (`b1_stress=18/1024`) and `s34_i8r_e8_ns` (`b1_stress=20/1024`) failed locally, motivating the `N >= 1024` threshold.
- **Local RTX 4050 rejections:** `s34_g128_nt_ns` passed 7/7 locally (`40/3072`) yet failed `s32_810` (`52/3072`) on L40S; `g128` `128x64` override for `N>=4096, K=1024` regressed `8x512x0` (`0.9841x`, 0/4) and was reverted; `d32` `SPLIT_K` (`bench_d32_sk.json`), `BF16` cuBLAS (`2.2x` slower than `g128`), `FP8 E4M3` (weight rel L2 `0.0264` vs INT8 `0.0064`), and flat-loop `g256`/`g512` were all rejected.
- **`ablate_s32.json` key insight:** `no_sage` cut total local `s32` misses `157 -> 144` (KL `0.00213 -> 0.00211`); `bf16_lm` cut `s32` KL `0.00213 -> 0.00155` but had `160` misses vs `157` (`gdn_pre_unfused`: `150`, `gdn_pre_bt32`: `160`).

## 6. Reproducibility & Next Steps (Stage 35 Hints, Not Executed)

- Exact winning source: [experiments/stage34_candidate/](stage34_candidate/) (identical SHA-256 to `experiments/.build/s32/s34_i8r_e8_ns_n1024/*.{py,cu}`).
- Rebuild: `PYTHONPATH=$PWD ../.venv/bin/python experiments/build_s34.py`
- Parity / long-odd / local 7-group gates: `test_i8_row_s34.py`, `test_long_s34.py`, `gate34.py`
- Single Modal L40S run (already executed once — do NOT re-launch): `modal run experiments/modal_s34_l40s.py`
- High-ROI Stage 35 leads to close the remaining `~0.35x` gap toward `> 10x` while widening `s32_2025` / `b1_stress` margins:
  1. Revert `flush_grid` `512 -> 256` (`-0.16 ms` on `B=32`, `-0.31 ms` on `B=64`).
  2. Switch `i8_row` tile at `M=4096` (and `M <= 8192`) to **`128x128_w8_s3`** (L40S microbench: `-5%` to `-10%` across all 4 GEMMs!).
  3. Investigate faster `B=1` decode (`w8g128_gemm_a16` / `w6`) and `conv1d_prefill` / `gdn_prefill` `8x512` to push `p1`/`p8`/`d1`/`d32` past `10x` without losing the 7/7 L40S gate.
