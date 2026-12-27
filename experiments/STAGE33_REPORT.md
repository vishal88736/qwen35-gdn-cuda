# Stage 33 Validation Report — Experimental / Held Back (Beats Stage 29 Speed by `+5.26%` In-Session / `+6.26%` Paired)

> **HOLD / NOT RELEASE-READY:** Because the hard per-group gate requires **>= 98.40% tie-aware top-1 and mean KL <= 0.005 on EACH of the 7 groups**, **none** of the 4 evaluated builds (including preserved Stage 29 `stage29_w5_k512_dn_fp12`) passed all 7/7 groups on Modal `NVIDIA L40S` (`torch 2.14.0+cu130`). All 3 Stage 33 candidates passed `dev`, `b1_stress`, `b1_stress_2`, `s32_1234`, `s32_2025`, and `s32_31415` (**6/7**), and passed `long_1x4096_d32` (**0/33** misses, `KL <= 1.75e-6`), **but failed `s32_810` (`54/3072 = 98.24%` vs `50/3072 = 98.37%` for Stage 29/31/32)**. Stage 33 is therefore preserved as **experimental only** — canonical `ada-lab/my_submission/` was **not modified** (remains Stage 31 `090a69d`).

> **GPU distinction:** Local preflight ran on **NVIDIA GeForce RTX 4050 Laptop GPU** (6 GiB, `sm_89`, Torch `2.16.0+cu132`, Triton `3.9.0`). The single authorized Modal session (`ap-wfWHa4iXitEDSkIu2RBQg8`, `timeout=1200`, `retries=0`, `548.6 s` wall, `rc=0`, `errors={}`) ran on **`NVIDIA L40S`** (`142 SMs`, `45,508.6 MiB`, `96.0 MB L2`, `sm_89`, driver `620.70.10`, Torch `2.14.0+cu130`, CUDA `13.0.2` / `13.0`, Triton `3.8.0`) — **NOT** NVIDIA L4 (24 GiB, 58 SMs). No L4 result is claimed.

Raw evidence:
- Modal L40S JSON: [l40s_stage33.json](results/stage33/l40s_stage33.json)
- Modal L40S live log: [modal_l40s.log](results/stage33/modal_l40s.log)
- Local progress log: [PROGRESS.md](results/stage33/PROGRESS.md)
- Local preflight JSONs: [local_preflight.json](results/stage33/local_preflight.json), [bench_d32.json](results/stage33/bench_d32.json), [ablate_s32.json](results/stage33/ablate_s32.json), [s33_fla16_e8_fp16_gate.json](results/stage33/s33_fla16_e8_fp16_gate.json), [s33_fla16_force_local_gate.json](results/stage33/s33_fla16_force_local_gate.json)

## 1. Summary of Stage 33 Experimental Candidates

All 3 isolated builds live in `experiments/.build/s32/s33_*` (built by [build_s33.py](build_s33.py) on top of Stage 32 experimental `s32_cand_e8_nt` or `s32_cand_nt`, leaving `my_submission/`, `gdnbench/`, `data/`, `evaluate.py`, old results, and `stage29_w5_k512_dn_fp12` untouched):

1. **`s33_fla16_e8_fp16`** (top speed):
   - **GDN prefill `fla_vn_bv16` + `splitt_p8` hybrid ([gdn_fe_s33.py](gdn_fe_s33.py)):** Integrates Stage 30 `FLA BT=64` with **in-place `vn_bf` overwrite** (`_fla_h_vn_kernel` overwrites `u_ptr` with `vn_bf` and reads `w_ptr` with `eviction_policy="evict_first"`, eliminating both `tl.dot(w, S_bf)` matmuls and the entire `16.8 MB` `w` read in `_fla_o_vn_gated_q8_kernel`, cutting L2 working set `~92 -> ~75 MB`), **`BV_h=16`** (`128` CTAs on `B=1`, 1 wave on 142-SM L40S vs `64` CTAs with `BV_h=32`), gated strictly by `num_sms >= 48 and l2_mb >= 64.0 and B * H <= num_sms // 2 and T >= 2048 and B * T <= 4096`. Falls back to `Split-T BT=32, P <= 8` on `B * T > 4096` (`1x16384`, `2x4096`) and keeps `8x512` on `1pass BT=32 w8 s3`. Arbitrary `(B, T)` shapes supported with masked tails.
   - **B1 decode (`e8`):** Inherited from `s32_cand_e8_nt` (W8 edges layers `0..7` and `16..23`, W6 mid `8..15`, W4g64 `cap=512` LM head, kernel-local PTX `L2::evict_last`).
   - **`B=32` `w8a16_rowmaj` tile fix:** Added `eviction_policy="evict_first"` on streaming weights/scales and switched `N <= 1024` (`w_dn`, `w_out`, `w_o`) from `BN=64` (`16` CTAs) to **`BN=16, nw=2` (`64` CTAs)**.
   - **Exact FP16 S0 + MMA flush ([fp16_mma_win32_s33.cu](fp16_mma_win32_s33.cu)):** Replaced FP12 S0 checkpointing at `B >= 32` with exact FP16 S0 (zero `pack_s0_fp12_launch`) and a Tensor-Core `mma.sync.aligned.m16n8k16` FP16 flush (`grid <= 512`).
2. **`s33_fla16_nt_fp16`** (maximum B1 margin): Same as `s33_fla16_e8_fp16`, built on `s32_cand_nt` (W8 on all 24 layers for B1).
3. **`s33_splitt8_e8_fp16`**: Same as `s33_fla16_e8_fp16`, using pure `Split-T BT=32, P <= 8` (`128` CTAs on `B=1`) instead of `FLA BT=64`.

Part 1 standalone kernels (`conv1d_*`, `gdn_*`, `gated_rmsnorm`) are unchanged from Stage 31. All 24 layers, all tokens, and full vocab `248,320` are preserved.

## 2. Official Full `evaluate.py` Results on Modal `NVIDIA L40S` (Private Weights, 58/58 Kernel Cases PASS)

All 4 builds were evaluated inside the same single Modal `NVIDIA L40S` session (`torch 2.14.0+cu130`, `CUDA 13.0`, `triton 3.8.0`):

| Build | `prefill_b1_t4096` | `prefill_b8_t512` | `decode_b1_ctx512` (`base`) | `decode_b32_ctx256` (`base`) | **Session Geomean** | vs `stage29` | `dev` (1,712) |
|---|---:|---:|---:|---:|---:|---:|---|
| `stage29_w5_k512_dn_fp12` *(preserved ref)* | `32.195 ms` (`7.0643x`) | `21.678 ms` (`7.9603x`) | `1.269 ms` (`14.6753x`, `18.566`) | `2.673 ms` (`7.4780x`, `19.861`) | **`8.863245x`** | `1.0000x` | `20` (`1.667e-3`) |
| **`s33_fla16_e8_fp16`** *(exp)* | **`26.243 ms` (`8.6994x`)** | `21.756 ms` (`7.9234x`) | `1.273 ms` (`14.7734x`, `18.788`) | **`2.666 ms` (`7.4396x`, `19.814`)** | **`9.329486x`** | **`+5.26%`** | **`18`** (`1.906e-3`) |
| **`s33_splitt8_e8_fp16`** *(exp)* | `28.695 ms` (`7.9398x`) | `21.775 ms` (`7.9200x`) | `1.272 ms` (`14.8232x`, `18.797`) | `2.671 ms` (`7.5973x`, `20.259`) | **`9.173477x`** | **`+3.50%`** | **`18`** (`1.906e-3`) |
| **`s33_fla16_nt_fp16`** *(exp)* | `26.298 ms` (`8.6528x`) | `21.745 ms` (`7.8896x`) | `1.302 ms` (`14.0476x`, `18.262`) | `2.671 ms` (`7.2030x`, `19.222`) | **`9.116577x`** | **`+2.86%`** | **`17`** (`1.866e-3`) |

> **Honest note on baseline variance:** In this L40S session, eager `decode_b1_ctx512` baseline ran `18.26–18.80 ms` and `decode_b32_ctx256` baseline ran `19.22–20.26 ms` (higher than the historical `8.2436x` Stage 29 run's `~16.4 / 17.2 ms`). Therefore the **rigorous, drift-free** comparison is `s33_*` vs `stage29_w5_k512_dn_fp12` **within the same session** (`8.863245x -> 9.329486x`, **`+5.26%`**) and the **paired interleaved table below** (`+6.26%` 4-scenario geomean -> **`8.760x`** normalized to the historical `8.2436098x` Stage 29 run).

Kernel speedups (`58/58` cases passed on all 4 builds):
- `stage29_w5_k512_dn_fp12`: `conv1d_pre 23.62x`, `conv1d_dec 4.36x`, `gdn_pre 19.75x`, `gdn_dec 4.70x`, `gated_rms 6.13x`
- `s33_fla16_e8_fp16`: `conv1d_pre 23.54x`, `conv1d_dec 4.35x`, `gdn_pre 19.83x`, `gdn_dec 4.64x`, `gated_rms 6.13x`
- `s33_fla16_nt_fp16`: `conv1d_pre 23.61x`, `conv1d_dec 4.35x`, `gdn_pre 19.59x`, `gdn_dec 4.67x`, `gated_rms 6.13x`
- `s33_splitt8_e8_fp16`: `conv1d_pre 23.52x`, `conv1d_dec 4.35x`, `gdn_pre 19.85x`, `gdn_dec 4.66x`, `gated_rms 6.19x`

## 3. Paired Interleaved Timing on Modal `NVIDIA L40S` (vs `stage29_w5_k512_dn_fp12`)

| Shape | `s33_fla16_e8_fp16` (ms, sp, wins) | `s33_fla16_nt_fp16` (ms, sp, wins) | `s33_splitt8_e8_fp16` (ms, sp, wins) |
|---|---|---|---|
| **`1x4096x0`** | **`33.000 -> 25.709` (`1.2836x`, 5/5)** | **`33.452 -> 26.299` (`1.2720x`, 5/5)** | **`33.505 -> 28.356` (`1.1816x`, 5/5)** |
| `8x512x0` | `22.576 -> 22.629` (`0.9977x`, 1/5) | `23.034 -> 22.941` (`1.0041x`, 2/5) | `23.144 -> 23.203` (`0.9975x`, 2/5) |
| `8x4096x0` | `202.059 -> 202.056` (`1.0000x`, 2/4) | `205.403 -> 205.095` (`1.0015x`, 4/4) | `210.931 -> 210.599` (`1.0016x`, 2/4) |
| `1x512x32` | `39.528 -> 39.813` (`0.9928x`, 0/5) | `39.576 -> 40.776` (`0.9706x`, 0/5) | `39.628 -> 39.956` (`0.9918x`, 0/5) |
| `1x4096x32` | `41.872 -> 42.994` (`0.9739x`, 0/5) | `42.060 -> 44.179` (`0.9520x`, 0/5) | `42.037 -> 43.337` (`0.9700x`, 0/5) |
| `32x256x32` | `88.228 -> 88.470` (`0.9973x`, 0/5) | `88.446 -> 88.691` (`0.9972x`, 1/5) | `88.732 -> 88.810` (`0.9991x`, 2/5) |
| `64x1024x32` | `128.621 -> 132.107` (`0.9736x`, 0/5) | `128.865 -> 132.333` (`0.9738x`, 0/5) | `128.880 -> 132.950` (`0.9694x`, 0/5) |
| **4-scen paired geom vs `stage29`** | **`1.0626x` (`8.760x` norm)** | **`1.0574x` (`8.717x` norm)** | **`1.0410x` (`8.582x` norm)** |

## 4. 7-Group Accuracy Gate & Long-Context Parity (Modal `NVIDIA L40S`, `torch 2.14.0+cu130`)

Hard gate: `>= 98.40%` tie-aware top-1 AND mean KL `<= 0.005` on **EACH** group.

| Build | `dev` (1,712) | `b1_stress` (1,024) | `b1_stress_2` (1,024) | `s32_810` (3,072) | `s32_1234` | `s32_2025` | `s32_31415` | `1x4096+32` | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `stage29_w5_k512_dn_fp12` | `20` (`0.00167`) | **`21` (`0.00374`) FAIL** | **`17` (`0.00318`) FAIL** | **`50` (`0.00158`) FAIL** | `39` (`0.00155`) | `45` (`0.00162`) | `37` (`0.00163`) | `0/33` (`1.23e-6`) | **4/7** |
| `s33_fla16_e8_fp16` | `18` (`0.00191`) | `14` (`0.00292`) | `16` (`0.00243`) | **`54` (`0.00216`) FAIL** | **`35` (`0.00209`)** | `49` (`0.00216`) | **`30` (`0.00214`)** | `0/33` (`1.21e-6`) | **6/7** |
| `s33_fla16_nt_fp16` | **`17` (`0.00187`)** | **`13` (`0.00227`)** | **`13` (`0.00188`)** | **`54` (`0.00216`) FAIL** | **`35` (`0.00209`)** | `49` (`0.00216`) | **`30` (`0.00214`)** | `0/33` (`1.75e-6`) | **6/7** |
| `s33_splitt8_e8_fp16` | `18` (`0.00191`) | `14` (`0.00292`) | `16` (`0.00243`) | **`54` (`0.00216`) FAIL** | **`35` (`0.00209`)** | `49` (`0.00216`) | **`30` (`0.00214`)** | `0/33` (`1.04e-6`) | **6/7** |

### Why FP16 S0 Was a Net Regression on L40S (Important Negative Finding!)
- **Local RTX 4050 (`torch 2.16.0`):** `fp16_s0` looked helpful (`ablate_s32.json`: `s32_810` `41 -> 36`, `s32_1234` `38 -> 33`; `s33_fla16_e8_fp16_gate.json` with `fp16_mma`: `dev=21`, `s32_810=42(0.00213)`, `s32_1234=37(0.00207)`, `s32_2025=43(0.00214)`, `s32_31415=30(0.00209)`).
- **Modal `L40S` (`torch 2.14.0`):** `fp16_s0` improved `dev` (`20 -> 18/17`), `s32_1234` (`39 -> 35`), and `s32_31415` (`37 -> 30`), lowering total `s32` misses `171 -> 168`, **but worsened `s32_810` (`50 -> 54`, KL `0.00212 -> 0.00216`) and `s32_2025` (`45 -> 49`)**, AND **erased Stage 32's entire `d32`/`d64` W4g64 LM-head speedup**:
  - In Stage 32 (`fp12_mma`), `s32_cand_e8_nt` ran `32x256x32` at **`84.533 ms`** (`-2.75 ms`, 5/5 wins) and `64x1024x32` at **`124.765 ms`** (`-2.46 ms`, 5/5 wins).
  - In Stage 33 (`fp16_mma`), extra `S0` memory traffic (`+75 MB/step` at `B=32`, `+151 MB/step` at `B=64`) plus slower flush (`0.923 -> 1.248 ms`) erased all of that gain (`32x256x32` `88.47 ms`, `64x1024x32` `132.11 ms`).
- **Conclusion:** Keep **`fp12_mma`** (NOT `fp16_mma`) in future Stage 34 builds — `s32_810` (`50` vs `54` on `torch 2.14.0`) is **not** fixed by FP16 S0.

## 5. L40S Microbench Evidence (Guides Stage 34 Directly)

| Microbench | Results (ms, L40S, 64 MB L2 flush) | Winner & Key Insight |
|---|---|---|
| `gdn_prefill 1x4096` | `orig=0.6791`, `splitt_p4=0.4593`, `splitt_p8=0.4700`, `fla_vn_bv32=0.3677`, **`fla_vn_bv16=0.3615`** | **`fla_vn_bv16` (`1.879x`)** beats Stage 30's `0.4009 ms` by `-0.0394 ms/layer` (`-0.71 ms` / 18L)! |
| `gdn_prefill 2x4096` | `orig=0.7526`, **`splitt_p4=0.7249`**, **`splitt_p8=0.7249`**, `fla_vn_bv32=0.9042`, `fla_vn_bv16=1.0224` | Confirms `B*T <= 4096` L2 guard! |
| `gdn_prefill 1x16384` | `orig=2.6609`, `splitt_p4=1.5278`, **`splitt_p8=1.5155`**, `fla_vn_bv32=2.2077`, `fla_vn_bv16=2.1519` | Confirms hybrid `FLA` (`B*T <= 4096`) + `Split-T P<=8` (`B*T > 4096`). |
| `gdn_prefill 8x512` | `orig=0.2017` | Kept untouched. |
| `d32_w8a16 32x1024x3584` | `32x64=0.0195`, `32x32=0.0182`, **`32x16=0.0174`** | `BN=16 (64 CTAs)` cuts `w_dn` by **`10.8%`** (`-0.050 ms/step` / 24L)! |
| `d32_w8a16 32x1024x2048` | `32x64=0.0133`, `32x32=0.0133`, **`32x16=0.0123`** | `BN=16 (64 CTAs)` cuts `w_out`/`w_o` by **`7.5%`** (`-0.024 ms/step` / 24L)! |
| `d32_w8a16 32x8192x1024` | **`32x64=0.0123`**, `32x32=0.0167`, `32x16=0.0174` | Confirms `if N <= 1024` guard! |
| `d32_w8a16 32x7168x1024` | **`32x64=0.0114`**, `32x32=0.0154`, `32x16=0.0151` | Confirms `if N <= 1024` guard! |
| `flush_18l_b32` | **`fp12_mma=0.9230`**, `fp16_mma=1.2484`, `fp16_orig=1.2830` | `fp12_mma` is **`1.35x` faster** than `fp16_mma` on L40S. |

Local negative findings retained:
- `w8_a8_dec` (`B=32`): rejected (`s32_810=49, KL=0.00240`, only `0.001 ms` faster than `ev_32x16`).
- `Split-K` (`sk2/sk4`) on `M=32`: rejected (`0.044–0.050 ms` vs `0.0379 ms` on RTX 4050).
- `s33_fla16_force_local` (forcing `FLA BT=64` onto `T=512`): `b1_stress=18/1024 (0.00289)` FAIL, confirming `T >= 2048` trigger.

## 6. Stage 34 Recommendation (Next Session, Not Run Yet)

Combine:
1. **`fla_vn_bv16` + `splitt_p8` hybrid** (`1x4096x0: 33.00 -> 25.71 ms`, **`1.2836x`**!)
2. **Stage 32's `fp12_mma` S0** (restores `-3.0 ms` on `32x256x32`, `-6.0 ms` on `64x1024x32`, and `s32_810: 54 -> 50`)
3. **`d32_w8a16` `evict_first` + `BN=16 (nw=2)` for `N <= 1024`** (`-2.4 ms` / 32 steps projected)
4. Diagnose `s32_810` (`50/3072` vs max `49/3072` — **1 miss** over threshold on `torch 2.14.0+cu130`!): check `no_sage`, `g64` W8 quantization, `BT=32` prefill, and `fp32` S0/win32 precision; prefer `s32_cand_nt` (`13/1024` on both B1 stress groups) over `e8` (`16/1024` zero-miss margin on `b1_stress_2`).

Projected `fp12_mma + fla_vn_bv16 + d32_ev_bn16`: `1.284x` (`p1`) × `1.00x` (`p8`) × `0.993x` (`d1`) × `~1.055x` (`d32`) → **`~1.077x` paired over Stage 29 (`~8.88x` baseline-normalized, `~9.55x` at this session's baseline)**.

## 7. Reproducibility & Recovery

- Build Stage 33 isolated candidates: `PYTHONPATH=$PWD ../.venv/bin/python experiments/build_s33.py [--with-local-force]`
- Parity tests: `PYTHONPATH=$PWD ../.venv/bin/python experiments/test_gdn_fe_s33.py`
- Local gate (reads frozen `experiments/.build/s32/ref0..25.pt`): `PYTHONPATH=$PWD ../.venv/bin/python experiments/gate33.py s33_fla16_e8_fp16`
- Single Modal L40S session (already executed once): `modal run experiments/modal_s33_l40s.py`
- Canonical `my_submission/` unchanged (`Stage 31`, `090a69d`).
