# Stage 34 Progress Log

Goal: Real measured **> 10x** full `evaluate.py` end-to-end geomean on Modal NVIDIA L40S (`gpu="L40S"`, `timeout<=1200s`, `retries=0`, ONE session authorized), beat Stage 33 `s33_fla16_e8_fp16` (`9.3294862934x`), improve paired scored latencies, and pass **ALL 7 gates** (`>= 98.40%` tie-aware top-1 and mean KL `<= 0.005` EACH on L40S, `torch 2.14.0+cu130`). Keep canonical `my_submission/` and all old results/code untouched.

## Milestones

- [x] Read `STAGE33_REPORT.md`, `STAGE32_REPORT.md`, `build_s33.py`, `gdn_fe_s33.py`, `modal_s33_l40s.py`, `l40s_s33_runner.py`, `gate33.py`, `backbone.py`, `quant_gemm.py`, `batched_lm32.py`, `sage_attn.py`, `s0_fp10_win32.cu`, `w4_lm25.cu`, `rerank25_fast.cu`.
- [x] Profiled `p1 (1x4096)`, `p8 (8x512)`, `d1 (1x512+32)`, `d32 (32x256+32)` locally on RTX 4050 (`../.venv/bin/python`, Torch `2.16.0+cu132`, Triton `3.9.0`).
- [x] Principled `s32` KL/miss attribution & prefill microbenchmarks (`ablate_s32.json`, `i8r_acc.json`, `bench_*.json`):
  - `no_sage` (`BF16 SDPA` for `T <= 512`): `s32` misses `157 -> 144` (KL `0.00213 -> 0.00211`); `32x256` SDPA `1.52x` faster locally (`1.94x` on L40S), `8x512` `1.14x` (`1.84x` on L40S).
  - Pure Triton `i8_row` (`H_1024`/`H_2048`/`H_128`, full-K `int32` acc): beat `g128` across `M=4096` and `M=32768`; rejected `N >= 128` locally (`b1_stress=18/20`), gated to `N >= 1024`.
  - Rejected: `BF16` cuBLAS (`2.2x` slower), `FP8 E4M3` (rel L2 `0.0264` vs `0.0064`), `d32 SPLIT_K`, flat-loop `g256`/`g512`, `g128` `128x64` override for `N>=4096, K=1024`.
- [x] Built 3 isolated Stage 34 candidates on `build_s33(..., fp16_s0=False, d32_evict_bn16=True)` (`s34_g128_nt_ns`, `s34_i8r_nt_ns_n1024`, `s34_i8r_e8_ns_n1024`).
- [x] Local unit parity, odd-shape, long-context, and 7-group gates (`test_i8_row_s34.py`, `test_long_s34.py`, `gate34.py`):
  - All 3 passed 7/7 locally (`s34_g128_nt_ns` `s32=40/35/41/28`, `s34_i8r_*_n1024` `s32=38/38/43/37`).
  - Small long probe negative noted: `1x1024+8` (`n=9`, RTX 4050) gave `1/9 (KL 0.005803 > 0.005)` on `s34_i8r_e8_ns_n1024` (`0.004519` on `nt`, `0.002025` on `g128`).
- [x] Single authorized Modal L40S session completed (`ap-PkLirRtPFbYhTcpOQ6I3dJ`, `gpu="L40S"`, `timeout=1200`, `retries=0`, `545.8 s` wall, `rc=0`, `errors={}`, `torch 2.14.0+cu130`, `CUDA 13.0.2`, `triton 3.8.0`):
  - **58/58 kernel cases PASS** on all 4 builds.
  - **`s33_fla16_e8_fp16` (in-session ref):** `8.590578x` (`p1=26.710, p8=22.051, d1=1.278, d32=2.671 ms`), gate **6/7 FAIL** (`s32_810=54/3072`).
  - **`s34_g128_nt_ns`:** `8.591014x` (`+0.01%`, paired 4-scen `1.0036x`), gate **6/7 FAIL** (`s32_810=52/3072`).
  - **`s34_i8r_nt_ns_n1024`:** `8.747828x` (`+1.83%`, paired 4-scen `1.0279x`, 5-scored `1.0295x`), gate **7/7 PASS** (`dev=20, b1_stress=16, b1_stress_2=14, s32=44/24/48/36`, `s32_kl=0.002243`).
  - **`s34_i8r_e8_ns_n1024` (winner):** **`8.754120x` (`+1.90%` in-session; paired 4-scen `1.0342x`, 5-scored `1.0351x`, 7-shape `1.0311x`; `9.648x` norm to Stage 33's `9.3295x` session; `9.047x` norm to Stage 29's `8.2436x` hist)**, gate **7/7 PASS** (`dev=20, b1_stress=15, b1_stress_2=7, s32=44/24/48/36`, `s32_kl=0.002243`).
  - L40S paired `s33 -> s34_i8r_e8_ns_n1024`: `1x4096x0 1.0393x (5/5)`, `8x512x0 1.0554x (5/5)`, `8x4096x0 1.0179x (4/4)`, `1x512x32 0.9985x (0/5)`, `1x4096x32 1.0021x (4/5)`, `32x256x32 1.0444x (5/5)`, `64x1024x32 1.0618x (5/5)`.
  - Negatives: **`>10x` goal NOT reached**; lower session baseline (`15.23–16.50 / 17.04–17.76 ms` vs Stage 33's `18.26–18.80 / 19.22–20.26 ms`); **`flush_grid=512` regressed 17% vs `grid=256`** (`B32: 0.9232->1.0829 ms`, `B64: 1.8417->2.1555 ms`); `s32_2025=48/3072` (1-miss margin), `b1_stress=15/1024` (1-miss margin); `i8_row` raised `s32` mean KL slightly (`0.002112 -> 0.002243`) and adds `475.52 MiB` body weights; `1x512x32` `+0.060 ms (0/5)`.
  - Long parity on L40S: `1x4096+32: 0/33 (1.81e-6)`, `8x512+8: 1/72 (0.001983)` for `s34_i8r_e8_ns_n1024` (`0/72 (0.001711)` for `s34_g128_nt_ns`).
- [x] Preserved exact tested source of `s34_i8r_e8_ns_n1024` (17 `.py`/`.cu` files, SHA-256 verified) in `experiments/stage34_candidate/`; `my_submission/` and official files untouched.
- [x] Wrote `experiments/STAGE34_REPORT.md` and updated `experiments/results/stage34/PROGRESS.md`; committing only Stage 34 files locally.
