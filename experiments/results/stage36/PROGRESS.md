# Stage 36 Progress Log (Local RTX 4050 Only)

Scope: Local `NVIDIA GeForce RTX 4050 Laptop GPU` ONLY. No cloud/Modal, no push, no promotion. Preserve `experiments/stage34_candidate/`, Stage 35, `my_submission/`, official files, previous results, and global settings. Exact local baseline: `experiments/stage34_candidate/`.

## Environment
- GPU: `NVIDIA GeForce RTX 4050 Laptop GPU` (`20 SMs`, `5821 MiB` VRAM, `24 MiB` L2, `sm_89`)
- Python: `../.venv/bin/python` (`torch 2.16.0+cu132`, `cuda 13.2`, `triton 3.9.0`)
- Note: `.git` is a worktree pointing to `/home/vishal/D DRIVE/qwen35-gdn-cuda/.git/worktrees/ada-lab` (outside default sandbox mount).

## Progress
- [2026-12-29] Read `STAGE35_L40S.md`, `STAGE35_REPORT.md`, `STAGE34_REPORT.md`, `STAGE33_REPORT.md`, `STAGE32_REPORT.md`, `STAGE31_REPORT.md`, `STAGE30_REPORT.md`, `KL_AND_BYTES.md`, `PREFILL_SEED_AND_MLP.md`, and all core `experiments/stage34_candidate/` sources (`backbone.py`, `backbone_kernels.cu`, `quant_gemm.py`, `gdn_prefill.py`, `gdn_fused_epilogue.py`, `s0_fp10_win32.cu`, `i8_row_s34.cu`, `w4_lm25.cu`, `w5_lm25.cu`, `w6_b1_lib.cu`, `rerank25_fast.cu`).
- [2026-12-29] Verified `../.venv/bin/python` works on local RTX 4050. Next: run `experiments/profile_s36.py` to measure exact peak streaming BW and per-kernel breakdowns on `1x4096x0`, `8x512x0`, `1x4096x32` (B1 decode), and `32x256x32` (B32 decode non-flush + flush).
- [2026-12-29] Completed `profile_s36.py` (`profile_s34_4050.json`) and `profile_targets_s36.py` (`profile_targets_4050.json`). Measured RTX 4050 sustainable BW: `copy=153.12 GB/s`, `read=163.33 GB/s` (in-graph `w4_lm` hits `186.8 GB/s`, `w8g128` hits `177.7 GB/s`, `w6_dn` hits `158.6 GB/s`). Key dominant costs:
  - `decode_b1_ctx512` (`3.761 ms` graph med): weight GEMVs `3.496 ms` (`90.7%`: `w8g128_gemm_a16 1.777`, `w4g64_lm 0.723`, `w8_qkvz_ba 0.577`, `w6_qkvz_ba 0.226`, `w6_dn 0.145`, `w6_qkv 0.048`); `gdn_mega_fp16_b1 0.144` (cold `0.166` vs warm `0.148 ms` 18L), `add_rmsnorm 0.065` (48 calls), `swiglu 0.036` (24 calls).
  - `decode_b32_ctx256` (`7.352 ms/step` graph med): `w8a16_rowmaj 3.422` (`46.8%`, `149.8 GB/s`), `gdn_mega_win32_fp12 1.999` (`w=15`) / `2.421` (`w=31`) (`+0.423 ms` for 16 window slots = `178.3 GB/s` slope), `w4g64_a8g64_eo 0.876`, `flush_all18 3.500` (step 31).
  - `prefill_1x4096` (`139.5 ms`) / `prefill_8x512` (`127.5 ms`): `w8a8_i8r 42.99/47.21`, `mlp_swiglu 32.26/35.76`, `gdn_scan 15.92/13.95`, `conv1d_prefill 12.02/10.58`, `h128_q8_to_row_i8_3584 3.95/3.44`, `h128_q8_to_h2048 1.78/1.92`.
- [2026-12-29] Completed Priority-1 B1 streaming microbench `bench_b1_s36.py` (`bench_b1_4050.json`, CUDA graph chained, 25 paired interleaved reps, exact parity):
  - PTX `L2::evict_first.L1::no_allocate.L2::128B` + exact FP32-magic `i8->f32` + `R=4` (`4 warps`) won **23–25/25** on W8 (`7168x1024: 1.0024x 23/25` [note clock shift 1.13->0.99 ms], `1024x3584: 1.0080x 25/25`, `1024x2048: 1.0268x 25/25`); plain `ev1` (`8 warps, R=1`) won `25/25` on all 3 (`1.0045x`, `1.0102x`, `1.0234x`). Persistent grid (`160 CTAs`) lost (`0.986–0.990x`).
  - `w6_dn` `ev1 + R=2` (`4 warps`) beat Stage 34 `1.1512x (25/25)` (note 22.9 MB fit in 24 MB L2); `w6_dn_ev1_w8_r1` lost `0.9787x (0/25)`.
  - Next: microbench Priority 2 (`s36_conv_gdn` fused Conv1D+GDN prefill & `s36_no_h3584` eliminating `h128_q8_to_row_i8_3584`), then create `experiments/build_s36.py` to build and test isolated candidates end-to-end.
- [2026-12-29] Completed Priority-2/3 microbenches:
  - NEGATIVE: `bench_s36_p2.py` naive 4-load fused Conv1D+GDN (`bench_p2_4050.json`): `ns=3` (247 KB smem) and `ns=2` (138 KB smem) exceeded 101 KB limit; forced `ns=1` gave `1x4096: 1.8708 -> 2.1156 ms (0.8843x 0/15)`, `8x512: 1.6588 -> 1.6773 ms (0.9890x 0/11)`.
  - NEGATIVE: `bench_conv_shift_s36.py` Tensor-Core shift-matrix fused Conv1D+GDN (`bench_conv_shift_4050.json`): `1x4096: 1.8749 -> 2.7843 ms (0.6734x 0/15)`, `8x512: 1.6404 -> 1.7776 ms (0.9228x 0/15)` (24 extra `tl.dot`s + 4 carried `[BT, D]` regs bloated reg pressure).
  - **WIN (`s36_no_h3584`)**: Direct `a_g128 x w_row` (`_w8a8_ag128_brow_gemm_kernel`, eliminating `h128_q8_to_row_i8_3584_kernel` and `117 MB` `mlp_act_rq` at `N=32768`): `M=4096 128x64_w4_s3: 0.6359 -> 0.6052 ms (1.0508x, 15/15, -0.74 ms/24L)`, `M=8192: 1.2841 -> 1.1858 ms (1.0829x, 15/15, -2.36 ms/24L)`, AND **2.36x lower error** vs FP32 (`0.00714 -> 0.00303`)! Note `64x128_w8_s3` lost on RTX 4050 (`0.74–0.76x`).
  - **WIN (`s36_win16`)**: `bench_s36_win16.py` (`bench_win16_4050.json`): deferred-merge window `W=32 -> W=16` (`PAD_K=24`, 1 `m16n8k16` K-step -> 6 CTAs/SM, halves `win_k/win_u` traffic & VRAM): **`B=32: 67.677 -> 63.813 ms (-3.865 ms, 1.0606x, 9/9)`**, **`B=64: 133.467 -> 125.464 ms (-8.004 ms, 1.0638x, 9/9)`**, `rel_s=5.59e-3/5.43e-3` (must verify 7-group gate!).
  - Next: create reproducible `experiments/build_s36.py` building `s34_ref`, `s36_b1_stream`, `s36_no_h3584`, `s36_win16`, and `s36_comb` under `experiments/.build/s36/`, then run parity + paired 5-scored timings vs `s34_ref`.
- [2026-12-29] Built isolated Stage 36 candidates via `experiments/build_s36.py` (`s34_ref`, `s36_b1_stream`, `s36_no_h3584`, `s36_win16`, `s36_b1_noh3584`, `s36_comb`; exact SHA-256 single-feature isolation verified, zero conflicts composing all 3).
- [2026-12-29] Completed `test_s36.py` (`unit_parity_4050.json`, `long_odd_4050.json`):
  - `s36_b1_stream`: **11/11 bitwise=True** (`max_abs=0.000000`, incl. odd `1025x1024`, `1023x2048`, `19x3584`, `1x1024`, `w6_down`, `w4_lm`, `w8_qkvz_ba`).
  - `s36_no_h3584`: 7/7 `ag128_brow` shapes (incl. odd `4099, 2051, 1025, 259x1025, 137, 37`) `rel_l2_vs_fp32=0.001675–0.001683`.
  - Long/odd E2E: `s34_ref` `1x1024+8: 1/9 (KL=0.005803)`, **`s36_no_h3584` `1/9 (KL=0.002839)`**, **`s36_comb` `1/9 (KL=0.003299)`** (cuts small-probe KL ~50%!), `s36_win16` `1/9 (0.005803)`, `1x4096+8` `0/9 (0.000000)` on all 5, `32x64+36` `9/1184 (0.002460)` -> `16/1184 (0.002409)` (`no_h3584`) / `11/1184 (0.002459)` (`win16`) / `15/1184 (0.002399)` (`comb`). All odd shapes OK.
  - Next: run `pair_s36.py` interleaved paired timings vs `s34_ref`.
- [2026-12-29] Completed `pair_s36.py` (`pair_4050.json`, `expandable_segments:True`):
  - **NEGATIVE (`s36_b1_stream` E2E)**: `1x4096x32: 126.182±0.288 -> 126.751±0.226 ms (+0.568 ms, 0.9955x, 1/7)`; `1x4096x0: 1.0004x (4/7)`, `8x512x0: 1.0028x (4/7)`, `32x256x32: 1.0001x (4/7)`. Despite winning microbench (`w8`/`w6_dn`), `L2::128B` / `L1::no_allocate` in the full graph (likely `w4_lm` + `w8_qkvz_ba`) regressed B1 by `+0.018–0.030 ms/step`.
  - **WIN (`s36_no_h3584`)**: `1x4096x0: 138.860 -> 137.099 (-1.761 ms, 1.0128x, 6/7)`, `8x512x0: 127.771 -> 127.362 (-0.409 ms, 1.0032x, 6/7)`, `8x4096x0: 1104.480 -> 1091.316 (-13.164 ms, 1.0121x, 3/3)`.
  - **WIN (`s36_win16`)**: `32x256x32: 232.925 -> 228.119 (-4.807 ms, 1.0211x, 7/7)`, `64x1024x32: 384.544 -> 376.953 (-7.591 ms, 1.0201x, 3/3)`.
  - `s36_comb` (with regressed `b1_stream` still included): `5/5 scored geomean=1.01017x`, `all(6)=1.01087x` (`1x4096x0: 1.0103x 7/7`, `8x512x0: 1.0134x 7/7`, `8x4096x0: 1.0131x 3/3`, `1x4096x32: 0.9925x 0/7`, `32x256x32: 1.0144x 7/7`, `64x1024x32: 1.0217x 3/3`).
  - Next: build `s36_nh_win16` (dropping regressed `s36_b1_stream`), run 7-group accuracy gate on `s36_no_h3584`, `s36_win16`, and `s36_nh_win16`, and briefly profile why `s36_b1_stream` regressed `1x4096x32`.
