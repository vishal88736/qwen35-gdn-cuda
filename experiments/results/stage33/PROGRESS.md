# Stage 33 Progress Log

Goal: Beat real measured `8.243609806599606x` full `evaluate.py` geomean on Modal NVIDIA L40S (`gpu="L40S"`, `timeout=1200`, `retries=0`, ONE session authorized), while comparing actual preserved `stage29_w5_k512_dn_fp12` against 2-3 new experimental candidates inside the same session across all 7 accuracy groups (`>= 98.40%` top-1, mean KL `<= 0.005` each) and paired interleaved timing.

## Milestones

- [x] Read `STAGE32_REPORT.md`, `STAGE30_REPORT.md`, `L40S_VALIDATION_REPORT.md`, `modal_s32_l40s.py`, `l40s_s32_runner.py`, and Stage 32/30/29 source files.
- [x] Verified environment: RTX 4050 Laptop GPU (6 GiB) locally, `../.venv/bin/python` available, `modal` CLI 1.7.1 available, frozen `ref0..25.pt` exist in `experiments/.build/s32/`.
- [x] Identified 3 high-leverage opportunities:
  1. `p1 (1x4096)`: Integrate Stage 30 `FLA BT=64` (and test `BV=16` for 128 CTAs on 142-SM L40S) and/or `Split-T P=4/P=8 BT=32` into GDN prefill.
  2. `d32 (32x256)`: `_w8a16_g128_rowmaj_kernel` launches only 16 CTAs on 142-SM L40S for `N=1024` projections (`w_dn`, `w_out`, `w_o` = 44% of body weight bytes) with no `evict_first` hint on streaming weights! Test `BN=16/32`, `SPLIT_K`, `evict_first`, and `w8a8` accuracy/speed.
  3. `s32_810` (`50/3072` on L40S across Stage 31 + both Stage 32 builds): Diagnose exact root cause (FP12 vs FP16 S0, `sage_attn`, `gdn_prefill` `BT`, `w8` scaling/quant, LM head) and apply principled `B>=32` fix (e.g. fast MMA FP16 S0 flush + improved precision if confirmed).
- [x] Run local `s32` ablation (`ablate_s32_s33.py`) and `d32`/`p8` microbenches (`bench_d32_s33.py`):
  - `fp16_s0` vs `fp12_ref`: `s32_810` `41 -> 36` (`KL 0.00215 -> 0.00214`), `s32_1234` `38 -> 33` (`KL 0.00213 -> 0.00208`), `s32_2025` `45 -> 47` (`KL 0.00214 -> 0.00213`), `s32_31415` `33 -> 33` (`0.00211`).
  - `w8_a8_dec`: rejected (`s32_810 = 49, KL = 0.00240`).
  - `bench_d32_s33.py`: `M=32, N=1024, K=3584` `0.0430 -> 0.0379 ms` (`1.135x`) with `evict_first` and `BN=16 (64 CTAs vs 16 CTAs)`; Split-K rejected (`0.044-0.050 ms`).
  - `test_gdn_fe_s33.py`: `fla_vn_bv16` bit-identical to `fla_vn_bv32` (`y=0.00503-0.00553, S=0.00008-0.00017`); `splitt_p4/p8` `0.00000-0.00063`; short edge `T=130` exact match.
- [x] Build 3 isolated Stage 33 candidates in `experiments/.build/s32/s33_*` (`s33_fla16_e8_fp16`, `s33_fla16_nt_fp16`, `s33_splitt8_e8_fp16`) + local forced-FLA check (`s33_fla16_force_local`).
- [x] Local preflight (`check_s33_local.py`, `gate33.py`):
  - `fp16_mma_win32_s33.cu`: `rel_l2=0.000251`, `max_abs=0.000244`, finite; `18L B=32` flush `fp16_orig=4.773 ms | fp12_mma=3.736 ms | fp16_mma=4.484 ms` (no pack launch, no unpack ALU in mega step).
  - `s33_fla16_e8_fp16`: **PASS 7/7** (`dev=21/1712(0.00190) b1_stress=15/1024(0.00287) b1_stress_2=10/1024(0.00244) s32_810=42/3072(0.00213) s32_1234=37/3072(0.00207) s32_2025=43/3072(0.00214) s32_31415=30/3072(0.00209)`). Total `s32` misses `157 -> 152` and lower KL on `810/1234/31415`!
  - `s33_fla16_force_local`: forced FLA `BT=64` on `T=512` `b1_stress` (`18/1024`, `0.00289`), `dev=21(0.00190)`, `b1_stress_2=10(0.00242)`; production trigger keeps FLA at `T >= 2048` and `L2 >= 64 MB`.
- [x] Single Modal L40S session (`ap-wfWHa4iXitEDSkIu2RBQg8`, `gpu="L40S"`, `timeout=1200`, `retries=0`, `548.6 s` wall, `rc=0`, `errors={}`):
  - `stage29_w5_k512_dn_fp12`: `8.863245x` (`p1=32.195ms, p8=21.678ms, d1=1.269ms, d32=2.673ms`), `58/58`, gate `4/7` (`b1_stress=21, b1_stress_2=17, s32_810=50`).
  - `s33_fla16_e8_fp16`: **`9.329486x` (`+5.26%` in-session, `1.0626x` paired = `8.760x` norm)** (`p1=26.243ms, p8=21.756ms, d1=1.273ms, d32=2.666ms`), `1x4096x0` **`33.000->25.709ms (1.2836x, 5/5)`**, `58/58`, `long 1x4096+32: 0/33 (1.21e-6)`, gate `6/7` (`s32_810=54`).
  - `s33_splitt8_e8_fp16`: **`9.173477x` (`+3.50%`, `1.0410x` paired)** (`p1=28.695ms`), `58/58`, `long: 0/33 (1.04e-6)`, gate `6/7` (`s32_810=54`).
  - `s33_fla16_nt_fp16`: **`9.116577x` (`+2.86%`, `1.0574x` paired)** (`p1=26.298ms`), `58/58`, `dev=17`, `b1_stress=13`, `b1_stress_2=13`, `long: 0/33 (1.75e-6)`, gate `6/7` (`s32_810=54`).
  - L40S microbenches: `gdn 1x4096 fla_vn_bv16=0.3615ms` (vs `orig=0.6791ms`, `splitt_p4=0.4593ms`), `1x16384 splitt_p8=1.5155ms`, `d32 32x1024x3584: 0.0195->0.0174ms`, `flush_18l_b32: fp12_mma=0.9230ms vs fp16_mma=1.2484ms`.
  - **Hold-back:** `fp16_s0` hurt `s32_810` (`50->54`) and erased Stage 32's `d32/d64` gains on L40S; Stage 33 kept experimental, `my_submission/` untouched (`090a69d`).
- [x] Wrote `experiments/STAGE33_REPORT.md` and committing only Stage 33 files locally.
