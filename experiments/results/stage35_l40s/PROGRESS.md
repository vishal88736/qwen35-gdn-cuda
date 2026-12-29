# Stage 35 L40S Progress Log

Scope: Isolated Stage 35 2x2 ablation on ONE authorized Modal NVIDIA L40S session (`gpu="L40S"`, `timeout=1200`, `retries=0`, ONE remote call total). No local GPU runs, no touching local-only Stage 35 RTX files, no changes to `my_submission/` or official/previous files.

Exclusive paths:
- `experiments/build_s35_cloud.py`
- `experiments/l40s_s35_runner.py`
- `experiments/modal_s35_l40s.py`
- `experiments/STAGE35_L40S.md`
- `experiments/results/stage35_l40s/`
- `experiments/.build/s35_cloud/`

## Checklist
- [x] Inspect committed `experiments/stage34_candidate` (`7d1fdc1`), `STAGE34_REPORT.md`, `modal_s34_l40s.py`, `l40s_s34_runner.py`, `gdnbench/slots.py`, `gdnbench/cuda.py`.
- [x] Author `build_s35_cloud.py`, `l40s_s35_runner.py`, `modal_s35_l40s.py`.
- [x] Build variants in `experiments/.build/s35_cloud/` and run full preflight (syntax OK on 31 `.py` files, 17 clean `.py`/`.cu` per variant, `git diff 7d1fdc1 -- experiments/stage34_candidate/` empty, exact diffs verified, 29-shape tile-dispatch unit test passed, distinct `sm_89` CUDA hash12 `012782589a2c` vs `1e65858a9e51`, clean upload manifest verified).
- [x] Execute single Modal L40S session (`ap-hd0eZA95XVX8ntSwSSCx9l`, `gpu="L40S"`, `timeout=1200`, `retries=0`, `545.6 s` wall, `runner_returncode=0`, `errors={}`, `torch 2.14.0+cu130`, `CUDA 13.0.2`, `triton 3.8.0`):
  - All 4 variants passed **58/58 kernel checks**, **7/7 accuracy groups** (identical misses `20/15/7/44/24/48/36`, `s32=152/12288`, `s32_kl=0.002243`, max `|dKL|=1.51e-7`), and **all 3 long-parity checks** (`1x4096+32=0/33`, `8x512+8=1/72`, `1x1024+8=1/9 KL 0.003825`).
  - Raw `evaluate.py` geomeans: `s35_s34_base=8.905924x`, `s35_gemm128=8.952147x` (`+0.52%`), `s35_comb=8.766545x` (`-1.57%`, eager baseline dropped `-1.10 ms` on `d1/d32` while submission beat base on all 4 scenarios: `25.039/20.173/1.274/2.554 ms`), `s35_fg256=8.737810x`.
  - Paired interleaved `s35_s34_base -> s35_comb`: `4-dev=1.004828x`, `5-scored=1.003579x`, `7-shape=1.004404x` (`1x4096x0 1.0112x 5/5`, `8x512x0 0.9953x 2/5`, `8x4096x0 1.0032x 3/4`, `1x512x32 1.0000x 2/5`, `1x4096x32 1.0058x 5/5`, `32x256x32 1.0130x 5/5`, `64x1024x32 1.0026x 3/5`).
  - Module audit passed for all gate, paired, and long-parity loads (`012782589a2c` vs `1e65858a9e51`, distinct globals/fn/CDLL ids).
  - `> 10x` NOT reached; thin 1-miss margins persist on `s32_2025` (`48/3072`) and `b1_stress` (`15/1024`); no promotion.
- [x] Analyze raw JSON (`l40s_stage35.json`) and live log (`modal_l40s.log`), write `experiments/STAGE35_L40S.md`.
- [x] Verify exact file scope and commit only Stage 35 L40S cloud files (`git commit --only`, no push).
