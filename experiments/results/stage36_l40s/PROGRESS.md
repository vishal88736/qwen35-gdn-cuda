# Stage 36 L40S Progress Log

Scope: Isolated Stage 36 2x2 ablation (`no_h3584` x `win16`, excluding `b1_stream`) on top of exact Stage 35 `s35_gemm128` (tile only, `fp12` flush cap=512). Authorized ONE Modal `NVIDIA L40S` call (`gpu="L40S"`, `timeout=1200`, `retries=0`, no relaunch, no local GPU/tests, no promotion, no push).

Exclusive paths:
- `experiments/build_s36_cloud.py`
- `experiments/l40s_s36_runner.py`
- `experiments/modal_s36_l40s.py`
- `experiments/STAGE36_L40S.md`
- `experiments/results/stage36_l40s/`
- `experiments/.build/s36_cloud/`
- Plus untracked dependency `experiments/build_s36.py` (committed for reproducibility per user request).

## Checklist
- [x] Inspect `build_s35_cloud.py`, `modal_s35_l40s.py`, `l40s_s35_runner.py`, `STAGE35_L40S.md`, `build_s36.py`, and Stage 36 local results (`pair_4050.json` confirmed `b1_stream` regressed `1x4096x32` `0.9955x 1/7`; `no_h3584` and `win16` both won locally).
- [x] Author `build_s36_cloud.py`, `l40s_s36_runner.py`, `modal_s36_l40s.py`.
- [x] Confirm zero prior Stage 36 Modal apps via `modal app list` (only stopped Stage 35 `ap-hd0eZA95XVX8ntSwSSCx9l`).
- [x] Build 4 variants in `experiments/.build/s36_cloud/` (`s36c_base`, `s36c_win16_noh3584`, `s36c_no_h3584`, `s36c_win16`) and run CPU-only preflight (`py_compile=32` files OK, exact 17/17 SHA-256 match to `s35_gemm128`, exact diffs verified, static runner audit invariants OK, expected `sm_89` hashes computed, clean upload list verified).
- [x] Launch single authorized Modal L40S call (`modal run experiments/modal_s36_l40s.py`, `ap-LaGtxQ84FLxjaY4WDtTAoz`, `fu-o53oO6DrX2A4KsfEQzjIqo`, live log captured in `experiments/results/stage36_l40s/modal_l40s.log`):
  - **FAILED DURING STARTUP IMPORT** (zero runner execution, zero benchmark/gate results): pre-fix `modal_s36_l40s.py` read `manifest.json` unconditionally at module scope, raising `AssertionError: Missing /experiments/.build/s36_cloud/manifest.json` during remote container hydration (`10` hydration retries logged).
  - Immediately cancelled local CLI and ran `modal app stop ap-LaGtxQ84FLxjaY4WDtTAoz`; confirmed `stopped` with `0` tasks (`00:56 -> 00:57 IST`).
  - **Did NOT relaunch** per strict one-call / no-relaunch rule.
- [x] Patch `experiments/modal_s36_l40s.py` to guard `manifest.json` read and `add_local_*` image layers under `if modal.is_local():`; verified via both local and simulated remote (`is_local() -> False`) import checks (zero cloud calls).
- [x] Record honest failure summary in `l40s_stage36.json` and `STAGE36_L40S.md`, commit only authorized Stage 36 cloud files + `experiments/build_s36.py` locally (no push).
