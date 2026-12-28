# Stage 36 L40S Run Report — Startup Import Failure (Stopped, No Relaunch, No Results)

> **Status — Aborted Before Runner Execution (NO L40S Benchmark or Gate Results; NO Promotion; NO Relaunch):**
> The single authorized Modal **`NVIDIA L40S`** run (`ap-LaGtxQ84FLxjaY4WDtTAoz`, `gdn-stage36-l40s-once`, `fu-o53oO6DrX2A4KsfEQzjIqo`, `timeout=1200`, `retries=0`, created `2026-12-29 00:56 IST`) failed **during remote container module import** before `run_once` or `l40s_s36_runner.py` ever executed.
>
> - **Root cause:** Pre-fix `experiments/modal_s36_l40s.py` line 22 asserted and read `HERE / "experiments/.build/s36_cloud/manifest.json"` unconditionally at module import time. When Modal hydrated `/root/modal_s36_l40s.py` inside the container, `MANIFEST_PATH` resolved to `/experiments/.build/s36_cloud/manifest.json` (not uploaded), raising:
>   `AssertionError: Missing /experiments/.build/s36_cloud/manifest.json; run experiments/build_s36_cloud.py first`
> - **Containment:** Although `run_once` specified `retries=0`, Modal retried container hydration (`10` startup failures logged in [modal_l40s.log](results/stage36_l40s/modal_l40s.log)). As soon as this appeared in the live log, the local CLI task was cancelled and `modal app stop ap-LaGtxQ84FLxjaY4WDtTAoz` was executed. `modal app list` confirmed `ap-LaGtxQ84FLxjaY4WDtTAoz` is `stopped` with `0` tasks (`stopped at 2026-12-29 00:57 IST`).
> - **No relaunch performed:** Per strict instructions (*one remote call total; no relaunch after a Modal call*), no second Modal call was made. Fresh explicit user approval is required before retrying with the fixed script.
> - **Post-stop fix verified locally (CPU-only, zero cloud calls):** `experiments/modal_s36_l40s.py` now guards `MANIFEST_PATH` loading and `add_local_*` image steps behind `if modal.is_local():`. Verified both local import (`is_local() == True`) and simulated remote container import (`is_local() == False`, manifest absent) succeed with `app` and `run_once` defined cleanly.

Raw artifacts & scripts:
- Live Modal log (10 startup import failures): [modal_l40s.log](results/stage36_l40s/modal_l40s.log)
- Failure summary JSON (no fabricated timings/gates): [l40s_stage36.json](results/stage36_l40s/l40s_stage36.json)
- Progress log: [PROGRESS.md](results/stage36_l40s/PROGRESS.md)
- Cloud scripts: [build_s36_cloud.py](build_s36_cloud.py), [l40s_s36_runner.py](l40s_s36_runner.py), [modal_s36_l40s.py](modal_s36_l40s.py)
- Reused patch dependency (untracked local file committed for reproducibility): [build_s36.py](build_s36.py)
- Build manifest (local build dir, not committed): `experiments/.build/s36_cloud/manifest.json`

## 1. Prepared Candidate Design & Verified Preflight (Before Launch)

Base source: exact Stage 35 `s35_gemm128` (`experiments/.build/s35_cloud/s35_gemm128/`, tile-only `128x128_w8_s3` for aligned `1024 <= M <= 8192`, `fp10`/`fp12` flush caps both `512`), verified 17/17 SHA-256 identical to `experiments/.build/s35_cloud/manifest.json` and differing from `experiments/stage34_candidate/` only in `quant_gemm.py`.

`b1_stream` was excluded (per user instruction after local `experiments/results/stage36/pair_4050.json` showed `1x4096x32: 0.99552x, 1/7` regression). All 4 prepared candidates applied `experiments/build_s36.py` patch functions (`patch_no_h3584`, `patch_win16`) cleanly to isolated copies:

| Variant | `b1_stream` | `no_h3584` | `win16` | Changed files vs `s36c_base` | Expected `sm_89` `bk` / `sf` hash12 |
|---|---:|---:|---:|---|---|
| `s36c_base` | `False` | `False` | `False` | *(exact `s35_gemm128`)* | `b431be8adb66` / `012782589a2c` |
| `s36c_win16_noh3584` *(primary)* | `False` | `True` | `True` | `backbone.py`, `backbone_kernels.cu`, `quant_gemm.py`, `s0_fp10_win32.cu` | `2e6514a17838` / `c309ae64c835` |
| `s36c_no_h3584` | `False` | `True` | `False` | `backbone.py`, `quant_gemm.py` | `b431be8adb66` / `012782589a2c` |
| `s36c_win16` | `False` | `False` | `True` | `backbone.py`, `backbone_kernels.cu`, `s0_fp10_win32.cu` | `2e6514a17838` / `c309ae64c835` |

All variants share `w6b=d21e3323d10f`, `w4=c329b8c6e63d`, `i8r=9605b88a672c`.

Prepared 2x2 factorial interleaved pairs:
1. `s36c_base` vs `s36c_win16_noh3584`
2. `s36c_base` vs `s36c_no_h3584`
3. `s36c_base` vs `s36c_win16`
4. `s36c_no_h3584` vs `s36c_win16_noh3584`
5. `s36c_win16` vs `s36c_win16_noh3584`

Source hashes from `experiments/.build/s36_cloud/manifest.json`:
- `s35_manifest_sha256`: `d4c113625da2b158a2da18aa071d061e60e0dd4b417d13257faabb69e3d4da55`
- `build_s36_sha256`: `bb34c01e0472052bad73fc1bb32de5ac984ccfec82ee3a0db28c0625b1e27e9a`
- `build_s36_cloud_sha256`: `313c6c04ed5615a8226c7954bab6c988a214bc81604c47a6253f3ed5f5e70c1e`
- `s36c_base` (`quant_gemm.py` / `backbone.py` / `backbone_kernels.cu` / `s0_fp10_win32.cu`): `1d576f73b5ba` / `bc7c52cde92b` / `71d5a68a68df` / `6005f5667999`
- `s36c_win16_noh3584`: `5d314eaa8978` / `a74526801ac8` / `092a75ccf471` / `4820957ca5e4`
- `s36c_no_h3584`: `5d314eaa8978` / `d793b8109377` / `71d5a68a68df` / `6005f5667999`
- `s36c_win16`: `1d576f73b5ba` / `18840f00cd8f` / `092a75ccf471` / `4820957ca5e4`

CPU-only preflight before launch passed:
- `py_compile`: 32 `.py` files OK (all 4 scripts + 7 `.py` files × 4 variants).
- Clean upload check: 17 `.py`/`.cu` files per variant, 12 `.py` in `gdnbench/`, 3 files in `data/`, `evaluate.py`, `experiments/heldout32.json`, `experiments/l40s_s36_runner.py` (no `.git`, secrets, caches, `.so`, `.pt`, or `.build`).
- Static check of all `l40s_s36_runner.py` `load_and_audit` invariants passed on all 4 variants.
- Pre-launch `modal app list` confirmed zero prior Stage 36 Modal apps.
- What preflight missed: importing `modal_s36_l40s.py` with `modal.is_local() == False` (remote container hydration). That check was added and passed after stopping the failed app.

## 2. L40S Execution Results

**None.** `l40s_s36_runner.py` never started inside `ap-LaGtxQ84FLxjaY4WDtTAoz`:
- Official full `evaluate.py`: not executed.
- 7-group accuracy gate (`dev`, `b1_stress`, `b1_stress_2`, `s32_810`, `s32_1234`, `s32_2025`, `s32_31415`): not executed.
- Paired interleaved timing (5 scored + 2 dev shapes): not executed.
- Long-context & batched `>32` decode probes (`1x4096+32`, `8x512+8`, `1x1024+8`, `32x64+40`, `64x64+40`, `32x256x40`, `64x256x40`): not executed.

No changes were made to `my_submission/`, `experiments/stage34_candidate/`, Stage 35, official files, or previous commits/results. No local GPU work or local tests were executed after the user's L40S-only instruction.

## 3. Ready-to-Run Status (Requires New User Approval)

`experiments/modal_s36_l40s.py` is now fixed (`if modal.is_local():` around manifest load and `add_local_*` calls) and verified for both local and simulated remote imports (`modal_s36_l40s.py` keeps `@app.function(gpu="L40S", timeout=1200, retries=0)` and 1 `.remote(` call). **Do NOT run without explicit user approval for a new paid Modal L40S session:**

```bash
modal run experiments/modal_s36_l40s.py 2>&1 | tee experiments/results/stage36_l40s/modal_l40s.log
```
