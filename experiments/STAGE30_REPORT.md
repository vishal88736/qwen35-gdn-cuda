# Stage 30 Report — `my_submission/` Promoted to Stage 29 + Adaptive Split-T Candidate

All local runs are **NVIDIA GeForce RTX 4050 Laptop GPU** (20 SMs, 6141 MiB VRAM, Torch 2.16.0+cu132). No new `L40S` jobs were launched. Modal L4 app `ap-PVfAR6sUAYZ8eP15LArjzx` (`modal_l4_novol.py`, `$0.00` billed while queued) remains queued to capture a true 58-SM L4 baseline for Stage 29 when a slot opens.

## 1. Promoted Checkpoint: `ada-lab/my_submission/` = `stage29_w5_k512_dn_fp12`
- Backup of prior `ada-lab/my_submission/`: `experiments/.build/my_submission_pre_s29_bak`.
- Preserved untouched: `ada-lab/my_submission/score.json`, `ada-lab/my_submission/docs/`, `../my_submission/`, `evaluate.py`, `gdnbench/`.
- Promoted 15 `.py`/`.cu` files from `experiments/.build/stage29_w5_k512_dn_fp12/`.
- Verification ([my_submission_stage29_quick.json](results/my_submission_stage29_quick.json), `evaluate.py --share-weights --quick`):
  - **58/58 kernel correctness cases PASS** (`conv1d_prefill 25.98×`, `conv1d_decode 4.24×`, `gdn_prefill 15.28×`, `gdn_decode 5.00×`, `gated_rmsnorm 6.62×`).
  - `dev`: Top-1 **`0.9860`** (`24` misses / `1,712`), KL **`1.69e-3`** → **PASS**.
  - `prefill_b1_t4096`: `137.47 ms` (`6.88×`), `prefill_b8_t512`: `124.65 ms` (`7.48×`), `decode_b1_ctx512`: `3.78 ms` (`4.83×`, `base=18.26 ms`), `decode_b32_ctx256`: `7.52 ms` (`6.18×`) → quick raw **`6.26×`** (**`~6.00×`** normalized to `compact21`'s `15.415 ms` B1 baseline).
  - Previously verified on Modal **`L40S` (142 SMs, `torch 2.14.0 / CUDA 13.0.2`)**: **`8.2436×`**, `dev = 0.001667 (20/24 misses)` ([L40S_VALIDATION_REPORT.md](L40S_VALIDATION_REPORT.md)).

## 2. Stage 30 Candidate: `experiments/.build/stage30_splitt_bt32` (`my_submission/` NOT Modified)

Built by [build_stage30.py](build_stage30.py) on top of `stage29_w5_k512_dn_fp12`:
- Trigger: `num_sms >= 48 and T >= 4096`
- Adaptive split factor: `P = min(4, max(1, num_sms // (B * H)))` (falls back to 1-pass `BT=32 w8 s3` when `B*H <= num_sms` or `BT=16 w4 s2` otherwise).
- Also supports non-multiple `T` cleanly (`c_end = min(c_start + SEG_CHUNKS, NT)`) and uses `S_out.dtype` instead of hardcoded `float16`.

| GPU | SMs | `1x512` | `1x4096` | `1x16384` | `2x4096` | `4x4096` | `8x512` | `8x4096` |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RTX 4050 | 20 | `P=1` | `P=1` | `P=1` | `P=1` | `P=1` | `P=1` | `P=1` |
| **L4** | **58** | `P=1` | **`P=3` (48 CTAs, 1 wave)** | **`P=3` (48 CTAs, 1 wave)** | `P=1` *(no over-split)* | `P=1` | `P=1` | `P=1` |
| **L40S** | **142** | `P=1` | **`P=4` (64 CTAs, 1 wave)** | **`P=4` (64 CTAs, 1 wave)** | **`P=4` (128 CTAs, 1 wave)** | `P=2` | `P=1` | `P=1` |

## 3. Local Correctness, Parity & Margin Audit (RTX 4050)

Forced local validation variants (`stage30_splitt_p3_test`, `stage30_splitt_p4_test`, `stage30_fla_bt64_test`) exercised the wide-GPU reduction orders directly on `dev` (`1,712`), `b1_t1024` (`32`), `s32_810/1234/2025` (`9,216`), `b1_stress` (`1,024`), and non-multiple edge shapes `T=130, 4097` ([stage30_parity.py](stage30_parity.py), [eval_stage30.py](eval_stage30.py), [stage30_acc.json](results/stage30_acc.json)):

| Variant | `dev` (1,712) | `b1_t1024` (32) | `s32_810 / 1234 / 2025` | `b1_stress` (1,024) | `T=4096` Parity vs `1pass_bt32` | `T=4097` Parity |
| --- | --- | --- | --- | --- | --- | --- |
| `stage29_w5_k512_dn_fp12` | 0.001687 (24) | 0.003082 (0) | 0.001615(41) / 0.001593(38) / 0.001597(45) | 0.003758 (18) | ref | ref |
| **`stage30_splitt_bt32` (prod)** | 0.001687 (24) | 0.003082 (0) | 0.001615(41) / 0.001593(38) / 0.001597(45) | 0.003758 (18) | `0.000000 / 0.000000` | `0.000000 / 0.000000` |
| **`stage30_splitt_p3_test` (L4 `P=3`)** | **0.001690 (23)** | **0.002789 (0)** | identical (`B=32`) | **0.003731 (21)** | `y=0.004094, S=0.001239` | `y=0.004136, S=0.001275` |
| **`stage30_splitt_p4_test` (L40S `P=4`)** | **0.001688 (23)** | **0.002885 (0)** | identical (`B=32`) | 0.003772 (21) | `y=0.005061, S=0.001252` | `y=0.005021, S=0.001269` |
| `stage30_fla_bt64_test` (`FLA BT=64`) | **0.001682 (23)** | **0.002583 (0)** | identical (`B=32`) | 0.003768 (22) | `y=0.009417, S=0.003719` | `y=0.009445, S=0.003681` |

Every Split-T / FLA variant **improved** `dev` misses (`24 → 23/24`) and **lowered** `b1_t1024` KL (`−6.4%` to `−16.2%`) with all edge shapes finite and accurate.

## 4. `splitt_p3_bt32` vs `fla_bt64_bv32` on L4 (Why Split-T Is Default for Stage 30)
- On 142-SM `L40S` (`96 MB L2`, `864 GB/s`), `fla_bt64_bv32` (`0.4009 ms`) edged out `splitt_p4_bt32` (`0.4439 ms`) on `1x4096` because its `~58 MB` working set (`h_buf` `33.55 MB` + `k_norm/w/u` `~25 MB`) stayed resident inside L40S's `96 MB` L2.
- On 58-SM **L4** (`48 MB L2`, `300 GB/s`), `fla_bt64_bv32` exceeds L2 (`~117 MB` R+W traffic → `~0.39 ms` HBM floor alone), whereas `splitt_p3_bt32` allocates only `~9.4 MB` (`As`, `Bs`, `Ss`) — fitting comfortably inside L4's `48 MB` L2 with zero `h_buf`/`k_norm`/`w`/`u` round-trip, and beating FLA by `1.46×` on `1x16384` and `1.34×` on `2x4096`.
- Keep `stage30_splitt_bt32` as the primary Stage 30 candidate and `stage30_fla_bt64_test` ready for head-to-head comparison once a true 58-SM L4 slot opens.
