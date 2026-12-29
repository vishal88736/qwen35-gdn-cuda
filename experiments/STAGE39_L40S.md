# Stage 39 L40S Validation Report (`s39_pre`, `s39_gate`, `s39_state`, `s39_comb`)

> **Device & Scope — NVIDIA L40S ONLY (No L4 Projections, No Promotion):**
> All measurements below ran on **one single paid Modal `NVIDIA L40S`** session (`ap-m47oIWQ6S6EUM2rI5wOGV9`, app `gdn-stage39-l40s-once`, `gpu="L40S"`, `timeout=1200`, `retries=0`, single `.remote()` call, wall time **`557.4 s`**, `runner_returncode=0`, `errors={}`). No relaunch, no prior Stage 39 launch, no local GPU/model/compilation/tests, and **no promotion** (`my_submission/`, official files, and prior stage artifacts untouched). Do **not** extrapolate these L40S numbers to L4 or RTX 4050.

Environment (`nvidia-smi` / PyTorch):
- GPU: `NVIDIA L40S` (`142` SMs, `46068 MiB` total / `45508.6 MiB` usable VRAM, `96.0 MiB` L2 cache, `cc 8.9`, driver `620.70.10`)
- Stack: `torch 2.14.0+cu130`, `CUDA 13.0`, `nvcc Build cuda_13.0.r13.0/compiler.36424714_0`, `triton 3.8.0`, host RAM avail `899.47 GB`

Artifacts:
- Raw JSON: [l40s_stage39.json](results/stage39_l40s/l40s_stage39.json)
- Live Modal log: [modal_l40s.log](results/stage39_l40s/modal_l40s.log)
- Runner progress log: [runner_progress.log](results/stage39_l40s/runner_progress.log)
- Progress summary: [PROGRESS.md](results/stage39_l40s/PROGRESS.md)
- Scripts: [build_s39_cloud.py](build_s39_cloud.py), [modal_s39_l40s.py](modal_s39_l40s.py), [l40s_s39_runner.py](l40s_s39_runner.py)
- Build manifest (local `.build/`, not committed): `experiments/.build/s39_cloud/manifest.json`

## 1. Executive Summary

- **`s39_gate` (fused `B >= 64` decode QKVZ INT8 GEMM + 32-output BF16 `ba` projection) is a clean PASS and decisive win on `B >= 64`:** passes **7/7** accuracy gates identically to `s39_base`, keeps all 5 competition shapes (`B < 64`) neutral, wins **`64x1024x32`** **`1.0145×`** (`5/0/0`, `-1.768 ms`) and **`64x256x40`** **`1.0159×`** (`4/0/0`, `-2.109 ms`), and wins cold-cache microbenchmarks **`1.1923×–1.2692×`** (`41/0/0` across `M=64/128/256`).
- **`s39_pre` (split-V `gdn_fused_epilogue.py`) is a clear NEGATIVE (both accuracy and speed):** **FAILS** `b1_stress` (`17/1024 = 0.983398 < 0.984`) and **regresses** `8x512x0` (**`0.9225×`**, `0/0/5`, `+1.704 ms`) and `8x4096x0` (**`0.9523×`**, `0/0/4`, `+9.720 ms`); micro `gdn_prefill_fused_gated_q8` regresses `0.7273×–0.8810×` (`0/0/21`) on `8x512`, `4x2048`, `8x4096`, `64x512`, winning only on `1x512` (`1.5763×`, `21/0/0`).
- **`s39_state` (Win16 FP16 MMA state recovery) recovers 7/7 gate PASS but strongly regresses `B >= 32` speed vs Win32 FP12:** `s32_810` moves from Stage 38 Win16 FP12 FAIL (`50/3072 = 0.983724`) to razor-thin PASS (`49/3072 = 0.984049`, `+0.000049`), and `dev` improves `20 → 18/1712`, **but** switching `S0` back from FP12 (`1.5 B/elem`) to FP16 (`2.0 B/elem`, `+33%` `S0` VRAM traffic every decode step) **regresses** `32x256x32` **`0.9729×`** (`+2.322 ms`), `64x1024x32` **`0.9664×`** (`+4.312 ms`), `32x256x40` **`0.9695×`** (`+3.249 ms`), and `64x256x40` **`0.9594×`** (`+5.716 ms`), all `0/0/5` or `0/0/4`, and `64x64+40` drops to `44/2624 = 0.983232`.
- **`s39_comb` inherits all three outcomes:** **FAILS** `b1_stress` (`17/1024 = 0.983398`, caused by `s39_pre`), regresses `8x512x0` (`0.9284×`), `8x4096x0` (`0.9496×`), and `B >= 32` decode (`0.9671×–0.9817×`, partially offset at `B=64` by `s39_gate`).
- **Winning Stage 38 `gdn_prefill.py` (`6b314c00176a`) re-verified bitwise identical (`bw=True`):** `64x512` **`1.4074×`** (`21/0/0`), `1x16384` **`1.3466×`** (`21/0/0`).

## 2. Variants & Verified Module Isolation

Built from exact Stage 38 `s38_base` (Stage 37 combined baseline). All 5 variants passed manifest SHA-256, `ctypes.CDLL` `hash12`, AST/regex feature checks, and per-pair path/handle-ID isolation audits across `gate`, `paired`, `long_parity`, `micro`, and `gdn_prefill_verify`. Stage 35 `1024 <= M <= 8192` tile rule, `fp10`/`fp12` flush caps (`512/512`), Stage 37 `cond_rescale` / adaptive splits / `fold2`, and unchanged base `gdn_decode.cu` (`02539fc9e4a9`, `WARPS=4`) were verified intact across all 5 variants:

| Variant | `s38p` | `pre` | `gate` | `state` (`W`, mode) | `gp` sha12 | `fe` sha12 | `qg` sha12 | `bb` sha12 | `bk` `so_hash12` | `f16m` `so_hash12` |
|---|---:|---:|---:|---|---|---|---|---|---|---|
| `s39_base` | `False` | `False` | `False` | `False` (`32`, `win32_fp12`) | `17d8b9eb700d` | `d22a0f709e14` | `1d576f73b5ba` | `4c4e27f98ddd` | `22307761787d` | — |
| `s39_pre` | `True` | `True` | `False` | `False` (`32`, `win32_fp12`) | `6b314c00176a` | `8fef972d71d5` | `1d576f73b5ba` | `4c4e27f98ddd` | `22307761787d` | — |
| `s39_gate` | `True` | `False` | `True` | `False` (`32`, `win32_fp12`) | `6b314c00176a` | `d22a0f709e14` | `2643c7f47aec` | `c667feae58b8` | `22307761787d` | — |
| `s39_state` | `True` | `False` | `False` | `True` (`16`, `win16_fp16_mma`) | `6b314c00176a` | `d22a0f709e14` | `1d576f73b5ba` | `c150fcb5a284` | `9471019d6cd6` | `c7e47f514e35` |
| `s39_comb` | `True` | `True` | `True` | `True` (`16`, `win16_fp16_mma`) | `6b314c00176a` | `8fef972d71d5` | `2643c7f47aec` | `92021e19ce95` | `9471019d6cd6` | `c7e47f514e35` |

Shared across all 5: `sage_attn.py=984d6c63b9a1`, `w6b=d21e3323d10f`, `w4=c329b8c6e63d`, `sf=012782589a2c`, `i8r=9605b88a672c`, `gdn_dec=02539fc9e4a9`, `elem_conv=6446182e4b36`, `solve_tril=0e52bdf5cea7`, `has_i8r=True`, `has_proj6=True`.

## 3. Full Official `evaluate.py` (`s39_base` and `s39_comb`, 58/58 Kernel Checks Each)

Both `s39_base` (`106.0 s`) and `s39_comb` (`89.4 s`) passed **58/58** kernel checks (`conv1d_prefill 10/10`, `conv1d_decode 11/11`, `gdn_prefill 10/10`, `gdn_decode 11/11`, `gated_rmsnorm 16/16`) and dev E2E (`s39_base`: `20/1712`, tie-aware `0.988318`, strict `0.974299`, `KL=0.002053`, `KL_max=0.016728`; `s39_comb`: `18/1712`, tie-aware `0.989486`, strict `0.974299`, `KL=0.002031`, `KL_max=0.016728`). Fallback `evaluate.py` was not needed.

| Kernel | `s39_base` Geomean | `s39_comb` Geomean | Key Shapes (`base → comb` submission ms) |
|---|---:|---:|---|
| `conv1d_prefill` | `23.51×` | `23.50×` | `1x4096`: `0.1956 → 0.1955`, `4x2048`: `0.3656 → 0.3656`, `1x16384`: `0.6830 → 0.6840` |
| `conv1d_decode` | `4.44×` | `4.37×` | `1`: `0.0041`, `32`: `0.0092`, `256`: `0.0502` |
| **`gdn_prefill`** | **`17.82×`** | **`21.18×`** | `1x4096`: `0.3942 → 0.3205` (`16.13× → 19.80×`), `4x2048`: `0.4127 → 0.4076` (`20.24× → 20.49×`), `1x16384`: `1.6333 → 1.2083` (`17.34× → 23.42×`) |
| `gdn_decode` | `4.66×` | `4.61×` | `1`: `0.0082`, `32`: `0.1106`, `256`: `0.9093` |
| `gated_rmsnorm` | `6.04×` | `6.06×` | `16`: `0.0041`, `4096`: `0.0102`, `65536`: `0.0829 → 0.0840`, `262144`: `0.3154` |

Standalone `evaluate.py` dev E2E (baseline drifted between runs; use paired timings in Section 5 for comparisons):
- `s39_base`: geomean `9.0102×` (`prefill_b1_t4096`: `227.530/25.197 ms` `9.0328×`, `prefill_b8_t512`: `173.500/20.304 ms` `8.5585×`, `decode_b1_ctx512`: `16.712/1.273 ms` `12.9005×`, `decode_b32_ctx256`: `16.678/2.551 ms` `6.6086×`)
- `s39_comb`: geomean `9.0488×` (`prefill_b1_t4096`: `226.754/25.113 ms` `9.0715×`, `prefill_b8_t512`: `173.252/21.863 ms` `7.9057×`, `decode_b1_ctx512`: `17.085/1.271 ms` `13.4078×`, `decode_b32_ctx256`: `18.096/2.608 ms` `6.9725×`)

## 4. Seven-Group Accuracy Gate (`top-1 >= 0.984`, `KL <= 0.005` on Each Group)

| Group | `n` | `s39_base` | `s39_pre` | `s39_gate` | `s39_state` | `s39_comb` |
|---|---:|---|---|---|---|---|
| `dev` | `1712` | `20` / `0.988318` / `0.002053` | `20` / `0.988318` / `0.002057` | `20` / `0.988318` / `0.002053` | `18` / `0.989486` / `0.002027` | `18` / `0.989486` / `0.002031` |
| **`b1_stress`** | `1024` | `15` / `0.985352` / `0.002899` | **`17` / `0.983398` / `0.002909` FAIL** | `15` / `0.985352` / `0.002898` | `15` / `0.985352` / `0.002898` | **`17` / `0.983398` / `0.002909` FAIL** |
| `b1_stress_2` | `1024` | `7` / `0.993164` / `0.002385` | `8` / `0.992188` / `0.002386` | `7` / `0.993164` / `0.002385` | `7` / `0.993164` / `0.002385` | `8` / `0.992188` / `0.002386` |
| `s32_810` | `3072` | `44` / `0.985677` / `0.002283` | `44` / `0.985677` / `0.002283` | `44` / `0.985677` / `0.002283` | `49` / `0.984049` / `0.002276` *(+0.000049)* | `49` / `0.984049` / `0.002276` *(+0.000049)* |
| `s32_1234` | `3072` | `24` / `0.992188` / `0.002181` | `24` / `0.992188` / `0.002181` | `24` / `0.992188` / `0.002181` | `32` / `0.989583` / `0.002188` | `32` / `0.989583` / `0.002188` |
| `s32_2025` | `3072` | `48` / `0.984375` / `0.002288` | `48` / `0.984375` / `0.002288` | `48` / `0.984375` / `0.002288` | `48` / `0.984375` / `0.002261` | `48` / `0.984375` / `0.002261` |
| `s32_31415` | `3072` | `36` / `0.988281` / `0.002218` | `36` / `0.988281` / `0.002218` | `36` / `0.988281` / `0.002218` | `36` / `0.988281` / `0.002228` | `36` / `0.988281` / `0.002228` |
| **Overall** | | **PASS (7/7)** | **FAIL (6/7)** | **PASS (7/7)** | **PASS (7/7)** | **FAIL (6/7)** |

### `s32_*` Merge-Boundary Breakdown (`4 × 32 = 128` seqs, `0`-indexed `decode_step_k`)

`s39_base`, `s39_pre`, and `s39_gate` match identically on every `s32_*` decode step (`sum|Δmiss| = 0`), as do `s39_state` and `s39_comb` (`sum|Δmiss| = 0`).

| Variant | `k=0..15` (`2048`) | `k=16..31` (`2048`) | `k=32..63` (`4096`) | `k=64..95` (`4096`) | Total (`12288`) |
|---|---:|---:|---:|---:|---:|
| `s39_base` / `pre` / `gate` (`W=32` FP12) | `27` (`kl=0.002328`) | `21` (`kl=0.002221`) | `56` (`kl=0.002203`) | `48` (`kl=0.002250`) | `152` (`kl=0.002243`) |
| `s39_state` / `comb` (`W=16` FP16 MMA) | `27` (`kl=0.002321`) | `24` (`kl=0.002241`) | `59` (`kl=0.002204`) | `55` (`kl=0.002230`) | `165` (`kl=0.002238`) |

Note that even during `k=0..15` (before the first Win16 flush at `k=15`), `s39_state` differs from `s39_base` (`sum|Δmiss| = 14`, `max|ΔKL| = 1.51e-4`) because initial `S0` is stored directly in exact FP16 rather than FP12; across `k=16..31`, `sum|Δmiss| = 11`. Boundary miss counts (`k±2`):
- `s39_base/pre/gate`: `around_15`: `0,2,3,1,2`; `around_31`: `1,3,0,3,3`; `around_47`: `2,3,0,2,2`; `around_63`: `1,0,1,0,2`; `around_79`: `3,1,2,7,2`
- `s39_state/comb`: `around_15`: `1,2,1,0,3`; `around_31`: `2,2,2,2,2`; `around_47`: `4,2,1,1,2`; `around_63`: `0,0,2,1,3`; `around_79`: `4,1,5,4,3`

## 5. Interleaved Paired E2E Timings vs `s39_base` (L40S)

Times are `median ± MAD (ms)`; `sp = base_med / cand_med`; `pr = median(base_i / cand_i)`. Decode shapes measure `32` (`40` on `x40`) decode steps after untimed prefill (2 warmup reps; `n=5` except `n=4` on `8x4096x0`, `32x256x40`, `64x256x40`).

### `s39_base` vs `s39_pre`

| Shape | Base (ms) | `s39_pre` (ms) | `sp` | `pr` | W/T/L | `Δ` (ms) |
|---|---:|---:|---:|---:|---|---:|
| `1x4096x0` | `24.612 ± 0.022` | `24.514 ± 0.031` | `1.0040×` | `1.0065×` | `4/0/1` | `-0.098` |
| **`8x512x0`** | `20.300 ± 0.213` | **`22.004 ± 0.134`** | **`0.9225×`** | `0.9286×` | **`0/0/5`** | **`+1.704`** |
| `1x512x32` | `39.832 ± 0.001` | `39.802 ± 0.013` | `1.0007×` | `1.0008×` | `5/0/0` | `-0.030` |
| `1x4096x32` | `41.815 ± 0.013` | `41.796 ± 0.022` | `1.0005×` | `1.0003×` | `4/0/1` | `-0.019` |
| `32x256x32` | `82.895 ± 0.071` | `82.959 ± 0.189` | `0.9992×` | `0.9997×` | `2/0/3` | `+0.065` |
| **`8x4096x0`** *(dev)* | `194.239 ± 0.277` | **`203.959 ± 0.042`** | **`0.9523×`** | `0.9519×` | **`0/0/4`** | **`+9.720`** |
| `64x1024x32` *(dev)* | `123.874 ± 0.056` | `123.905 ± 0.031` | `0.9998×` | `0.9995×` | `2/0/3` | `+0.031` |
| `1x64x32` *(B1 short)* | `39.559 ± 0.026` | `39.554 ± 0.017` | `1.0001×` | `1.0003×` | `5/0/0` | `-0.005` |

### `s39_base` vs `s39_gate`

| Shape | Base (ms) | `s39_gate` (ms) | `sp` | `pr` | W/T/L | `Δ` (ms) |
|---|---:|---:|---:|---:|---|---:|
| `1x4096x0` | `24.678 ± 0.062` | `24.718 ± 0.062` | `0.9984×` | `0.9990×` | `2/0/3` | `+0.039` |
| `8x512x0` | `20.553 ± 0.214` | `20.656 ± 0.115` | `0.9950×` | `1.0001×` | `3/0/2` | `+0.103` |
| `1x512x32` | `39.850 ± 0.007` | `39.815 ± 0.018` | `1.0009×` | `1.0012×` | `5/0/0` | `-0.035` |
| `1x4096x32` | `41.916 ± 0.007` | `41.898 ± 0.036` | `1.0004×` | `0.9992×` | `2/0/3` | `-0.018` |
| `32x256x32` | `83.053 ± 0.027` | `83.079 ± 0.035` | `0.9997×` | `0.9992×` | `1/0/4` | `+0.027` |
| `8x4096x0` *(dev)* | `195.563 ± 0.062` | `195.297 ± 0.035` | `1.0014×` | `1.0015×` | `4/0/0` | `-0.265` |
| **`64x1024x32`** *(dev)* | `123.929 ± 0.063` | **`122.160 ± 0.086`** | **`1.0145×`** | `1.0143×` | **`5/0/0`** | **`-1.768`** |
| `1x64x32` *(B1 short)* | `39.551 ± 0.024` | `39.569 ± 0.032` | `0.9995×` | `0.9995×` | `2/0/3` | `+0.018` |
| `32x256x40` *(probe)* | `103.017 ± 0.057` | `102.999 ± 0.050` | `1.0002×` | `1.0000×` | `2/0/2` | `-0.018` |
| **`64x256x40`** *(probe)* | `134.733 ± 0.023` | **`132.624 ± 0.093`** | **`1.0159×`** | `1.0159×` | **`4/0/0`** | **`-2.109`** |

### `s39_base` vs `s39_state`

| Shape | Base (ms) | `s39_state` (ms) | `sp` | `pr` | W/T/L | `Δ` (ms) |
|---|---:|---:|---:|---:|---|---:|
| `1x4096x0` | `24.799 ± 0.046` | `24.872 ± 0.027` | `0.9971×` | `0.9985×` | `2/0/3` | `+0.072` |
| `8x512x0` | `20.673 ± 0.043` | `20.600 ± 0.041` | `1.0035×` | `1.0018×` | `3/0/2` | `-0.073` |
| `1x512x32` | `39.834 ± 0.012` | `39.823 ± 0.006` | `1.0003×` | `1.0003×` | `5/0/0` | `-0.010` |
| `1x4096x32` | `41.795 ± 0.026` | `41.871 ± 0.019` | `0.9982×` | `0.9986×` | `1/0/4` | `+0.077` |
| **`32x256x32`** | `83.454 ± 0.075` | **`85.776 ± 0.119`** | **`0.9729×`** | `0.9731×` | **`0/0/5`** | **`+2.322`** |
| `8x4096x0` *(dev)* | `195.855 ± 0.148` | `195.590 ± 0.053` | `1.0014×` | `1.0014×` | `3/0/1` | `-0.265` |
| **`64x1024x32`** *(dev)* | `124.083 ± 0.072` | **`128.395 ± 0.111`** | **`0.9664×`** | `0.9678×` | **`0/0/5`** | **`+4.312`** |
| `1x64x32` *(B1 short)* | `39.566 ± 0.029` | `39.610 ± 0.037` | `0.9989×` | `0.9992×` | `0/0/5` | `+0.044` |
| **`32x256x40`** *(probe)* | `103.128 ± 0.067` | **`106.377 ± 0.140`** | **`0.9695×`** | `0.9692×` | **`0/0/4`** | **`+3.249`** |
| **`64x256x40`** *(probe)* | `134.943 ± 0.006` | **`140.659 ± 0.048`** | **`0.9594×`** | `0.9596×` | **`0/0/4`** | **`+5.716`** |

### `s39_base` vs `s39_comb`

| Shape | Base (ms) | `s39_comb` (ms) | `sp` | `pr` | W/T/L | `Δ` (ms) |
|---|---:|---:|---:|---:|---|---:|
| `1x4096x0` | `24.910 ± 0.062` | `24.896 ± 0.118` | `1.0006×` | `0.9994×` | `2/0/3` | `-0.015` |
| **`8x512x0`** | `20.906 ± 0.085` | **`22.518 ± 0.148`** | **`0.9284×`** | `0.9268×` | **`0/0/5`** | **`+1.612`** |
| `1x512x32` | `39.831 ± 0.011` | `39.801 ± 0.010` | `1.0007×` | `1.0010×` | `5/0/0` | `-0.030` |
| `1x4096x32` | `41.841 ± 0.074` | `41.874 ± 0.072` | `0.9992×` | `0.9993×` | `2/0/3` | `+0.034` |
| **`32x256x32`** | `83.234 ± 0.139` | **`86.065 ± 0.052`** | **`0.9671×`** | `0.9669×` | **`0/0/5`** | **`+2.831`** |
| **`8x4096x0`** *(dev)* | `196.635 ± 0.228` | **`207.070 ± 0.153`** | **`0.9496×`** | `0.9492×` | **`0/0/4`** | **`+10.436`** |
| **`64x1024x32`** *(dev)* | `124.237 ± 0.173` | **`126.557 ± 0.027`** | **`0.9817×`** | `0.9818×` | **`0/0/5`** | **`+2.320`** |
| `1x64x32` *(B1 short)* | `39.574 ± 0.006` | `39.595 ± 0.019` | `0.9995×` | `0.9996×` | `0/0/5` | `+0.022` |
| **`32x256x40`** *(probe)* | `103.143 ± 0.216` | **`106.399 ± 0.121`** | **`0.9694×`** | `0.9699×` | **`0/0/4`** | **`+3.255`** |
| **`64x256x40`** *(probe)* | `134.950 ± 0.136` | **`138.552 ± 0.088`** | **`0.9740×`** | `0.9742×` | **`0/0/4`** | **`+3.602`** |

Notice the clean additivity at `B=64`: `s39_state` `+4.312 ms` + `s39_gate` `-1.768 ms` ≈ `+2.54 ms` vs measured `s39_comb` `+2.320 ms` on `64x1024x32`, and `+5.716 - 2.109 = +3.607 ms` vs measured `+3.602 ms` on `64x256x40`!

## 6. Long-Context, `B >= 64` 40-Step, `odd65`, and Merge-Boundary Parity

All logits finite across every probe. Reference is PyTorch BF16 `SlotBackbone` (except `65x64+40`, which compares directly against `s39_base`).

| Probe | `s39_base` | `s39_pre` | `s39_gate` | `s39_state` | `s39_comb` |
|---|---|---|---|---|---|
| `1x4096+32` (`33`) | `0` (`0.000001`) | `0` (`0.000001`) | `0` (`0.000001`) | `0` (`0.000001`) | `0` (`0.000001`) |
| `1x1024+8` (`9`) | `0` (`0.003731`) | `0` (`0.003202`) | `0` (`0.003731`) | `0` (`0.003731`) | `0` (`0.003202`) |
| `8x512+8` (`72`) | `1` (`0.001983`) | `2` (`0.002154`) | `1` (`0.001983`) | `1` (`0.001983`) | `2` (`0.002154`) |
| `8x4096+8` (`72`) | `0` (`0.000010`) | `0` (`0.000009`) | `0` (`0.000010`) | `0` (`0.000010`) | `0` (`0.000009`) |
| `32x64+40` (`1312`) | `19` / `0.985518` (`0.002499`) | `19` / `0.985518` (`0.002499`) | `19` / `0.985518` (`0.002499`) | `16` / `0.987805` (`0.002520`) | `16` / `0.987805` (`0.002520`) |
| `64x64+40` (`2624`) | `33` / `0.987424` (`0.002699`) | `33` / `0.987424` (`0.002699`) | `41` / `0.984375` (`0.002689`) | **`44` / `0.983232` (`0.002696`)** | **`42` / `0.983994` (`0.002685`)** |
| `65x64+40` vs `s39_base` (`2665`) | — | — | `35` / `0.986867` (`0.001335`) | `34` / `0.987242` (`0.001359`) | `34` / `0.987242` (`0.001340`) |

Per-step range breakdown (`32x64+40` / `64x64+40`, decode steps `k=0..39`):
- `32x64+40`: `s39_base/pre/gate` `k=0..15: 10/512`, `k=16..31: 6/512`, `k=32..39: 1/256` (`17/1280`); `s39_state/comb` `k=0..15: 6/512`, `k=16..31: 6/512`, `k=32..39: 2/256` (`14/1280`).
- `64x64+40`: `s39_base/pre` `15/1024, 10/1024, 6/512` (`31/2560`); `s39_gate` `18, 13, 8` (`39/2560`); `s39_state` `19, 15, 8` (`42/2560`); `s39_comb` `20, 15, 5` (`40/2560`).

## 7. Direct New-Path Odd-Size / Guard Parity & Micro Timing

### `s39_pre`: `gdn_prefill_fused_gated_q8` (`s39_base` vs `s39_pre`, cold-cache `L2Flush` + `Spin(1.0)`)

Note: shapes with `T=511` (`2x511`, `8x511`, `64x511`) take the `T < 512` fallback branch and match `s39_base` bitwise; odd-`T` `splitv` (`EVEN_T=False`, `EVEN_T_EP=False`) was exercised on `1x513`, `4x513`, `8x513`, and `32x513`. All 12/12 checks were finite.

| Shape | Path (`bv,BT,ns`) | `S_rel_l2` (`bw`) | `oq_eq` / `oq_w1` / `maxd` | `osc_rel_l2` | `y_rel_l2` | Paired Micro (`base → pre`, `n=21`) |
|---|---|---:|---|---:|---:|---|
| `1x512` | `splitv (16,64,2)` | `3.70e-3` (`F`) | `0.8298 / 0.9999 / 2` | `1.74e-3` | `8.91e-3` | `0.0952 → 0.0604 ms` (**`1.5763×`**, `21/0/0`) |
| `1x513` | `splitv (16,64,2,odd)` | `3.68e-3` (`F`) | `0.8292 / 0.9999 / 2` | `1.73e-3` | `8.94e-3` | — |
| `2x511` | `fallback (T<512)` | `0.00e+0` (`T`) | `1.0000 / 1.0000 / 0` | `0.00e+0` | `0.00e+0` | — |
| `4x513` | `splitv (32,64,1,odd)` | `3.67e-3` (`F`) | `0.8289 / 0.9999 / 2` | `1.76e-3` | `8.94e-3` | — |
| `8x511` | `fallback (T<512)` | `0.00e+0` (`T`) | `1.0000 / 1.0000 / 0` | `0.00e+0` | `0.00e+0` | — |
| `8x512` | `splitv (32,32,2)` | `0.00e+0` (`T`) | `0.8969 / 1.0000 / 1` | `1.04e-3` | `6.84e-3` | `0.1966 → 0.2703 ms` (**`0.7273×`**, `0/0/21`) |
| `8x513` | `splitv (32,32,2,odd)` | `0.00e+0` (`T`) | `0.8964 / 1.0000 / 1` | `1.04e-3` | `6.84e-3` | — |
| `4x2048` | `splitv (32,64,1)` | `3.81e-3` (`F`) | `0.8187 / 0.9999 / 2` | `1.83e-3` | `9.21e-3` | `0.4547 → 0.5161 ms` (**`0.8810×`**, `0/0/21`) |
| `8x4096` | `splitv (32,32,2)` | `0.00e+0` (`T`) | `0.8969 / 1.0000 / 1` | `1.03e-3` | `6.84e-3` | `1.4838 → 1.9702 ms` (**`0.7531×`**, `0/0/21`) |
| `32x513` | `splitv (32,32,2,odd)` | `3.58e-3` (`F`) | `0.8256 / 0.9999 / 3` | `1.77e-3` | `9.02e-3` | — |
| `64x511` | `fallback (T<512)` | `0.00e+0` (`T`) | `1.0000 / 1.0000 / 0` | `0.00e+0` | `0.00e+0` | — |
| `64x512` | `splitv (32,32,2)` | `3.59e-3` (`F`) | `0.8256 / 0.9999 / 10` | `1.76e-3` | `9.02e-3` | `1.4285 → 1.9046 ms` (**`0.7500×`**, `0/0/21`) |
| `1x4096` | `fla (control)` | — | — | — | — | `0.3656 → 0.3656 ms` (`1.0000×`, `11/2/8`) |

Why `s39_pre` loses on multi-head shapes (`8x512`, `4x2048`, `8x4096`, `64x512`): duplicating Q/K loads and `tl.dot` across 4 sibling value CTAs plus writing/reading the `o_g` (`16 MiB` at `8x512`) and `ss_part` buffers across a second epilogue launch outweighs the CTA-count gain whenever `B*H >= 64`. The BF16 rounding of pre-gated `o_g` before RMSNorm (`oq_eq ~ 0.83–0.90`, `y_rel ~ 6.8e-3–9.2e-3`) also caused `b1_stress` (`1x512`) to flip `15 → 17/1024`.

### `s39_gate`: `w8a8_g128_qkvz_ba_gemm` (`s39_base` `w8a8_g128_gemm + torch.mm` vs `s39_gate`)

- **Parity & guards (10/10 finite):** `qkvz_bw = True` (`qkvz_rel = 0.00e+00`) on **all 10** cases. Guard fallbacks (`M32_guard`, `M64_N8000_guard`, `M64_fp16_guard`) are also bitwise identical on `ba` (`ba_bw = True`, `ba_rel = 0.00e+00`). Active fused cases (`M=64, 65, 95, 127, 128, 192, 256`, `N=8192, K=1024`) match `torch.mm` to BF16 matmul precision (`ba_rel = 2.49e-3–2.61e-3`, `ba_max = 7.81e-3–1.56e-2`).
- **Paired micro timing (cold-cache `L2Flush` + `Spin(1.0)`, `n=41`):**
  - `M=64`: `0.0317 ± 0.0000 → 0.0266 ± 0.0000 ms` (**`1.1923×`**, `41/0/0`)
  - `M=128`: `0.0338 ± 0.0000 → 0.0266 ± 0.0000 ms` (**`1.2692×`**, `41/0/0`)
  - `M=256`: `0.0348 ± 0.0000 → 0.0276 ± 0.0000 ms` (**`1.2593×`**, `41/0/0`)

## 8. Winning Stage 38 `gdn_prefill.py` Verification (Part 1 Scored Shapes)

No Stage 38 full 10-shape or `gdn_decode` sweep was repeated; only the winning `gdn_prefill.py` (`6b314c00176a`) was verified against `s39_base` (`17d8b9eb700d`) on `PART1_SHAPES`:
- Standalone `check_case` + `time_shape`:
  - `64x512`: `s39_base` `2.0383 ms` (`18.86×`, `r=34`) → `s39_comb` **`1.4408 ms` (`26.64×`, `r=35`)** (PASS)
  - `1x16384`: `s39_base` `1.6292 ms` (`17.33×`, `r=45`) → `s39_comb` **`1.2093 ms` (`24.23×`, `r=45`)** (PASS)
- Direct paired interleaved (`n=21`, `L2Flush` + `Spin(1.0)`):
  - `64x512`: **`bw=True`**, `2.0378 ± 0.0041 → 1.4479 ± 0.0061 ms` (**`1.4074×`**, `pr=1.4052×`, **`21/0/0`**)
  - `1x16384`: **`bw=True`**, `1.6271 ± 0.0020 → 1.2083 ± 0.0020 ms` (**`1.3466×`**, `pr=1.3469×`, **`21/0/0`**)

## 9. Honest Negatives & Takeaways (No Promotion, No L4 Projection)

1. **Reject `s39_pre`:** fails `b1_stress` (`17/1024 = 0.983398`) and regresses `8x512x0` (`0.9225×`), `8x4096x0` (`0.9523×`), and all `B*H >= 64` micro shapes (`0.7273×–0.8810×`). Only `1x512` micro won (`1.5763×`).
2. **Reject `s39_state` (Win16 FP16 MMA):** although it passes 7/7 gates (`s32_810 = 49/3072 = 0.984049`, margin only `+0.000049`), reverting `S0` from FP12 (`1.5 B/elem`) to FP16 (`2.0 B/elem`) costs `+33%` `S0` VRAM traffic per decode step and regresses all `B >= 32` shapes (`0.9594×–0.9729×`, `0/0/4` or `0/0/5`), plus `64x64+40` drops to `44/2624 = 0.983232`. Stage 38's `s38_win16` FP12 win came from FP12 compression combined with Win16, not Win16 alone.
3. **Keep `s39_gate` as a verified `B >= 64` candidate (not promoted here):** 7/7 gate PASS (identical to `s39_base`), bitwise-exact QKVZ and guard fallbacks, `+1.45%` on `64x1024x32` (`5/0/0`), `+1.59%` on `64x256x40` (`4/0/0`), `+19.2%–26.9%` micro (`41/0/0`), with honest note of `64x64+40` BF16 rounding variance (`33 → 41/2624`, `KL 0.002699 → 0.002689`) and `65x64+40` vs `s39_base` (`35/2665`).
4. **No promotion & no L4 projection:** `my_submission/`, official files, and prior stage files remain untouched. All timings above are **NVIDIA L40S ONLY**.
