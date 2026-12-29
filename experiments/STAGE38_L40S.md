# Stage 38 L40S Validation Report (2×2 Part 1 GDN + Part 2 Win16 Ablation)

> **Device & Scope — NVIDIA L40S ONLY (No L4 Projections, No Promotion):**
> All measurements below ran on **one single paid Modal `NVIDIA L40S`** session (`ap-5eK6YqAcMRXbXnX3OCNrk5`, app `gdn-stage38-l40s-once`, `gpu="L40S"`, `timeout=1200`, `retries=0`, single `.remote()` call, wall time **`483.3 s`**, `runner_returncode=0`, `errors={}`). No relaunch, no local GPU/model/compilation/tests, and **no promotion** (`my_submission/`, official files, and prior stage artifacts untouched). Stage 37 attention microbench sweeps were intentionally removed. Do **not** extrapolate these L40S numbers to L4 or RTX 4050.

Environment (`nvidia-smi` / PyTorch):
- GPU: `NVIDIA L40S` (`142` SMs, `46068 MiB` total / `45508.6 MiB` usable VRAM, **`96.0 MiB` L2 cache**, `cc 8.9`, driver `620.70.10`)
- Stack: `torch 2.14.0+cu130`, `CUDA 13.0`, `nvcc Build cuda_13.0.r13.0/compiler.36424714_0`, `triton 3.8.0`

Artifacts:
- Raw JSON: [l40s_stage38.json](results/stage38_l40s/l40s_stage38.json)
- Live Modal log: [modal_l40s.log](results/stage38_l40s/modal_l40s.log)
- Runner progress log: [runner_progress.log](results/stage38_l40s/runner_progress.log)
- Progress summary: [PROGRESS.md](results/stage38_l40s/PROGRESS.md)
- Scripts: [build_s38_cloud.py](build_s38_cloud.py), [modal_s38_l40s.py](modal_s38_l40s.py), [l40s_s38_runner.py](l40s_s38_runner.py)
- Build manifest (local `.build/`, not committed): `experiments/.build/s38_cloud/manifest.json`

## 1. Variants & Verified Module Isolation

Built from exact Stage 37 combined baseline `s37_comb` (`17` `.py`/`.cu` files per variant; Stage 35 `1024 <= M <= 8192` tile rule, `fp10`/`fp12` flush caps `512/512`, and Stage 37 conditional rescale / adaptive splits / `fold2` verified intact across all 4). Every variant passed manifest SHA-256, `ctypes.CDLL` `hash12`, and module-path/function-identity isolation checks across `part1`, `part1_paired`, `gate`, `paired`, and `long_parity`:

| Variant | `gdn` | `win16` | `W` | `gdn_dec` `so_hash12` | `gdn_prefill.py` sha12 | `bk` `so_hash12` | `sf` `so_hash12` | `backbone.py` sha12 |
|---|---:|---:|---:|---|---|---|---|---|
| `s38_base` | `False` | `False` | `32` | `02539fc9e4a9` | `17d8b9eb700d` | `22307761787d` | `012782589a2c` | `4c4e27f98ddd` |
| `s38_win16` | `False` | `True` | `16` | `02539fc9e4a9` | `17d8b9eb700d` | `9471019d6cd6` | `c309ae64c835` | `b635630fd251` |
| `s38_comb` | `True` | `True` | `16` | `4d399a3172e2` | `6b314c00176a` | `9471019d6cd6` | `c309ae64c835` | `b635630fd251` |
| `s38_gdn` | `True` | `False` | `32` | `4d399a3172e2` | `6b314c00176a` | `22307761787d` | `012782589a2c` | `4c4e27f98ddd` |

All 4 share `quant_gemm.py=1d576f73b5ba`, `sage_attn.py=984d6c63b9a1`, `w6b=d21e3323d10f`, `w4=c329b8c6e63d`, `i8r=9605b88a672c`, `elem_conv=6446182e4b36`, `solve_tril=0e52bdf5cea7`, `has_i8r=True`, `has_proj6=True`, and distinct per-variant `.so`/module paths during every paired comparison.

- **`gdn=True` (Part 1 only):** `gdn_decode.cu` (`WARPS=8`, 64 cols/CTA, `block=256`, `grid=B*16*2` for `B>=64`, parallel `q`/`k` prep warps `0..3`/`4..7`, same reduction tree); `gdn_prefill.py` (swapped scan grid `(D//bv, B*H)`, `BV=16` when `B*H*4 < num_sms`, `BV=32/BT=32/ns3=2` when `T>=512` & `B*H*2 >= num_sms*2`, `EVEN_T` unmasked fast path, `OutOfResources` fallback).
- **`win16=True` (Part 2 batched `B>=32` recurrence only):** `build_s36.patch_win16` (`GDN_WIN_W=16`, `PAD_K=24`, single `m16n8k16` K-step, halved window tensors).

## 2. Full Official `evaluate.py` (`s38_base` and `s38_comb`, 58/58 Kernel Checks Each)

Both `s38_base` (`104.7 s`) and `s38_comb` (`83.7 s`) passed **58/58** kernel checks (`conv1d_prefill 10/10`, `conv1d_decode 11/11`, `gdn_prefill 10/10`, `gdn_decode 11/11`, `gated_rmsnorm 16/16`) and dev E2E identically (`20/1712` misses, tie-aware `0.988318`, strict `0.974299`, `KL_mean=0.002053`, `KL_max=0.016728`, `passed=True`). Because `s38_comb` passed `evaluate.py`, fallback `evaluate.py s38_win16` was not needed.

### Kernel Geomeans (Standalone `evaluate.py`)

| Kernel | `s38_base` | `s38_comb` | Notes |
|---|---:|---:|---|
| `conv1d_prefill` | `23.69×` | `23.67×` | unchanged (`1x4096`: `0.1956`, `4x2048`: `0.3594`, `1x16384`: `0.6789 / 0.6810 ms`) |
| `conv1d_decode` | `4.39×` | `4.31×` | unchanged (`1`: `0.0041`, `32`: `0.0092`, `256`: `0.0532 ms`; baseline drift on `B=1`) |
| **`gdn_prefill`** | **`17.88×`** | **`21.26×`** | `1x4096`: `0.3942 → 0.3215 ms` (`16.13× → 19.70×`); `4x2048`: `0.4122 → 0.4076 ms` (`20.36× → 20.57×`); `1x16384`: `1.6343 → 1.2196 ms` (`17.40× → 23.72×`) |
| `gdn_decode` | `4.66×` | `4.64×` | `1`: `0.0082`, `32`: `0.1085`, `256`: `0.9093 → 0.9073 ms` (`4.56× → 4.56×`) |
| `gated_rmsnorm` | `6.03×` | `5.97×` | unchanged (`16`: `0.0041`, `4096`: `0.0102`, `65536`: `0.0840`, `262144`: `0.3164 ms`) |

### Dev E2E (Standalone `evaluate.py` — Confounded by Baseline Drift)

| Variant | `prefill_b1_t4096` (base/sub) | `prefill_b8_t512` (base/sub) | `decode_b1_ctx512` (base/sub) | `decode_b32_ctx256` (base/sub) | Geomean* |
|---|---|---|---|---|---:|
| `s38_base` | `226.891 / 25.333 ms` (`8.9449×`) | `173.089 / 20.499 ms` (`8.4468×`) | `15.702 / 1.279 ms` (`12.2694×`) | `17.194 / 2.560 ms` (`6.7143×`) | `8.8822×` |
| `s38_comb` | `226.659 / 25.310 ms` (`8.9556×`) | `172.990 / 20.507 ms` (`8.4368×`) | `17.114 / 1.284 ms` (`13.3112×`) | `17.946 / 2.506 ms` (`7.1355×`) | `9.2040×` |

\*PyTorch BF16 baseline drifted between runs (`decode_b1_ctx512`: `15.702 → 17.114 ms`, `decode_b32_ctx256`: `17.194 → 17.946 ms`). Use **only** the interleaved paired timings (Sections 3 and 5) to compare variants.

## 3. Part 1 Scoring Shapes (`PART1_SHAPES`, 10/10 Shapes Both Variants) & Paired GDN Timing

### All 10 Scoring Shapes via `gdnbench.kernel_bench.{make_inputs, check_case, time_shape}` (Cold-Cache `L2Flush` + `Spin(1.0)`)

All 10/10 shapes **PASS** for both `s38_base` and `s38_gdn`, plus 3 extra odd-`T` checks on `s38_gdn` `gdn_prefill` (`1x513`, `2x511`, `64x513`, testing `EVEN_T=False` at `BV=16` and `BV=32`) **PASS**.

| Slot | Shape | `s38_base` Sub (ms) / vs Ref | `s38_gdn` Sub (ms) / vs Ref | `sub` Ratio | `eff_bw` (GB/s) | Worst `rel_l2` / `max_rel` (both) |
|---|---|---:|---:|---:|---:|---|
| `gdn_prefill` | `64x512` | `2.0393 ms` (`18.96×`, `r=34`) | **`1.4449 ms` (`26.59×`, `r=35`)** | **`1.4114×`** | N/A | `4.63e-3 / 6.85e-3` |
| `gdn_prefill` | `1x16384` | `1.6302 ms` (`17.84×`, `r=45`) | **`1.2196 ms` (`23.74×`, `r=45`)** | **`1.3367×`** | N/A | `5.00e-3 / 6.76e-3` |
| `gdn_decode` | `512` | `1.8033 ms` (`4.58×`, `r=93`) | `1.7981 ms` (`4.59×`, `r=93`) | `1.0028×` | `600.1 → 601.8` | `2.45e-5 / 7.91e-4` |
| `gdn_decode` | `64` | `0.2355 ms` (`3.24×`, `r=364`) | **`0.2386 ms` (`3.20×`, `r=364`)** | **`0.9871×`** | `574.3 → 567.0` | `7.83e-6 / 2.39e-4` |
| `gated_rmsnorm` | `1048576` | `1.2329 ms` (`11.00×`, `r=87`) | `1.2329 ms` (`10.99×`, `r=86`) | `1.0000×` | `653.2 → 653.2` | `8.07e-6 / 1.05e-3` |
| `gated_rmsnorm` | `1024` | `0.0061 ms` (`4.67×`, `r=575`) | `0.0061 ms` (`4.83×`, `r=575`) | `1.0000×` | `128.1 → 128.1` | `0.0 / 0.0` |
| `conv1d_prefill` | `64x512` | `1.3240 ms` (`26.02×`, `r=39`) | `1.3189 ms` (`26.13×`, `r=39`) | `1.0039×` | `610.6 → 613.0` | `0.0 / 0.0` |
| `conv1d_prefill` | `1x16384` | `0.6917 ms` (`24.91×`, `r=70`) | `0.6953 ms` (`24.80×`, `r=70`) | `0.9948×` | `582.3 → 579.3` | `0.0 / 0.0` |
| `conv1d_decode` | `512` | `0.1024 ms` (`3.63×`, `r=463`) | `0.1014 ms` (`3.68×`, `r=463`) | `1.0101×` | `614.9 → 621.1` | `4.08e-7 / 1.49e-5` |
| `conv1d_decode` | `64` | `0.0143 ms` (`4.43×`, `r=569`) | `0.0143 ms` (`4.14×`, `r=570`) | `1.0000×` | `552.0 → 552.0` | `0.0 / 0.0` |

### Direct Repeated Paired Interleaved GDN Comparison (`s38_base` vs `s38_gdn`)

Isolated `s38_base` (`gdn_dec=02539fc9e4a9`, `pref=17d8b9eb700d`) vs `s38_gdn` (`gdn_dec=4d399a3172e2`, `pref=6b314c00176a`), alternating order, `L2Flush` + `Spin(1.0)`, 4 warmup reps, clean untouched input snapshots with separate `work_b`/`work_c` buffers (in-place `state` restored before every call, non-inplace immutability asserted). **Every output tensor (including FP32 `state`) is bitwise identical (`max_abs=0.0`, `rel_l2=0.0`, `bitwise_eq=True`) across all 9 shapes.**

| Kernel | Shape | Config (`base` → `gdn`) | Base (ms) | `s38_gdn` (ms) | `sp` | `pr` | W / T / L | `n` |
|---|---|---|---:|---:|---:|---:|---|---:|
| `gdn_prefill` | **`64x512`** | `(64,32,2,[1024,2])` → `(32,32,2,even,[4,1024])` | `2.0408 ± 0.0031` | **`1.4469 ± 0.0031`** | **`1.4105×`** | `1.4077×` | **`25/0/0`** | `25` |
| `gdn_prefill` | **`1x16384`** | `(32,64,1,[16,4])` → `(16,64,2,even,[8,16])` | `1.6302 ± 0.0020` | **`1.2134 ± 0.0020`** | **`1.3435×`** | `1.3429×` | **`25/0/0`** | `25` |
| `gdn_prefill` | **`1x4096`** | `(32,64,1,[16,4])` → `(16,64,2,even,[8,16])` | `0.3932 ± 0.0010` | **`0.3236 ± 0.0010`** | **`1.2152×`** | `1.2184×` | **`25/0/0`** | `25` |
| `gdn_prefill` | `4x2048` | `(32,64,1,[64,4])` → `(32,64,1,even,[4,64])` | `0.4137 ± 0.0031` | `0.4086 ± 0.0031` | `1.0125×` | `1.0126×` | `19/1/5` | `25` |
| `gdn_decode` | `512` | `W=4,b=128,g=32768` → `W=8,b=256,g=16384` | `1.8043 ± 0.0041` | `1.7971 ± 0.0031` | `1.0040×` | `1.0040×` | `35/0/6` | `41` |
| `gdn_decode` | **`64`** | `W=4,b=128,g=4096` → `W=8,b=256,g=2048` | `0.2345 ± 0.0020` | **`0.2376 ± 0.0031`** | **`0.9871×`** | `0.9830×` | **`1/0/40`** | `41` |
| `gdn_decode` | `256` | `W=4,b=128,g=16384` → `W=8,b=256,g=8192` | `0.9103 ± 0.0020` | `0.9093 ± 0.0031` | `1.0011×` | `1.0000×` | `19/5/17` | `41` |
| `gdn_decode` | `32` *(ctrl)* | `W=4,b=128,g=2048` (unchanged) | `0.1085 ± 0.0010` | `0.1075 ± 0.0010` | `1.0095×` | `1.0000×` | `19/8/14` | `41` |
| `gdn_decode` | `1` *(ctrl)* | `W=4,b=128,g=64` (unchanged) | `0.0082 ± 0.0000` | `0.0082 ± 0.0000` | `1.0000×` | `1.0000×` | `9/16/16` | `41` |

**Part 1 takeaway & honest negative:** The `gdn_prefill` patch is a decisive, bitwise-identical win (`+41.1%` on `64x512`, `+34.4%` on `1x16384`, `+21.5%` on `1x4096`, all `25/25` wins; `+1.3%` on `4x2048`). By contrast, the `gdn_decode` `WARPS=8` patch for `B>=64` **regresses `B=64`** (`0.9871×`, `1/0/40` wins, `576.9 → 569.4 GB/s`), is neutral on `B=256` (`1.0011×`, `19/5/17`), and yields only `+0.40%` on `B=512` (`1.0040×`, `35/0/6`, `599.8 → 602.2 GB/s`). Note `gdn_decode` `B=512` and `B=256` are already near `~600 GB/s`.

## 4. Seven-Group Accuracy Gate (`top-1 >= 0.984`, `KL <= 0.005` on Each Group)

**`s38_base` and `s38_gdn` PASS all 7 groups identically.** **`s38_win16` and `s38_comb` FAIL `s32_810` (`50/3072 = 0.983724`, `-0.000276` below `0.984`).**

| Group | `n` | `s38_base` & `s38_gdn` (misses / top-1 / KL) | `s38_win16` & `s38_comb` (misses / top-1 / KL) | `win16` Status |
|---|---:|---|---|---|
| `dev` | `1712` | `20` / `0.988318` / `0.002053` | `20` / `0.988318` / `0.002053` | PASS |
| `b1_stress` | `1024` | `15` / `0.985352` / `0.002898` | `15` / `0.985352` / `0.002899` | PASS |
| `b1_stress_2` | `1024` | `7` / `0.993164` / `0.002385` | `7` / `0.993164` / `0.002385` | PASS |
| **`s32_810`** | `3072` | `44` / `0.985677` / `0.002283` | **`50` / `0.983724` / `0.002286`** | **FAIL** (`-0.000276`) |
| `s32_1234` | `3072` | `24` / `0.992188` / `0.002181` | `30` / `0.990234` / `0.002177` | PASS (`+6` misses) |
| `s32_2025` | `3072` | `48` / `0.984375` / `0.002288` | `48` / `0.984375` / `0.002284` | PASS *(tight `+0.000375`)* |
| `s32_31415` | `3072` | `36` / `0.988281` / `0.002218` | `34` / `0.988932` / `0.002239` | PASS (`-2` misses) |

Across all 4 `s32_*` groups (`12288` tokens), `win16` adds `+10` misses (`152 → 162`, `0.987630 → 0.986816`). Across all 96 `s32_*` decode steps, `s38_base` vs `s38_gdn` and `s38_win16` vs `s38_comb` have `sum|Δmiss| = 0` and `max|ΔKL| <= 5.69e-7`.

## 5. Interleaved Paired E2E Timings (L40S; 5 Scored + 2 Dev Shapes)

Decode shapes measure **32 decode steps after untimed prefill** (2 warmup iterations, `5` paired reps except `4` on `8x4096x0`). Times are `median ± MAD (ms)`; `sp = base_med / cand_med`; `pr = median(base_i / cand_i)`.

### `s38_base` (`W=32`) vs `s38_win16` (`W=16`) — Distinct Backbones

| Shape | Base (ms) | `s38_win16` (ms) | `sp` | `pr` | W / T / L | `Δ` (ms) |
|---|---:|---:|---:|---:|---|---:|
| `1x4096x0` | `24.732 ± 0.111` | `24.840 ± 0.021` | `0.9956×` | `0.9966×` | `2/0/3` | `+0.109` |
| `8x512x0` | `20.596 ± 0.059` | `20.602 ± 0.047` | `0.9997×` | `1.0017×` | `3/0/2` | `+0.006` |
| `8x4096x0` *(dev)* | `196.165 ± 0.299` | `195.916 ± 0.034` | `1.0013×` | `1.0013×` | `3/0/1` | `-0.249` |
| `1x512x32` | `39.797 ± 0.015` | `39.811 ± 0.013` | `0.9996×` | `0.9995×` | `0/0/5` | `+0.014` |
| `1x4096x32` | `41.909 ± 0.075` | `41.893 ± 0.028` | `1.0004×` | `0.9996×` | `2/0/3` | `-0.016` |
| **`32x256x32`** | `83.010 ± 0.133` | **`82.273 ± 0.148`** | **`1.0089×`** | `1.0092×` | **`5/0/0`** | **`-0.736`** |
| **`64x1024x32`** *(dev)* | `124.130 ± 0.002` | **`121.810 ± 0.191`** | **`1.0190×`** | `1.0190×` | **`5/0/0`** | **`-2.320`** |

### `s38_base` (`gdn=False, W=32`) vs `s38_comb` (`gdn=True, W=16`)

| Shape | Base (ms) | `s38_comb` (ms) | `sp` | `pr` | W / T / L | `Δ` (ms) |
|---|---:|---:|---:|---:|---|---:|
| `1x4096x0` | `25.028 ± 0.041` | `25.008 ± 0.015` | `1.0008×` | `1.0006×` | `4/0/1` | `-0.020` |
| `8x512x0` | `20.684 ± 0.054` | `20.668 ± 0.088` | `1.0007×` | `1.0007×` | `3/0/2` | `-0.015` |
| `8x4096x0` *(dev)* | `196.833 ± 0.115` | `196.251 ± 0.130` | `1.0030×` | `1.0025×` | `4/0/0` | `-0.582` |
| `1x512x32` | `39.793 ± 0.020` | `39.803 ± 0.001` | `0.9997×` | `0.9997×` | `1/0/4` | `+0.010` |
| `1x4096x32` | `41.990 ± 0.050` | `41.944 ± 0.036` | `1.0011×` | `0.9996×` | `2/0/3` | `-0.046` |
| **`32x256x32`** | `83.409 ± 0.151` | **`82.132 ± 0.108`** | **`1.0155×`** | `1.0141×` | **`5/0/0`** | **`-1.277`** |
| **`64x1024x32`** *(dev)* | `124.240 ± 0.138` | **`122.009 ± 0.048`** | **`1.0183×`** | `1.0183×` | **`5/0/0`** | **`-2.231`** |

### `s38_base` (`gdn=False, W=32`) vs `s38_gdn` (`gdn=True, W=32`)

| Shape | Base (ms) | `s38_gdn` (ms) | `sp` | `pr` | W / T / L | `Δ` (ms) |
|---|---:|---:|---:|---:|---|---:|
| `1x4096x0` | `24.910 ± 0.016` | `24.920 ± 0.078` | `0.9996×` | `0.9993×` | `1/0/4` | `+0.010` |
| `8x512x0` | `20.780 ± 0.150` | `20.691 ± 0.045` | `1.0043×` | `1.0041×` | `4/0/1` | `-0.089` |
| `8x4096x0` *(dev)* | `197.299 ± 0.092` | `196.784 ± 0.032` | `1.0026×` | `1.0023×` | `4/0/0` | `-0.515` |
| `1x512x32` | `39.801 ± 0.019` | `39.822 ± 0.015` | `0.9995×` | `0.9995×` | `1/0/4` | `+0.022` |
| `1x4096x32` | `41.928 ± 0.033` | `41.943 ± 0.042` | `0.9996×` | `0.9997×` | `1/0/4` | `+0.015` |
| `32x256x32` | `83.267 ± 0.006` | `83.338 ± 0.140` | `0.9991×` | `0.9992×` | `2/0/3` | `+0.072` |
| `64x1024x32` *(dev)* | `124.334 ± 0.063` | `124.324 ± 0.053` | `1.0001×` | `0.9996×` | `2/0/3` | `-0.010` |

Note: `backbone.py` routes all `T >= 512` prefills through `gdn_prefill_fused_gated_q8`, so `s38_gdn` does not execute its patched `gdn_prefill_fast` on any of these 7 E2E shapes; the small `8x512x0`/`8x4096x0` differences (`+0.26%–0.43%`) are session/thermal/cache variance (same `s38_base` drift of `~0.3–1.1 ms` appears across pairs on `1x4096x0` and `8x4096x0`).

### Batched `>32` Decode Probe (`4` reps, `2` warmup — `win16` flushes at `k=15,31` vs `win32` at `k=31`)

| Pair | Shape | Base (ms) | Cand (ms) | `sp` | `pr` | W / T / L | `Δ` (ms) |
|---|---|---:|---:|---:|---:|---|---:|
| `s38_base` vs `s38_win16` | `32x256x40` | `103.189 ± 0.104` | **`102.272 ± 0.142`** | **`1.0090×`** | `1.0088×` | **`4/0/0`** | `-0.917` |
| `s38_base` vs `s38_win16` | `64x256x40` | `135.264 ± 0.079` | **`132.702 ± 0.014`** | **`1.0193×`** | `1.0192×` | **`4/0/0`** | `-2.562` |
| `s38_base` vs `s38_comb` | `32x256x40` | `103.221 ± 0.160` | **`102.248 ± 0.061`** | **`1.0095×`** | `1.0095×` | **`4/0/0`** | `-0.973` |
| `s38_base` vs `s38_comb` | `64x256x40` | `135.269 ± 0.087` | **`132.809 ± 0.138`** | **`1.0185×`** | `1.0188×` | **`4/0/0`** | `-2.460` |

## 6. Long-Context Parity & Merge-Boundary Analysis (Steps Around `16` and `32`)

All 4 variants are **finite** across all 5 long/batched parity probes vs BF16 `SlotBackbone`:

| Probe | `s38_base` | `s38_win16` | `s38_comb` | `s38_gdn` |
|---|---|---|---|---|
| `1x4096+32` *(repeated stream)* | `0/33` (`1.0000`, `1e-6`) | `0/33` (`1.0000`, `1e-6`) | `0/33` (`1.0000`, `1e-6`) | `0/33` (`1.0000`, `1e-6`) |
| `8x512+8` | `1/72` (`0.986111`, `0.001983`) | `1/72` (`0.986111`, `0.001983`) | `1/72` (`0.986111`, `0.001983`) | `1/72` (`0.986111`, `0.001983`) |
| `1x1024+8` | `0/9` (`1.000000`, `0.003731`) | `0/9` (`1.000000`, `0.003731`) | `0/9` (`1.000000`, `0.003731`) | `0/9` (`1.000000`, `0.003731`) |
| `32x64+40` | `19/1312` (`0.985518`, `0.002499`) | `20/1312` (`0.984756`, `0.002492`) | `20/1312` (`0.984756`, `0.002492`) | `19/1312` (`0.985518`, `0.002499`) |
| `64x64+40` | `33/2624` (`0.987424`, `0.002700`) | `34/2624` (`0.987043`, `0.002694`) | `34/2624` (`0.987043`, `0.002693`) | `33/2624` (`0.987424`, `0.002699`) |

### Merge-Boundary Breakdown (`win32` vs `win16`)

`gdn_win32_flush_all18_fp12_launch` executes **after** logits for `win_pos == W - 1`, so the first decode step reading the flushed FP12 `S0` is 0-indexed `k=16` (`win16`) and `k=32` (`win16` and `win32`).

| Source | Range (`k`, 0-indexed) | `n` | `s38_base` (misses / top-1 / KL) | `s38_win16` (misses / top-1 / KL) | `Δmiss` / `ΔKL` |
|---|---|---:|---|---|---:|
| `s32_*` agg (4×32 seqs) | `k=0..15` *(pre-flush)* | `2048` | `27` / `0.986816` / `0.002328` | `27` / `0.986816` / `0.002328` | **`0` / `0.000000`** |
| `s32_*` agg (4×32 seqs) | `k=16..31` *(`win16` flushed)* | `2048` | `21` / `0.989746` / `0.002221` | `27` / `0.986816` / `0.002232` | **`+6` / `+0.000011`** |
| `s32_*` agg (4×32 seqs) | `k=32..95` *(both flushed)* | `8192` | `104` / `0.987305` / `0.002227` | `108` / `0.986816` / `0.002229` | `+4` / `+0.000003` |
| `32x64+40` | `k=0..15` | `512` | `10` / `0.980469` / `0.002619` | `10` / `0.980469` / `0.002619` | `0` / `0.000000` |
| `32x64+40` | `k=16..31` | `512` | `6` / `0.988281` / `0.002315` | `8` / `0.984375` / `0.002324` | `+2` / `+0.000010` |
| `32x64+40` | `k=32..39` | `256` | `1` / `0.996094` / `0.002395` | `0` / `1.000000` / `0.002343` | `-1` / `-0.000052` |
| `64x64+40` | `k=0..15` | `1024` | `15` / `0.985352` / `0.002769` | `15` / `0.985352` / `0.002769` | `0` / `0.000000` |
| `64x64+40` | `k=16..31` | `1024` | `10` / `0.990234` / `0.002591` | `12` / `0.988281` / `0.002632` | `+2` / `+0.000041` |
| `64x64+40` | `k=32..39` | `512` | `6` / `0.988281` / `0.002626` | `5` / `0.990234` / `0.002513` | `-1` / `-0.000113` |

Exact boundary windows on `s32_*` (`n=128/step`, see JSON for all 96 steps):
- `around_15`: `base` `k13:0, k14:2, k15:3, k16:1, k17:2` vs `win16` `k13:0, k14:2, k15:3, k16:1, k17:2` (no immediate `k=16` miss spike; `KL` `0.00220 → 0.00215`).
- `around_31`: `base` `k29:1, k30:3, k31:0, k32:3, k33:3` vs `win16` `k29:3, k30:2, k31:1, k32:2, k33:2`.
- `around_79`: `base` `k77:3, k78:1, k79:2, k80:7, k81:2` vs `win16` `k77:3, k78:1, k79:5, k80:4, k81:2`.

The `win16` accuracy drift is therefore **not** an isolated spike at `k=16`; it matches identically for `k=0..15` and diverges mildly after the first flush (`+6` misses in `k=16..31`, `+4` in `k=32..95` on `s32_*`), which is enough to tip `s32_810` across the `0.984` gate (`0.985677 → 0.983724`).

## 7. Summary & Status

- **Completed in 1 paid L40S session** (`483.3 s`, `runner_returncode=0`, `errors={}`, zero relaunch).
- **Clear positive:** `s38_gdn`'s `gdn_prefill.py` patch is bitwise identical to `s38_base` and delivers **`1.4105×` on `64x512`**, **`1.3435×` on `1x16384`**, and **`1.2152×` on `1x4096`** (`25/25` paired wins each; `+1.25%` on `4x2048`), with all 7 accuracy groups passing identically.
- **Clear negatives / blockers:**
  - `s38_gdn`'s `gdn_decode.cu` `WARPS=8` patch regresses `B=64` (`0.9871×`, `1/0/40` wins) and is near-neutral on `B=256`/`512` (`1.0011×`/`1.0040×`).
  - `s38_win16` (and `s38_comb`) deliver clean speedups on `B>=32` (`+0.89%–1.55%` on `32x256x32`, `+1.83%–1.90%` on `64x1024x32`, `+0.90%–0.95%` on `32x256x40`, `+1.85%–1.93%` on `64x256x40`, all `100%` paired wins), **but FAIL the 7-group accuracy gate on `s32_810` (`50/3072 = 0.983724 < 0.984`)**.
- **No promotion performed.** `my_submission/`, prior stage files, and official files are untouched.
- **No L4 projections.** Any candidate adoption (e.g., isolating `gdn_prefill.py` without `gdn_decode.cu` `WARPS=8`, or revisiting `win16` precision) requires separate validation.
