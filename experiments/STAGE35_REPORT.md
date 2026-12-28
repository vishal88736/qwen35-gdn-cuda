# Stage 35 Research Integration Report — Experimental (Local RTX 4050 Only)

> **Status — Experimental Only (Local RTX 4050 Only; No L40S or L4 Claims):** Built and evaluated strictly on **local `NVIDIA GeForce RTX 4050 Laptop GPU`** (`20 SMs`, `5,821.8 MiB` VRAM, `24.0 MiB` L2, `100.0 KB` smem/SM, `sm_89`, Torch `2.16.0+cu132`, CUDA `13.2`, Triton `3.9.0`, `../.venv/bin/python`, `PYTHONPATH=$PWD`). No cloud, Modal, paid calls, push, external downloads, or changes to `my_submission/`, official files, prior experiments/results, or global settings were made. **No L40S or L4 performance is measured or claimed in this report.** Exact frozen reference is `experiments/stage34_candidate/` (commit `7d1fdc1`, verified byte-for-byte identical to `experiments/.build/s32/s34_i8r_e8_ns_n1024`).

Raw evidence (all in [experiments/results/stage35/](results/stage35/)):
- Progress log: [PROGRESS.md](results/stage35/PROGRESS.md)
- Experiment A (tile tuning): [i8_tile_tune_4050.json](results/stage35/i8_tile_tune_4050.json), [i8_tile_paired_4050.json](results/stage35/i8_tile_paired_4050.json)
- Experiment B (DeltaLog merge grid): [deltalog_micro_4050.json](results/stage35/deltalog_micro_4050.json)
- Unit parity (incl. odd shapes): [unit_parity_4050.json](results/stage35/unit_parity_4050.json)
- Long & odd-shape parity: [long_odd_4050.json](results/stage35/long_odd_4050.json)
- Paired 5-scored-shape timings: [pair_4050.json](results/stage35/pair_4050.json), [pair_extra_4050.json](results/stage35/pair_extra_4050.json)
- 7-group accuracy gate (best candidate `s35_tile_tuned`): [s35_tile_tuned_gate.json](results/stage35/s35_tile_tuned_gate.json)
- Standalone kernel correctness (`58/58`): [kernels_s35_tile_tuned.json](results/stage35/kernels_s35_tile_tuned.json)

## 1. Summary of Outcomes

| Experiment | Isolated Build (`experiments/.build/s35/`) | Single File Changed vs Stage 34 | Microbench (RTX 4050) | E2E Paired vs `s34_ref` (RTX 4050) | Correctness | Recommendation |
|---|---|---|---|---|---|---|
| **A: Shape-based Triton INT8 tile tuning** (`arXiv:2606.14598`) | `s35_tile_tuned` | `quant_gemm.py` | `M4096_N1024_K3584_r1`: **`1.0043x`** (`13/15`); `M8192_N1024_K3584_r1`: **`1.0028x`** (`14/15`); **`128x128_w8_s3` lost 16/16 (`0.798x–0.870x`)** | `pair_4050` 4/5 geomean `1.00298x`; `pair_extra` (`64x1024x32` `1.00027x`, 7-rep `1x4096x0` `1.00752x`, `8x512x0` `0.99341x` `0/7`); 5-scored combined `1.00243x` (within laptop thermal noise) | Unit parity **`diff=0.0`** (12/12 incl. odd); **7/7 gate PASS**; **58/58 kernels PASS** | **Experimental only** (do not promote; tiny `~0.05 ms` microbench delta masked by RTX 4050 variance) |
| **B: DeltaLog FP12 flush grid `512 -> 256`** (`arXiv:2608.15533`) | `s35_deltalog_g256` | `s0_fp10_win32.cu` | **`B=32`: `0.9662x` (`0/19`)**, **`B=64`: `0.9647x` (`0/19`)** — **REGRESSED on RTX 4050** | `pair_4050` 4/5 geomean `0.99470x`; `32x256x32` `1.00050x` (`4/7`); **`64x1024x32` `0.99931x` (`0/3`, `+0.264 ms`)**; 5-scored combined `0.99562x` | Codegen diff verified (`0x200 -> 0x100`); **70-step bitwise FP12 state equivalence PASS** (`B=32, 64`); `32x64+36` E2E parity matches `s34_ref` | **Reject on RTX 4050** (keep `g512` locally; note hardware-specific wave effect vs Stage 34 L40S note) |

Neither experiment alters model weights, model architecture, token count, layer count, or vocabulary (`248,320`). Canonical `my_submission/` remains untouched.

## 2. Paper Credits & Screening

### Tested (Idea-Level Only — No Code Copied)
1. **Ali Asaria, Tony Salomone, and Deep Gandhi (2026)**, *Realizing Native INT8 Compute for Diffusion Transformers on Consumer GPUs: A Fused INT8 GEMM Kernel for Ideogram 4.0*, [`arXiv:2606.14598`](https://arxiv.org/abs/2606.14598).
   - Stage 34 already uses a fused Triton `int8 x int8 -> int32` tensor-core GEMM (`_w8a8_i8_row_gemm_kernel`) with fused dequantization and residual epilogue (`ADD_RES`). Stage 35 adapts only the bounded offline per-shape tile/warp/stage tuning methodology across `(M, N, K, add_res)` using synthetic inputs and measured selection (zero evaluation-input detection).
2. **Junqing Lin, Jingwei Sun, and Guangzhong Sun (2026)**, *DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding*, [`arXiv:2608.15533`](https://arxiv.org/abs/2608.15533).
   - Stage 34 already implements Win32 deferred materialization (`s0_fp10_win32.cu`) with FP12 checkpoints and an all-18-layer batched merge kernel (`gdn_win32_flush_all18_fpn_mma_kernel<12>`). Stage 35 independently tests merge grid-cap scheduling (`256` vs `512`) at `B=32` and `B=64`, proves generated launch code differs, and verifies state equivalence beyond 32 steps.

### Screened and Excluded (Not Suitable / Out of Scope)
1. **Ivan Krivorotov, Egor Maximov, Aleksei Merkelov, Vasiliy Alekseev, Valentin Beliaev, Nikita Arsenin, Dmitry Bocharov, and Aleksei Goncharov (2026)**, *Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual*, [`arXiv:2612.02307`](https://arxiv.org/abs/2612.02307).
   - **Reason excluded:** Proposes a calibrated shared value basis across layers/requests paired with an approximate low-rank dynamic residual (spectral truncation or plane rotation) and INT8 coefficient packing. That requires model-specific offline basis calibration and approximate state compression rather than exact recurrent semantics, violating the strict no-model-change constraint and risking regressions on already thin accuracy margins (`b1_stress` has a 0-miss margin locally at `16/1024`, and Stage 34 noted `s32_2025` had a 1-miss margin on L40S).
2. **Aman Urumbekov (2026)**, *Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell*, [`arXiv:2612.14177`](https://arxiv.org/abs/2612.14177).
   - **Reason excluded:** Targets **Gated DeltaNet-2** (decoupled per-channel erase and write gates requiring a warp-register KKT secular solver for spectral stability) and **NVIDIA Blackwell** hardware/training workloads. Qwen3.5-0.8B uses scalar-decay GDN-1 inference on `sm_89` (Ada RTX 4050) in this run; both architecture and target GPU mismatch, and changing the recurrence violates no-model-change constraints.

## 3. Experiment A: Bounded Offline Shape-Based Triton INT8 Tile Tuning

Scripts: [tune_i8_s35.py](tune_i8_s35.py) (8-config screen + pairwise check) and [tune_i8_paired_s35.py](tune_i8_paired_s35.py) (round-robin interleaved tie-break eliminating clock drift across top 6 contenders, synthetic tensors only).

GEMMs tested (all 4 production `i8_row` projections, including `ADD_RES=True` residuals):
- `8192x1024, r=0` (GDN `in_proj_qkv+z`)
- `5120x1024, r=0` (Attn `in_proj_qkv`)
- `1024x2048, r=1` (GDN `out_proj` / Attn `o_proj`, residual fused)
- `1024x3584, r=1` (MLP `down_proj`, residual fused)
Across `M in {1024, 4096, 8192, 32768}` (`_prefill_chunk` caps `M` at `32768`).

### Compiled Triton Resource Footprint (`sm_89`, Triton `3.9.0`, `BK=128`)
| Config | `n_regs` | `n_spills` | Shared Mem (B) | Screening Status |
|---|---:|---:|---:|---|
| `64x128_w4_s3` *(Stage 34 `N>=5120`)* | 242 | 0 | 49,152 | Top contender |
| `128x64_w4_s3` *(Stage 34 default)* | 254 | 0 | 49,152 | Top contender |
| `64x64_w4_s3` | 158 | 0 | 32,768 | Clock-drift false win in screen; lost paired |
| `64x128_w8_s3` | 186 | 0 | 49,152 | Slower than `w4` in round-robin |
| `128x64_w8_s3` | 190 | 0 | 49,152 | Slower than `w4` in round-robin |
| `128x128_w8_s3` *(requested candidate)* | 242 | 0 | 65,536 | **Lost 16/16 (`0.7978x–0.8704x`)** |
| `128x128_w8_s2`, `64x128_w4_s4`, `128x64_w4_s4`, `128x128_w4_s3` | — | — | — | Eliminated in screen (`~15–25%` slower for `s2`/`s4`; `~5x` slower for `128x128_w4_s3`) |

### Round-Robin Interleaved Summary (`i8_tile_paired_4050.json`)
| Shape (`M_N_K_r`) | Stage 34 (`ms`) | `128x128_w8_s3` vs S34 | Best Config (`ms`) | Speedup vs S34 (wins/reps) | Selected Policy |
|---|---:|---:|---|---:|---|
| `M1024_N8192_K1024_r0` | `64x128_w4_s3` (`0.3246`) | `0.8321x` | `64x128_w4_s3` (`0.3246`) | `1.0000x` | keep `64x128_w4_s3` |
| `M1024_N5120_K1024_r0` | `64x128_w4_s3` (`0.2099`) | `0.8506x` | `64x128_w4_s3` (`0.2099`) | `1.0000x` | keep `64x128_w4_s3` |
| `M1024_N1024_K2048_r1` | `128x64_w4_s3` (`0.0932`) | `0.7988x` | `128x64_w4_s3` (`0.0932`) | `1.0000x` | keep `128x64_w4_s3` |
| `M1024_N1024_K3584_r1` | `128x64_w4_s3` (`0.1454`) | `0.7978x` | `64x128_w4_s3` (`0.1454`) | `1.0000x` (`8/15`) | keep `128x64_w4_s3` |
| `M4096_N8192_K1024_r0` | `64x128_w4_s3` (`1.2329`) | `0.8292x` | `64x128_w4_s3` (`1.2329`) | `1.0000x` | keep `64x128_w4_s3` |
| `M4096_N5120_K1024_r0` | `64x128_w4_s3` (`0.7629`) | `0.8381x` | `64x128_w4_s3` (`0.7629`) | `1.0000x` | keep `64x128_w4_s3` |
| `M4096_N1024_K2048_r1` | `128x64_w4_s3` (`0.3024`) | `0.8584x` | `128x64_w4_s3` (`0.3024`) | `1.0000x` | keep `128x64_w4_s3` |
| **`M4096_N1024_K3584_r1`** | `128x64_w4_s3` (`0.4823`) | `0.8704x` | **`64x128_w4_s3` (`0.4803`)** | **`1.0043x` (`13/15`)** | **switch -> `64x128_w4_s3`** |
| `M8192_N8192_K1024_r0` | `64x128_w4_s3` (`2.6561`) | `0.8356x` | `64x128_w4_s3` (`2.6561`) | `1.0000x` | keep `64x128_w4_s3` |
| `M8192_N5120_K1024_r0` | `64x128_w4_s3` (`1.7019`) | `0.8373x` | `64x128_w4_s3` (`1.7019`) | `1.0000x` | keep `64x128_w4_s3` |
| `M8192_N1024_K2048_r1` | `128x64_w4_s3` (`0.6553`) | `0.8402x` | `128x64_w4_s3` (`0.6553`) | `1.0000x` | keep `128x64_w4_s3` |
| **`M8192_N1024_K3584_r1`** | `128x64_w4_s3` (`1.0916`) | `0.8604x` | **`64x128_w4_s3` (`1.0885`)** | **`1.0028x` (`14/15`)** | **switch -> `64x128_w4_s3`** |
| `M32768_N8192_K1024_r0` | `64x128_w4_s3` (`10.8114`) | `0.8109x` | `64x128_w4_s3` (`10.8114`) | `1.0000x` | keep `64x128_w4_s3` |
| `M32768_N5120_K1024_r0` | `64x128_w4_s3` (`7.4116`) | `0.8398x` | `128x64_w4_s3` (`7.3830`) | `1.0039x` (`5/9`) | keep `64x128_w4_s3` (no majority) |
| `M32768_N1024_K2048_r1` | `128x64_w4_s3` (`2.6982`) | `0.8448x` | `128x64_w4_s3` (`2.6982`) | `1.0000x` | keep `128x64_w4_s3` |
| `M32768_N1024_K3584_r1` | `128x64_w4_s3` (`4.4657`) | `0.8594x` | `128x64_w4_s3` (`4.4657`) | `1.0000x` | keep `128x64_w4_s3` |

Measured selection rule encoded in `s35_tile_tuned/quant_gemm.py` (`_select_i8_row_cfg(M, N, K, add_res)`): switch only `(add_res and N == 1024 and K == 3584 and 2048 < M <= 16384)` to `(64, 128, 4, 3)`, keep Stage 34 defaults everywhere else, and catch `OutOfResources` with fallback `(64, 64, 4, 2)`. Zero evaluation-input detection. Notice how sharply RTX 4050 differs from Stage 34's historical L40S microbench (`128x128_w8_s3` was slower on **every** shape here because `65,536 B` shared mem limits active CTAs to 1/SM on `100 KB` RTX 4050 SMs with only `20 SMs`!).

**Screening clock-drift lesson:** In the initial sequential screen ([i8_tile_tune_4050.json](results/stage35/i8_tile_tune_4050.json)), `64x64_w4_s3` appeared faster on 4 shapes, yet immediately lost `0/15`, `0/15`, `1/15`, `0/15` (`0.935x–0.958x`) in paired interleaved verification. Likewise `M32768` residual `64x128_w4_s3` won in the first pair check (`1.0031x 9/9`, `1.0016x 7/9`) but tied/lost slightly in the 6-way round-robin tie-break (`2.7032 vs 2.6982`, `4.4964 vs 4.4657`), so the conservative rule kept `128x64_w4_s3` at `M=32768`.

**Unit parity ([unit_parity_4050.json](results/stage35/unit_parity_4050.json)):** All 12 shapes (including odd `4099x1024x3584 r=1`, `2051x1024x3584 r=1`, `1025x1024x3584 r=1`, `259x1025x2048 r=1`, `137x1024x3584 r=1`, `37x1024x2048 r=1`) achieved **`max_abs_diff_vs_s34 = 0.0`** (bitwise identical to Stage 34; full-K `int32` accumulation) and `rel_l2_vs_fp32` in `0.001653–0.001666`. All 8 screening configs also matched bitwise on aligned shapes and passed odd `259x1025x2048 r=1` (`rel_l2 = 0.001662`).

## 4. Experiment B: DeltaLog-Style Deferred State Merge Scheduling

Script: [bench_deltalog_s35.py](bench_deltalog_s35.py) -> [deltalog_micro_4050.json](results/stage35/deltalog_micro_4050.json).

### Verified Codegen Difference (`g512` vs `g256`)
- **Source diff:** Exactly 2 lines in `s0_fp10_win32.cu` (`const int grid = (total_bh < 512) ? total_bh : 512;` -> `256` for FP10 and FP12 launchers).
- **Compiled `.o` and loaded `.so` differ:**
  - `g256.so`: SHA-256 `26576ab4fe7784ef480eda83ecd6b314bea696babc2a1535932a8e2019eca187`
  - `g512.so`: SHA-256 `9827b7676b6ef9167cc9c34d302eb67193a36aa1163ca9c2c48cafae63de90f3`
- **Host launch disassembly (`objdump -d --disassemble=gdn_win32_flush_all18_fp12_launch`):**
  - `g512.so`: `a7cb: b8 00 02 00 00  mov $0x200,%eax` (`512`)
  - `g256.so`: `a7cb: b8 00 01 00 00  mov $0x100,%eax` (`256`)
- **Device kernel PTX/occupancy (`sm_89`):** PTX body is identical ignoring the mangled anonymous-namespace filename (`ptx_body_identical_ignoring_filename=True`), because the kernel iterates via runtime `%nctaid.x` (`gridDim.x`). `ptxas` reports `gdn_win32_flush_all18_fpn_mma_kernel<12>`: **48 registers, 0 B spill, 28,800 B smem** -> **3 CTAs/SM** (`60` concurrent CTAs on 20-SM RTX 4050).

### State Equivalence Beyond 32 Steps (70 Steps = 2 Full Flushes + 6 Deferred Steps)
- `wp = 30` verified as strict no-op (unchanged state buffers).
- **`B=32` (`total_bh = 9,216`, 18/18 layers FP32-checked):** `hi`, `lo`, `eb` **100% bitwise identical** between `g256` and `g512` at step 32 (`rel_l2 = 0.003336`, `max_abs = 0.001633` vs eager FP32) and step 64 (`rel_l2 = 0.004035`, `max_abs = 0.001749`); post-flush 6-step deferred readout (step 70) `torch.equal` with `rel_l2 = 0.003721` vs eager FP32.
- **`B=64` (`total_bh = 18,432`, 18/18 bitwise + layers 0 & 17 FP32-checked):** `hi`, `lo`, `eb` **100% bitwise identical** at step 32 (`rel_l2 = 0.003335`, `max_abs = 0.001372`) and step 64 (`rel_l2 = 0.004035`, `max_abs = 0.001701`); post-flush 6-step deferred readout `torch.equal` with `rel_l2 = 0.003728`.

### Paired Interleaved L2-Flushed Timings (RTX 4050, 32 MB L2 Flush, 19 Reps)
| Batch | `total_bh` | `g512` med ± MAD (ms) | `g256` med ± MAD (ms) | `sp (g256 vs g512)` | Wins (`g256`) | Informational Wave Sweep (`g60 / g120 / g256 / g512` ms) |
|---|---:|---:|---:|---:|---:|---|
| `B=32` | 9,216 | **`3.4352 ± 0.0018`** | `3.5553 ± 0.0021` | **`0.9662x` (3.5% slower)** | **`0/19`** | `3.4161 / 3.4176 / 3.5594 / 3.4417` |
| `B=64` | 18,432 | **`6.8771 ± 0.0163`** | `7.1291 ± 0.0144` | **`0.9647x` (3.7% slower)** | **`0/19`** | `6.8146 / 6.8065 / 7.0834 / 6.8654` |

**Hardware-specific negative finding:** On 20-SM RTX 4050 (`60` concurrent CTAs/wave), `g256` (`4×60 + 16`, 27% tail wave) regressed vs `g512` (`8×60 + 32`, 53% tail wave) and vs exact wave multiples `g60`/`g120` (~`0.02–0.07 ms` faster than `g512`, informational only — not built as a candidate to stay bounded). This is the **opposite sign** from Stage 34's historical L40S observation (`142 SMs`), underscoring that merge-grid caps must never be assumed portable across SM counts.

## 5. Isolated Builds & End-to-End Verification (Local RTX 4050)

Reproducible builder: [build_s35.py](build_s35.py) copies exact frozen [experiments/stage34_candidate/](stage34_candidate/) into `experiments/.build/s35/` and asserts SHA-256 single-file isolation:
- `s34_ref`: zero files changed
- `s35_tile_tuned`: only `quant_gemm.py` changed
- `s35_deltalog_g256`: only `s0_fp10_win32.cu` changed

### 5.1 Paired Interleaved Timings Across 5 Scored Shapes (+ `32x256x32` Flush Check)

Run 1 ([pair_4050.json](results/stage35/pair_4050.json), default allocator) and Run 2 ([pair_extra_4050.json](results/stage35/pair_extra_4050.json), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):

| Shape | Mode | `s34_ref -> s35_tile_tuned` (ms, sp, wins) | `s34_ref -> s35_deltalog_g256` (ms, sp, wins) |
|---|---|---|---|
| `1x4096x0` *(Run 1)* | `both_resident` | `141.746±0.531 -> 142.928±1.314` (`0.9917x`, 4/5) | `135.198±0.459 -> 135.950±0.848` (`0.9945x`, 2/5) |
| `8x512x0` *(Run 1)* | `both_resident` | `142.415±1.347 -> 140.234±0.822` (`1.0156x`, 4/5) | `130.868±0.829 -> 130.116±1.021` (`1.0058x`, 3/5) |
| `1x4096x32` *(Run 1)* | `both_resident` | `125.970±0.384 -> 125.234±0.121` (`1.0059x`, 3/5) | `125.556±0.292 -> 125.434±0.035` (`1.0010x`, 3/5) |
| `8x4096x0` *(Run 1)* | `reload_interleaved` | `1116.979±1.110 -> 1118.204±19.518` (`0.9989x`, 1/3) | `1097.323±2.088 -> 1122.232±2.312` (`0.9778x`, 0/3)* |
| `64x1024x32` *(Run 1)* | `reload_interleaved` | OOM (32 MiB short) | OOM (32 MiB short) |
| `64x1024x32` *(Run 2, exp_seg)* | `reload_interleaved` | `384.285±0.075 -> 384.180±0.001` (`1.0003x`, 2/3) | **`384.130±0.110 -> 384.394±0.115` (`0.9993x`, 0/3)** |
| **5-scored geomean (Run 1 + Run 2 `64x1024x32`)** | — | **`1.00243x`** (noise-level) | **`0.99562x`** (negative) |
| `1x4096x0` *(Run 2, 7-rep)* | `both_resident` | `136.359±1.780 -> 135.340±0.744` (`1.0075x`, 3/7) | — |
| `8x512x0` *(Run 2, 7-rep)* | `both_resident` | `127.413±0.838 -> 128.258±1.077` (`0.9934x`, 0/7) | — |
| `32x256x32` *(Run 2, 7-rep, flush fires at step 31)* | `both_resident` | — | `230.063±0.464 -> 229.947±0.167` (`1.0005x`, 4/7) |

*\*`g256` does not execute during `8x4096x0` prefill or `B=1` decode; the `0.9778x (0/3)` reading reflects RTX 4050 laptop reload/thermal drift. Conversely, on `64x1024x32` (tight MAD `0.110/0.115 ms`), `g256` was `+0.264 ms` slower (`0/3` wins), closely matching the standalone L2-flushed `B=64` microbench delta of `+0.252 ms`!*

### 5.2 7-Group Accuracy Gate (`s35_tile_tuned`, Cached `ref0..25.pt`, RTX 4050)

Hard gate: `>= 98.40%` tie-aware top-1 (`<= 16/1024`, `<= 49/3072`) AND mean KL `<= 0.005` on **each** group ([gate35.py](gate35.py) -> [s35_tile_tuned_gate.json](results/stage35/s35_tile_tuned_gate.json)):

| Group | `n` | Misses | Top-1 | Mean KL | Status | vs Stage 34 local JSON |
|---|---:|---:|---:|---:|---|---|
| `dev` | 1,712 | 25 | `98.5397%` | `0.002038` | PASS | identical (`25`, `0.002038`) |
| `b1_stress` | 1,024 | 16 | `98.4375%` | `0.002845` | PASS (**0-miss margin**) | identical (`16`, `0.002845`) |
| `b1_stress_2` | 1,024 | 11 | `98.9258%` | `0.002525` | PASS | identical (`11`, `0.002525`) |
| `s32_810` | 3,072 | 38 | `98.7630%` | `0.002258` | PASS | identical (`38`, `0.002258`) |
| `s32_1234` | 3,072 | 38 | `98.7630%` | `0.002194` | PASS | identical (`38`, `0.002194`) |
| `s32_2025` | 3,072 | 43 | `98.6003%` | `0.002265` | PASS | identical (`43`, `0.002265`) |
| `s32_31415` | 3,072 | 37 | `98.7956%` | `0.002203` | PASS | identical (`37`, `0.002203`) |

**Result: 7/7 PASS** (exact parity with frozen Stage 34 local gate).

### 5.3 Long-Context, >32-Step & Odd-Shape Parity ([long_odd_s35.py](long_odd_s35.py))

All 3 builds (`s34_ref`, `s35_tile_tuned`, `s35_deltalog_g256`) produced identical results:
- `1x1024+8` (`n=9`): `1/9` misses, mean KL **`0.005803`** *(reproduces Stage 34's small-probe negative `> 0.005` on this 9-token slice)*
- `1x4096+8` (`n=9`): `0/9` misses, mean KL `0.000000`
- `32x64+36` (`n=1,184`, **crosses Win32 flush boundary at step 31**): `9/1,184` misses (`99.2399%`), mean KL `0.002460`
- Odd shapes `1x137`, `3x513`, `2x1025`, `1x2051`: all finite and correct output shape (`odd=OK`)

### 5.4 Standalone Kernel Correctness (`evaluate.py --kernels-only`, RTX 4050)

[kernels_s35_tile_tuned.json](results/stage35/kernels_s35_tile_tuned.json) — **58/58 cases PASS** (Part 1 kernels unchanged from Stage 34):
- `conv1d_prefill`: `10/10` PASS, **`26.42x`** (`1x4096: 0.6257 ms 25.99x`, `4x2048: 1.2257 ms 26.51x`, `1x16384: 2.4247 ms 26.77x`)
- `conv1d_decode`: `11/11` PASS, **`4.60x`** (`1: 0.0044 ms 3.94x`, `32: 0.0228 ms 4.27x`, `256: 0.1804 ms 5.78x`)
- `gdn_prefill`: `10/10` PASS, **`15.28x`** (`1x4096: 1.1919 ms 15.23x`, `4x2048: 2.4044 ms 15.44x`, `1x16384: 4.9695 ms 15.16x`)
- `gdn_decode`: `11/11` PASS, **`5.00x`** (`1: 0.0133 ms 5.39x`, `32: 0.3891 ms 4.69x`, `256: 3.1099 ms 4.94x`)
- `gated_rmsnorm`: `16/16` PASS, **`6.73x`** (`16: 0.0041 ms 4.75x`, `4096: 0.0225 ms 3.68x`, `65536: 0.2949 ms 10.71x`, `262144: 1.1668 ms 10.97x`)

## 6. Negative Findings & Limitations

1. **`128x128_w8_s3` severely regressed on RTX 4050** (`0.7978x–0.8704x`, lost 16/16 shapes round-robin), opposite of Stage 34's historical L40S microbench hint. `128x128_w4_s3` ran `~5x` slower (consistent with register pressure; spill count not recorded in screening script); `num_stages=4` and `128x128_w8_s2` regressed `15–25%`.
2. **`s35_tile_tuned` E2E gain is within noise on RTX 4050:** Only 2 of 16 `(M, N, K, r)` shapes improved consistently (`~0.002–0.003 ms/layer` = `~0.05 ms` total over 24 layers vs `~130–140 ms` prefill). `8x512x0` flipped from `1.0156x (4/5)` in Run 1 to `0.9934x (0/7)` in Run 2.
3. **`s35_deltalog_g256` regressed on RTX 4050** (`B=32: 0.9662x 0/19`, `B=64: 0.9647x 0/19` L2-flushed microbench; `64x1024x32: 0.9993x 0/3`, `+0.264 ms` E2E).
4. **Laptop thermal / clock drift & VRAM ceiling:** Exact same `s34_ref` varied `127–142 ms` (`8x512x0`) and `1097–1117 ms` (`8x4096x0`) across runs; `64x1024x32` OOM'd by 32 MiB under the default allocator and required `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
5. **Thin accuracy margin & small-probe negative:** `b1_stress` is `16/1024` (0-miss margin locally), and `1x1024+8` (`n=9`) gave `1/9 (KL 0.005803 > 0.005)` identically to Stage 34.
6. **Hardware scope:** Results apply **only** to local RTX 4050 (`20 SMs`, Torch `2.16.0+cu132`, Triton `3.9.0`). No L40S or L4 runs were performed or claimed.

## 7. Reproducibility

```bash
PYTHONPATH=. ../.venv/bin/python experiments/tune_i8_s35.py
PYTHONPATH=. ../.venv/bin/python experiments/tune_i8_paired_s35.py
PYTHONPATH=. ../.venv/bin/python experiments/bench_deltalog_s35.py
PYTHONPATH=. ../.venv/bin/python experiments/build_s35.py
PYTHONPATH=. ../.venv/bin/python experiments/test_s35.py
PYTHONPATH=. ../.venv/bin/python experiments/long_odd_s35.py
PYTHONPATH=. ../.venv/bin/python experiments/pair_s35.py
PYTHONPATH=. ../.venv/bin/python experiments/pair_extra_s35.py
PYTHONPATH=. ../.venv/bin/python experiments/gate35.py s35_tile_tuned
PYTHONPATH=. ../.venv/bin/python evaluate.py experiments/.build/s35/s35_tile_tuned --kernels-only --out experiments/results/stage35/kernels_s35_tile_tuned.json
```
