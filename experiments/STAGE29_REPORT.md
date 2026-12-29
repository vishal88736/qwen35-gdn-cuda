# Stage 29 Report — Tensor-Core MMA Flush + `BT=32 w8 s3` Low-Batch Prefill (RTX 4050)

All measurements are **local NVIDIA GeForce RTX 4050 Laptop GPU** (20 SMs, 6141 MiB VRAM, Torch 2.16.0+cu132). No paid GPU / Modal jobs were started; real NVIDIA L4 numbers remain pending explicit user authorization. Frozen `my_submission/score.json`, `evaluate.py`, `gdnbench/`, and `../scratch_stage18/shared_fp8` were left untouched.

## Summary & `evaluate.py --share-weights` Results (58/58 Kernel Cases Passed on All Evaluated Builds)

`decode_b1_ctx512` baseline swung `14.869–16.582 ms` (`11.5%`) and `prefill_b8_t512` showed thermal drift (`126.75–132.10 ms`) across standalone runs, so both standalone `evaluate.py` and paired-interleaved anchored speedups (relative to `stage28_w4_dn_fp10_full.json`) are reported honestly below.

| Build | `p1` `1x4096` ms | `p8` `8x512` ms | `d1` `1x512` ms (`base`) | `d32` `32x256` ms | Raw `evaluate.py` | Norm to `15.415 ms` B1 | Paired-Anchored vs `s28_fp10` | `64x1024x32` ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `compact21` | 146.392 (6.44×) | 130.834 (7.14×) | 4.061 (15.415) | 7.955 (5.83×) | 5.6467× | 5.6482× | — | 415.273 |
| `stage28_w4_dn_fp10` | 140.187 (6.74×) | 128.176 (7.24×) | 3.668 (16.582) | 7.300 (6.32×) | **6.1050×** | 6.0001× | 6.1050× (6.0001×) | 383.795 |
| `stage28_w4_dn_fp12` | 140.650 (6.70×) | 126.752 (7.35×) | 3.666 (14.869) | 7.483 (6.18×) | 5.9274× | 5.9809× | — | *(throttled 528.3)* |
| **`stage29_w4_dn_fp12`** | 139.592 (6.76×) | 132.096 (7.07×) *(warm)* | 3.679 (16.058) | 7.535 (6.17×) | 5.9839× | 5.9274× | **6.1177× (6.0126×)** | **390.512 ± 0.095** |
| **`stage29_w5_k512_dn_fp12`** | **138.113 (6.82×)** | 129.023 (7.21×) | 3.773 (16.004) | 7.515 (6.18×) | **6.0006×** | 5.9369× | **6.0826× (5.9781×)** | *(same B64)* |
| **`stage29_w5_k512_dn_fp12_bt16`** | *(paired only)* | *(paired only)* | *(paired only)* | *(paired only)* | — | — | **6.0522× (5.9482×)** | *(same B64)* |

Raw JSON: [stage28_w4_dn_fp10_full.json](results/stage28_w4_dn_fp10_full.json), [stage28_w4_dn_fp12_full.json](results/stage28_w4_dn_fp12_full.json), [stage29_w4_dn_fp12_full.json](results/stage29_w4_dn_fp12_full.json), [stage29_w5_k512_dn_fp12_full.json](results/stage29_w5_k512_dn_fp12_full.json), [b64_single.json](results/b64_single.json).

### Accuracy & Stress Gates (`dev` ≤ 0.00174 / ≤ 24 misses; `s32_810` ≤ 0.00174 / ≤ 44 misses)

| Variant | `dev` (1,712) | `s32_810` (3,072) | `s32_1234` (3,072) | `s32_2025` (3,072) | `b1_stress` (1,024) | `ebias` / LM random KL | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `stage28_w4_dn_fp10` | 0.001733 (22) | 0.001715 (42) | 0.001707 (41) | 0.001714 (39) | 0.003801 (21) | 1B `ebias` / 0.01270 | PASS *(0.4% dev KL margin)* |
| `stage28_w4_dn_fp12` | 0.001702 (23) | 0.001590 (41) | 0.001552 (40) | 0.001571 (44) | 0.003801 (21) | None / 0.01270 | PASS |
| **`stage29_w4_dn_fp12`** | 0.001704 (24) | 0.001615 (41) | 0.001593 (38) | 0.001597 (45) | **0.003776 (18)** | None / 0.01270 | **PASS** *(24/24 dev, 45 unseen 2025)* |
| **`stage29_w5_k512_dn_fp12`** | **0.001687 (24)** | 0.001615 (41) | 0.001593 (38) | 0.001597 (45) | **0.003758 (18)** | **None / 0.00616** | **PASS** *(7.6× dev KL margin)* |
| **`stage29_w5_k512_dn_fp12_bt16`** | **0.001684 (23)** | 0.001615 (41) | 0.001593 (38) | 0.001597 (45) | 0.003783 (21) | **None / 0.00616** | **PASS** *(8.1× dev KL margin, 1 dev miss buffer)* |
| `stage29_w4_dn_fp10` | 0.001736 (23) | 0.001704 (**49**) | 0.001703 (40) | 0.001709 (45) | 0.003776 (18) | 1B `ebias` / 0.01270 | **FAIL** (`s32_810` 49/44) |
| `stage29_w5_k512_dn_fp10` | 0.001719 (23) | 0.001704 (**49**) | 0.001703 (40) | 0.001709 (45) | 0.003758 (18) | 1B `ebias` / 0.00616 | **FAIL** (`s32_810` 49/44) |

Note on margins: `stage28_w4_dn_fp12` measured `44/44` misses on unseen `s32_2025` (not `< 40`), and `stage29_*_fp12` measured `24/24` on `dev` and `45/44` on unseen `s32_2025` while passing `dev` (`0.001687`–`0.001704` vs `0.00174`) and `s32_810` (`41/44`, `0.001615`) with wide KL margin (`0.000125` on `s32`). `stage29_w5_k512_dn_fp12` adds `W5g64 k=512` LM head (uniform-random-token KL `0.00616 < 0.01`) at `+0.086 ms/step` on `B=1` decode.

## Stage 29 Kernels & Paired Interleaved Results

### 1. Tensor-Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` Flush ([s0_fp10_mma_flush.cu](s0_fp10_mma_flush.cu))
- Stages FP32 rank-32 outer-product output through `s_ep[16][128]` into coalesced `vx=tid&15` `__stcs` bit-packing; conflict-free `s_wk_t[128][40]` and `s_wu_t[128][40]` (`28.7 KB` total smem).
- Isolated 18L `B=32` flush: `fp16_orig=4.697 ms`, `fp10_scalar=5.766 → fp10_mma=3.797 ms (1.52×)`, `fp12_scalar=5.993 → fp12_mma=3.628 ms (1.65×)`.
- End-to-end paired `32x256x32` ([paired29.py](paired29.py)):
  - `stage28_w4_dn_fp12 → stage29_w4_dn_fp12`: `246.513 → 244.458 ms` (**`1.0084×`, 6/6 wins**, `−2.055 ms`).
  - `stage28_w4_dn_fp10 → stage29_w4_dn_fp10`: `241.265 → 239.371 ms` (**`1.0079×`, 6/6 wins**, `−1.894 ms`, sub-240 ms ceiling, though `fp10` failed `s32_810`).

### 2. Low-Batch `BT=32, kkt_nw=2, scan_nw=8, scan_ns=3` Fused GDN Prefill ([build_stage29.py](build_stage29.py))
- Trigger: `if B * H <= _get_num_sms(qkv.device)` (1 CTA/SM regardless; `BT=32, w8, s3` uses `93.3 KB` smem inside sm_89's `99 KB` limit and cuts spills `88 → 4`; `s4` overflows `130.9 KB`).
- Full `KKT + solve + scan` ([gdn_bt32_full_bench29.py](gdn_bt32_full_bench29.py), [gdn_bt32_stages29.py](gdn_bt32_stages29.py)):
  - `B=1, T=4096`: `1.4570 → 1.2181 ms` (**`1.1962×`, +4.30 ms / 18L**).
  - `B=1, T=1024`: `0.3574 → 0.3118 ms` (**`1.1460×`**); `B=1, T=512`: `0.1930 → 0.1720 ms` (**`1.1222×`**).
  - `B=2, T=2048` and `B=8, T=512`: kept at `BT=16, w4, s2` on 20-SM 4050 (on 58-SM L4, `B <= 3` automatically gets `BT=32, w8, s3`!).
- End-to-end paired `1x4096x0`: `stage28_w4_dn_fp12 → stage29_w4_dn_fp12` `146.363 → 142.428 ms` (**`1.0276×`, 6/6 wins**, `−3.935 ms`); `b1_stress` improved **`21 → 18` misses**.

### 3. Direct Paired Interleaved Tables
- `stage28_w4_dn_fp10` vs `stage29_w4_dn_fp12` ([paired29_stage28_w4_dn_fp10_vs_stage29_w4_dn_fp12.json](results/paired29_stage28_w4_dn_fp10_vs_stage29_w4_dn_fp12.json)):
  - `1x4096x0`: `145.271 → 141.447 ms` (**1.0270×**, 6/6 wins)
  - `8x512x0`: `131.245 → 131.772 ms` (0.9960×, 2/6)
  - `1x512x32`: `117.022 → 116.926 ms` (1.0008×, 4/6)
  - `1x4096x32`: `122.065 → 122.214 ms` (0.9988×, 1/6)
  - `32x256x32`: `241.531 → 245.220 ms` (0.9850×, 0/6, `+0.115 ms/step`)
  - **Net 4-scenario geomean delta: `1.0021×` faster** than `stage28_w4_dn_fp10`, with zero `ebias` and full FP16 range.
- `stage29_w4_dn_fp12` vs `stage29_w5_k512_dn_fp12` ([paired29_stage29_w4_dn_fp12_vs_stage29_w5_k512_dn_fp12.json](results/paired29_stage29_w4_dn_fp12_vs_stage29_w5_k512_dn_fp12.json)):
  - `1x512x32`: `118.034 → 120.782 ms` (0.9773×, `+0.086 ms/step`)
  - `1x4096x32`: `122.399 → 124.742 ms` (0.9812×, `+0.073 ms/step`)
- `stage29_w5_k512_dn_fp12` vs `stage29_w5_k512_dn_fp12_bt16` ([paired29_stage29_w5_k512_dn_fp12_vs_stage29_w5_k512_dn_fp12_bt16.json](results/paired29_stage29_w5_k512_dn_fp12_vs_stage29_w5_k512_dn_fp12_bt16.json)):
  - `1x4096x0`: `150.202 → 153.463 ms` (0.9788×, `−3.26 ms`)
  - `8x512x0`: `134.259 → 134.054 ms` (1.0015×)
  - `1x512x32`: `120.113 → 120.115 ms` (1.0000×)
  - `32x256x32`: `245.580 → 245.613 ms` (0.9999×)
  - **Net delta: `0.9950×`** (`6.0522×` raw-anchored / `5.9482×` norm-anchored), gaining 1 dev miss buffer (`24 → 23/24`) and lowering dev KL `0.001687 → 0.001684`.

### 4. MMA Flush Drift Investigation (Why `fp10` Failed `s32_810`)
Diagnosed in [diag_mma_flush29.py](diag_mma_flush29.py), [step_diff29.py](step_diff29.py), [diag_real_flush29.py](diag_real_flush29.py), and [diag_chaos29.py](diag_chaos29.py):
- **Zero bugs in `gdn_win32_flush_all18_fpn_mma_kernel`:** `stage28` is bit-deterministic (`0.000000`), `stage29_with_28s0` matches `stage28` identically (`0.000000`), and `stage28_with_29s0` matches `stage29` identically (`0.000000`).
- On real `s32_810` step-31 state, `MMA` vs `scalar` flush matches to `rel_l2 = 2.28e-5` (`max_abs = 0.00195`, zero diffs `> 0.01`) and matches FP32 ref identically (`0.0033462108` vs `0.0033462115`), producing only `112/151M` (`7.4e-7`) `fp12` and `174/151M` (`1.15e-6`) `fp10` ±1 rounding carries in `s0_hi`.
- Because `fp10` sits near the accuracy edge, even those `1.15e-6` rounding carries shifted `s32_810` misses from `42 → 49` (while KL stayed `0.001715 → 0.001704`). That confirms **`fp10` carries elevated hidden-test risk** compared to **`fp12`**.

### 5. Rejected on 20-SM RTX 4050 (Keep for 58-SM L4 Re-test)
- **2-pass Split-T (`gdn_split_t29.py`, `gdn_splitt_opt29.py`)**: zero-spill `splitt_p4_bv32` (`2.6573 ms`) and 3-pass **FLA `chunk_h`** (`2.3931 ms`) lost to 1-pass `bt16` (`1.4874 ms`) and `bt32_w8s3` (`1.2181 ms`) on 20 SMs (`16` CTAs only leave `4` SMs idle). Re-test on 58-SM L4 where `16` CTAs leave `42` SMs idle.

## Decision / Next Step
Ready for **one single authorized L4 validation run** comparing `stage28_w4_dn_fp10`, **`stage29_w4_dn_fp12`**, and **`stage29_w5_k512_dn_fp12`** back-to-back on 58 SMs (plus re-testing `Split-T` / `FLA` on L4), then promoting the L4-verified winner into `my_submission/` and regenerating reports.
