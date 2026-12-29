# Ada experiments, stages 15–19

All measurements here are local RTX 4050 Laptop, 20 SM, Torch 2.16.0+cu132. No NVIDIA L4 results. The scoring PDF weights the ten kernel shapes at 40 points, the five model shapes at 40 and documentation at 20. Each timing score depends on the fastest correct entry on L4. There is no conversion from development geomean to points.

## Baseline and acceptance

Frozen a9c9a3a my_submission/score.json has ratios 6.5051, 7.1359, 3.8491 and 4.9926 (5.4651× geometric mean). The supplied 6.21, 6.41, 3.76 and 4.98 give 5.2251×. The archived 0.9886 figure covers a different position count. Compare 1,712 dev positions using tie-aware agreement ≥0.9854 and mean KL ≤0.00174. The evaluator's PASS alone is insufficient.

The earlier scratch_stage18/shared_fp8 run reached 6.3246× quick and 6.1689× full with W6 projections, FP8 state and rowwise prefill. Both scored 0.981308 and 0.00239646. Preserve that experiment separately. Neither meets the tighter limits.

## Forensics and traffic

See results/frozen_profile.json for per-component CUDA events, raw samples, peak allocated MiB, per-output errors and timing ranges. Component events instrument eager calls, so compare shares within an eager run only. Graph timings cover 32 steps together. The host enqueue proxy was 1.61 µs per zero operation. It includes Python overhead. No Nsight tools were available and driver performance counters were restricted. DRAM transactions, achieved occupancy, cache hit rates, warp stalls, bank conflicts, Tensor Core utilization and isolated graph launch cost remain unmeasured. Compiler metadata and static instruction counts cannot establish them.

| Workload | Instrumented wall ms | Largest components in ms |
|---|---:|---|
| B8 T4096 prefill | 1118.25 | INT8 GEMMs 440.63, fused MLP 312.08, GDN 130.57, conv 85.13, attention 79.91 |
| B1 ctx4096, one step | 5.188 | W8 2.172, W6 head 1.106, QKVZ+BA 0.896, attention 0.233, GDN 0.176 |
| B64 ctx1024, one step | 12.682 | GEMMs 3.918, window GDN 3.826, attention 2.527, fused MLP 1.364 |
| B32 ctx256, one step | 10.337 | W8A16 5.466, GDN 2.998, attention 0.472, conv 0.296 |

Amdahl estimate for halving one component is 1/(1−share/2). Halving fused MLP gives about 1.16× on long B8 prefill. Halving B1 GDN gives only 1.017× on that decode workload. B64 GDN and attention individually offer 1.18× and 1.11×. These are sensitivity estimates. See results/roofline.json for individual operations and byte ledgers.

Stage 14 reads 497,025,024 W8 body bytes plus 15,532,032 FP32 scale bytes and 1,179,648 BF16 BA bytes per ideal weight pass. B1 uses a 190,709,760-byte W6 head with 3,973,120 scale bytes. Tied BF16 embeddings remain for token lookup and exact rescoring. Each additional rescored row needs 2,048 weight bytes and a 2-byte result, with data-dependent counts. Logit scans and the full vocabulary write are included. The B1 FP16 state reads and writes 9,437,184 bytes each. B64 amortizes the 32-step flush and reads a growing update window. Residual epilogues, normalized inputs, convolution history, projection scratch and partial attention reductions are itemized in roofline.py. Packed weights and workspaces persist across steps. The scale copy occurs during initialization only.

| Frozen decode | Logical MB/step | Dense ops/byte | Streaming ms at 192 GB/s | Effective logical GB/s |
|---|---:|---:|---:|---:|
| B1 ctx512 | 740.62 | 2.03 | 3.86 | 173.5 |
| B1 ctx4096 | 763.33 | 1.97 | 3.98 | 172.7 |
| B32 ctx256 | 1628.31 | 29.53 | 8.48 | 174.5 |
| B64 ctx1024 | 2305.13 | 41.72 | 12.01 | 177.7 |

The roofline is min(compute peak, bandwidth × intensity). These are logical single-pass estimates at the initial context with mean window depth. They exclude exact row counts, cache effects, tile rereads, spills, runtime metadata and later context growth. The model is not a hard DRAM lower bound. B1 has little apparent streaming headroom. A major gain likely needs fewer bytes at fixed accuracy. Standalone GDN decode yields about 172 GB/s logical at B512 and 171 at B64. No local timing is projected onto L4.

## 15. MLP and output scales — retained in f0ae4fd

The paired gate/up Triton kernel already fuses SiLU, multiplication, BF16 rounding, H128 and INT8 conversion. The proposed 21 GiB round trip (32768 × 7168 × 2 × 2 × 24) is already absent in that path. Small-batch W8A16 decode still writes a BF16 intermediate. Ten cold samples per variant in results/mlp.json give these M32768 medians in ms.

| Original | Interleaved | Scale transpose | Both operands transposed | Materialized plus finish | Projection alone |
|---:|---:|---:|---:|---:|---:|
|12.631|12.740|12.290|13.738|14.212|9.779|

Projection alone omits the epilogue. The staged path changed values. Scale packing reduced Triton's reported spills from 6 to 0 and improved output and down projection medians from 2.858 to 2.743 and 4.883 to 4.761 ms. QKVZ worsened from 12.198 to 12.350, so its layout stays unchanged. Additional scale storage costs 9.375 MiB. Decode retains its original views.

| Paired prefill, ms | Frozen median ± MAD | Packed median ± MAD |
|---|---:|---:|
| B1 T4096 |154.228 ± 2.315|151.453 ± 1.756|
| B8 T512 |133.398 ± 1.011|130.782 ± 0.970|
| B8 T4096 |1126.237 ± 3.201|1108.174 ± 2.588|

Two warmups and eight alternating pairs per shape. All 30 prompts produced identical logits. All 24 measured pairs favored packed scales.

## 16. Grouped attention — keep original splits

The existing full tiles share vectorized INT8 K/V across four query warps per KV head with dp4a and split softmax merging. B64 ctx1024 has 384 MiB of unique INT8 payload across six layers before the new token, plus 3.125% scale storage. Four independent reads would add 1,152 MiB. That saving is already represented in the full tiles. Tails may reread fragments. T8/T16 kernels use 48/56 registers and 4352/8704 shared bytes.

Six interleaved graph samples per setting, 32 steps in ms. B1 ctx4096 with 32 splits took 140.770 versus 141.458/141.000/140.782/141.004 at 16/24/40/64. B64 ctx1024 with four splits took 415.006 versus 418.834/415.295/415.607/416.676 at 1/2/3/6. B32 ctx256 with eight took 298.023 versus 296.620 with four. The small B32 gain came with 17 changed argmaxes in 1024 positions relative to frozen, so it was not promoted. See results/graph_*.json.

## 17. Value tiles — keep 16 CTAs

B1 ctx4096 graph medians for 16/32/64/128 CTAs were 140.770/141.455/141.292/141.627 ms including external convolution, normalization and H128 for split variants. No changed top tokens in the test sequence, but logits differed. Registers per thread were 165/94/64/48 and shared bytes 5928/2096/1584/1328. The original 128-thread block has a register ceiling of three blocks per SM (25% warp occupancy before grid limits). Sixteen CTAs initially cover at most 80% of laptop SMs and 27.6% of L4 SMs. Extra work outweighed coverage here. Retest on L4 before selecting a different dispatch.

## 18. Persistent prefill — keep adaptive dispatch

The existing scan carries state across chunks. scan.py timed KKT, triangular solve and scan together over 36 requested configurations plus two single-stage controls. 26 passed the ragged B2 T137 output/state probe and 12 exceeded shared memory. Six interleaved samples per shape. B64 T512 favored BT32 BV64 four warps two stages at 8.813 ms. B1 T16384 favored BT64 BV64 four warps one stage at 4.824 ms. Both use 255 registers. Triton reported 84/128 spills and 47,748/40,960 shared bytes respectively. The first compiled with 56 asynchronous copy instructions. See results/scan.json.

B2 T512 favored BT64 (0.321 vs 0.348 ms), while B1 T137 favored BT32 (0.075 vs 0.086). Neither justifies a general switch on scored cases. Keep the existing B × 32 ≥ 2 × SM threshold (2 here, 4 on L4) pending device validation. The backbone also uses its separate fused gated quantization path. No new producer/consumer scheduler was validated.

## 19. Decode bandwidth and rescoring

The B32 profile motivated moving the existing W8A8 and deferred update path from 64 to 32 rows. The six precision settings in results/precision.json compare held BF16 reference logits for the full dev set. W6 gate/up across all layers exceeded KL at 0.0018253. Limiting W6 to the last eight layers with wider rescoring passed but raised B1 latency from 141.84 to 146.52 ms. The highest precision setting raised B64 from 415.61 to 611.55 ms. Neither merits promotion.

The eight-warp exact rescoring experiment in warp.patch assigned each warp its own candidate. Eight alternating graph measurements at B1 ctx4096 gave 141.75 ms original, 141.48 warp, 146.05 wide and 143.68 warp plus wide. At margin 5.5 one logit differed by 0.03125 vs the original kernel with the same margin, without changing top-1. Margin 2.5 matched on both B1 contexts but showed inconsistent timing gains. Rejected the CUDA change. See results/rerank.json.

With the original CUDA kernels, W6 head for B1 only and W8 for batched inputs, the 1.0 batched margin missed KL by 0.000000779. The last trial rescored candidates within 2.5 for the two-pass small-batch path (B < 8), retaining 1.0 for the large-batch one-pass path. All vocabulary entries still receive computed logits. A wider margin increases work on uncertain predictions.

### Reproduction

Run from the worktree root with the local environment, model path and PYTHONPATH pointing at the checkout. Use evaluate.py my_submission --share-weights --out followed by a fresh output filename. Do not overwrite the archived score. Run the scripts under experiments with the project interpreter. Use a9c9a3a for the original profile, graph, scan, MLP and roofline tests with the scripts from 5dd9be4. Use f0ae4fd for layout.py and precision.py. For rerank.py apply warp.patch with git apply --unidiff-zero in a disposable f0ae4fd checkout and place the frozen backbone_kernels.cu in experiments/.build/frozen.cu. batch.py reads the baseline class from f0ae4fd. profile_stage.py takes a run tag. All new variants derive from this repository. No external kernel code was imported.

The L4 run, hardware counters, final points, six PDFs and submission package remain pending. No paid resources were started.

### Retention decision

Keep only f0ae4fd over the frozen source. The layout trial passed 58/58 kernel tests and preserved development agreement and KL. The retained and frozen 96-step stress files match exactly. The paired prefill gain is 1.6–2.0% locally. Later independent profiles had slower B8 times than frozen, so both sets of measurements are shown. The evaluator's reference B1 latency changed from 18.825 to 16.344 ms between frozen and layout runs while submission latency changed from 4.296 to 4.292 ms. This explains the lower reported 5.4452× despite faster paired prefill. No retained 6× or 7× result.

The W8A8 rescore trial failed both longer stress limits and slowed B2. The separate BF16 window epilogue (window.patch, 71 registers, 10,428 shared bytes, zero compiler-reported local bytes) reduced B32 graph time by 12.2% but missed long-run top-1. Directly using the existing fused FP16 kernel at medium batch sizes (direct.patch) missed development KL and long-run top-1. No decode changes were promoted. B32 carries zero direct competition points. The next priorities on actual L4 are the long B8 prefill GEMMs and B64 state/attention kernels. Measure traffic and register spills there before changing dispatch.

Apply only one experimental patch at a time on f0ae4fd with git apply --unidiff-zero. The batched_full trial uses rescore.patch with the two conditional 2.5 margins set to 1.0. Run batch.py with a submission directory and output stem, and stress.py with a run tag then the submission directory. final_profile.json is the rejected rescore trial, retained_profile.json is the selected source. tables.py prints the tables below. my_submission/score.json remains the frozen archive.

### Full development runs

Latency in ms, decode per step. Each run uses its own measured reference. In particular the B1 reference varied substantially. Compare paired times before attributing changes to code.

| Run | P1 | P8 | D1 | D32 | Geomean | Tie-aware | Mean KL | Kernel cases passed | Internal gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|frozen|150.948|133.009|4.296|9.287|5.5841×|0.9871495|0.0017229921|58/58|pass|
|layout_full|147.052|129.207|4.292|9.308|5.4452×|0.9871495|0.0017229921|58/58|pass|
|warp_full|147.972|132.079|4.348|7.877|5.9101×|0.9877336|0.0017215862|58/58|pass|
|batched_full|148.746|134.829|4.292|7.865|5.6951×|0.9877336|0.0017407787|58/58|fail|
|rescore_full|145.265|129.188|4.294|7.867|5.6369×|0.9877336|0.0017333286|58/58|pass|
|window_full|142.994|129.424|4.295|7.975|5.8413×|0.9865654|0.0017180183|58/58|pass|
|direct_full|149.642|132.769|4.302|9.086|5.5856×|0.9877336|0.0017520399|58/58|fail|

### Decode dispatch comparison

Six alternating pairs, 32 CUDA graph steps, median ± median absolute deviation in ms. Same packed prefill in both. The 33rd step checks finiteness after the flush. It does not establish long-horizon reference accuracy.

| Batch × context | Original dispatch | Revised dispatch | Speed ratio |
|---|---:|---:|---:|
|rescore 2x512|143.2253 ± 0.1758|153.1208 ± 0.0717|0.935×|
|rescore 32x256|298.5518 ± 0.2606|257.0184 ± 0.6324|1.162×|
|rescore 33x137|382.6261 ± 0.2878|261.0483 ± 0.2268|1.466×|
|rescore 63x129|512.0459 ± 0.5230|348.9019 ± 0.2125|1.468×|
|window 2x512|143.4168 ± 0.2319|143.2530 ± 0.1194|1.001×|
|window 32x256|298.6742 ± 0.0615|262.2443 ± 0.2898|1.139×|
|window 33x137|384.6277 ± 0.5226|353.2419 ± 0.2801|1.089×|
|window 63x129|513.7500 ± 0.5427|445.4272 ± 0.4418|1.153×|
|direct 2x512|143.1311 ± 0.0993|143.1997 ± 0.2166|1.000×|
|direct 32x256|299.3608 ± 0.6815|291.1876 ± 0.5417|1.028×|
|direct 33x137|383.5873 ± 0.1572|370.7201 ± 0.1604|1.035×|
|direct 63x129|512.5406 ± 0.2493|504.2667 ± 0.0789|1.016×|

### Longer decode check

B32 ctx256 with 96 teacher-forced steps and three flush boundaries. A separate text sequence sampled from the local evaluation corpus. Counts exclude prefill. The conservative retention rule here requires both aggregate stress metrics and both development metrics to pass.

| Trial | Top-1 | KL | Misses out of 3072 | Stress gates |
|---|---:|---:|---:|---|
|frozen|0.9873047|0.0016707231|39|pass|
|retained|0.9873047|0.0016707231|39|pass|
|rescore|0.9847005|0.0019634792|47|fail|
|window|0.9843750|0.0016757443|48|fail|
|direct|0.9840495|0.0016742817|49|fail|

### Local shape checks for retained and rejected trials

Independent profile runs, median ± MAD in ms. Nine kernel samples after cache eviction, three model prompt samples after warmup, decode for all 32 steps. The three largest kernel reference computations were split along independent rows to fit 6 GB. Timings use full shapes. Peak allocated memory is a PyTorch measurement. Part 1 source is unchanged, so small changes there indicate run variation.

| Shape | Points | Frozen | Retained | Peak MiB | Rescore | Peak MiB | Window | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
|('gdn_prefill', (64, 512))|10|9.0839 ± 0.0061|9.4167 ± 0.0061|662.9|9.3686 ± 0.0481|662.9|9.1320 ± 0.0061|662.9|
|('gdn_prefill', (1, 16384))|5|4.8200 ± 0.0072|4.8282 ± 0.0041|340.9|4.8517 ± 0.0050|340.9|4.8507 ± 0.0051|340.9|
|('gdn_decode', 512)|10|6.3029 ± 0.0074|6.2802 ± 0.0102|1080.9|6.2945 ± 0.0225|1080.9|6.2915 ± 0.0225|1080.9|
|('gdn_decode', 64)|5|0.7905 ± 0.0020|0.7946 ± 0.0031|177.9|0.7965 ± 0.0029|177.9|0.7990 ± 0.0018|177.9|
|('gated_rmsnorm', 1048576)|2|5.6415 ± 0.0110|5.5429 ± 0.0236|816.9|5.7344 ± 0.0604|816.9|5.5470 ± 0.0224|816.9|
|('gated_rmsnorm', 1024)|2|0.0095 ± 0.0003|0.0093 ± 0.0001|49.6|0.0092 ± 0.0000|49.6|0.0102 ± 0.0000|49.6|
|('conv1d_prefill', (64, 512))|2|5.6392 ± 0.0092|5.7180 ± 0.0410|819.9|5.6197 ± 0.0082|819.9|5.7283 ± 0.0911|819.9|
|('conv1d_prefill', (1, 16384))|1|2.8672 ± 0.0223|2.8242 ± 0.0061|432.9|2.8918 ± 0.0123|432.9|2.9041 ± 0.0348|432.9|
|('conv1d_decode', 512)|2|0.3727 ± 0.0012|0.3787 ± 0.0019|108.9|0.3756 ± 0.0012|108.9|0.3778 ± 0.0011|108.9|
|('conv1d_decode', 64)|1|0.0481 ± 0.0010|0.0584 ± 0.0011|56.4|0.0573 ± 0.0007|56.4|0.0584 ± 0.0010|56.4|
|prefill_b1_t4096|5|150.9427 ± 0.0398|146.0582 ± 0.0686|1695.6|147.2369 ± 0.3994|1695.6|149.5990 ± 0.2050|1695.6|
|prefill_b8_t512|5|137.9174 ± 0.2867|139.3449 ± 0.4268|1741.2|132.3725 ± 1.2841|1741.2|134.8795 ± 1.9110|1741.2|
|prefill_b8_t4096|10|1124.4677 ± 13.6089|1131.8600 ± 3.6444|3211.6|1114.8737 ± 0.3572|3211.6|1124.0908 ± 0.0349|3211.6|
|decode_b1_ctx4096|10|141.4540 ± 0.0806|141.7329 ± 0.0522|1697.6|141.9080 ± 0.1229|1697.6|141.8260 ± 0.0164|1697.6|
|decode_b64_ctx1024|10|415.0016 ± 0.1853|414.3585 ± 0.7023|4313.9|415.5064 ± 0.9196|4313.9|415.9334 ± 0.7024|4313.9|
|decode_b32_ctx256|0|298.6752 ± 0.0113|298.7469 ± 0.5192|2211.1|257.8093 ± 0.0533|2357.3|263.1178 ± 0.3735|2357.1|
|decode_b1_ctx512|0|136.6323 ± 0.1293|137.5601 ± 0.0318|1478.3|136.8791 ± 0.0942|1478.3|136.9609 ± 0.0572|1478.3|
