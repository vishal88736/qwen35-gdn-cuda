# Stage 31 local validation

Tested on the NVIDIA GeForce RTX 4050 Laptop GPU (6 GiB, SM89) with local weights only.
The canonical source is ada-lab/my_submission. Commit a4c01dc captures the complete Stage 29 checkpoint. The parent workspace submission stays frozen. The score.json inside the submission is historical. Use [the fresh evaluator output](results/p0/final.json).

## Accuracy

The W5 head used at B1 and B2 previously admitted the entire top bin when the cutoff was equal to the maximum. The new logic uses the same bins in both passes, admits every complete bin before the cutoff, and atomically distributes only the remaining per-row budget to the cutoff bin. All other entries retain their computed W5 logits. Tied row selection within that bin can vary with scheduling. No overflow rescan remains. Eight CUDA cases in test_cap31.py cover the full vocabulary tied, tied subsets, higher-scoring rows, a smaller budget and zero budget.

B1 stress uses 4 prompts of lengths 64, 192, 384 and 512 with 256 teacher-forced decode tokens each, seed 4201. The [ablation](results/p0/ablation.json) kept the capped W5 head in all variants.

| Change | Misses / 1024 | Mean KL |
|---|---:|---:|
| Capped head | 18 | 0.003758 |
| BF16 decode down projection using unrotated SwiGLU | 18 | 0.002999 |
| BF16 attention and KV including prefill, same projection weights | 20 | 0.003700 |
| FP32 reference recurrence from FP16 seed | 22 | 0.003783 |
| W8 down in first and last four layers | 14 | 0.003566 |
| W8 down and input projections in first and last four layers | 11 | 0.003048 |

No isolated toggle solved the problem. The lighter passing variant retains W6 down for layers 4 through 19. It adds about 7.34 MB of logical weight reads per B1 decode step relative to packed W6g64 (FP16 scales) versus W8g128 (FP32 scales). In [six alternating pairs](results/paired29_stage29_w5_k512_dn_fp12_vs_p0_dn4.json) the combined cap and accuracy changes cost 0.84% at context 512 and 0.69% at 4096. The old build missed the B1 accuracy target. B1 was used for selection, so its score is not independent evidence of generalization.

[Six groups](results/p0/gate.json) must each reach tie-aware top-1 of at least 98.4% and mean KL at most 0.005, with B1 strictly above 98.5%. Development includes prefill and decode. Stress groups count decode only. The four B32 seeds draw windows from the same local token corpus. The Part 1 change below is independent of the custom backbone.

## Standalone GDN decode

The old kernel already uses float4 state reads and writes, four value tiles per head, fused normalization, decay and beta. The [first sweep](results/p0/bandwidth.json) rejected a universal change because eight-column warp slices slowed small batches. The retained implementation keeps four CTAs per head and uses warp-local reductions only at B >= 64. Each lane processes four columns across eight key rows. The original reduction order is preserved. Compiler reports for the smaller and larger batch paths show 65 vs 56 registers, 1584 vs 1064 shared bytes, and no spills.

[Final dispatch audit](results/p0/dispatch.json) uses two warmups and 31 alternating pairs at each of 13 sizes, restoring the same state and touching 32 MiB before each CUDA event interval. Both versions are compared to the reference for output and updated state, with independent reference batches of at most 32 to limit VRAM. State bandwidth is useful FP32 read and write bytes (2 MiB times batch) divided by elapsed time. Actual DRAM counters were unavailable.

| Batch | Old median ms | New median ms | New MAD ms | State GB/s | Wins |
|---|---:|---:|---:|---:|---:|
| 64 | 0.79667 | 0.78438 | 0.00410 | 171.1 | 31/31 |
| 512 | 6.31706 | 6.13171 | 0.01229 | 175.1 | 31/31 |

Run experiments/gate31.py my_submission OUTPUT.json, experiments/test_cap31.py and experiments/audit31.py from ada-lab with the project Python and PYTHONPATH set to that directory. To repeat the B1 sweep, pass experiments/b1_ablate31.py the path to my_submission extracted from commit d57d80d. No L4 result or competition points are inferred.

Both full local shared-weight evaluations passed all 58 cases. The [backbone candidate](results/p0/full.json) measured 6.0691× and the final integrated run measured 5.8828×. B1 baseline timing moved from 17.78 to 15.75 ms while the candidate moved from 3.81 to 3.80 ms. B32 remained at 7.52 ms. A stable 6× is unconfirmed.
