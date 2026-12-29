# Precision attribution on the RTX 4050

This compares the compact 5.6467× trial and the historical 6.3246× quick trial, which recorded 6.1689× in full evaluation. The diagnostic reproduces each original development KL. It scores 1,712 development positions with the organizer's tie-aware top-1 and FP64 KL and 3,072 decode positions in the local B32 ctx256 stress test. Each replacement is compared to the same teacher-forced BF16 reference. Component effects interact.

## Source and methods

- experiments/.build/compact21 uses a fitted W8 group-128 body, fitted W6 QKVZ/QKV for B1, W6 LM head at B1/B2, and 32-step FP16 state windows with BF16 activations at B32.
- ../scratch_stage18/shared_fp8 uses W6 gate/up plus W6 QKVZ/QKV at B1, row-wise INT8 QKVZ/QKV in prefill, W6 head at B1/B2, and INT8 activations plus scaled E4M3 state windows at B32.
- Both have FP16 recurrent state at B1, INT8 KV caches, Sage INT8 QK with FP8 PV on eligible prefill, and BF16 rescoring. The state experiment uses the original shared FP16 sibling. Reverting row-wise prefill uses q6_fp8.
- The full BF16 head probe reprojects the candidate's original final activations using the full embedding matrix. The coarse-only probe skips rescoring and retains the original coarse values. These are offline evaluations.
- The BF16 attention probe keeps the compact model's projections but uses BF16 causal prefill attention, BF16 KV state and BF16 GQA at decode. It uses the same rotary and normalization preparation. BF16 softmax output rounding and gate/rotation calculation can also differ. The Sage-only probe leaves the INT8 cache and decode attention in place.
- Decode weight restoration uses BF16 Hadamard-rotated weights with the candidate's existing decode activation/state paths. Prefill remains quantized in those rows. Scalar b/a weights remain BF16, with an existing BF16 matmul when bypassing fused QKVZ. The combined restoration replaces all quantized decode body projections on these test shapes.
- The layer index ranges below are zero-based. The measurements are marginal changes around the compact model with one family changed. These ranges do not rank individual matrices or establish the accuracy of compressing them.

## B1 logical weight bytes per decode step

All MB use 10^6 bytes. Count each matrix payload and scale once. Timing includes more than these weights. DRAM counters were unavailable in this run.

| Component | Compact MB | Historical MB |
|---|---:|---:|
| LM head, W6 with FP16 scales | 194.683 | 194.683 |
| 24 MLPs | 272.499 | 225.706 |
| GDN QKVZ and output | 154.534 | 154.534 |
| Full-attention QKV and output | 37.061 | 37.061 |
| BF16 b/a | 1.180 | 1.180 |
| **Total weight and scale bytes** | **659.956** | **613.163** |

Both B1 paths read and write 9 MiB of FP16 GDN state per step in the logical ledger. Initial ctx512 has about 3.15 MB of INT8 KV payload plus 0.10 MB of scales over six attention layers. Exact rescoring needs 2,048 logical BF16 weight bytes for each recomputed vocab row. Cache reuse, output writes, intermediate values, convolution history, tile rereads and runtime overhead change actual DRAM transactions.

The compact weight-only streaming estimate is 3.44 ms at 192 GB/s and 2.20 ms at 300 GB/s. The historical estimate is 3.19 and 2.04 ms. These estimates assume each weight and scale comes from DRAM once. At B32 both coarse heads are W8 (262.226 MB per pass with FP32 group scales). W4g64 with FP16 scales would require 135.086 MB for the whole head. The theoretical savings are 59.597 MB per B1 step and 127.140 MB per B32 head pass based on packed storage. Additional passes, unpacking, cache reuse and wider rescoring can change performance.

Vocabulary coverage remains 248,320 logits. BF16 rescoring restores only selected values, so candidate recall and distortion of the remaining probability mass both matter. The measured head-only reversions quantify the effect of the current approximation. They cannot predict W4 quality.

The proposed target ratios multiply to a 7.032× geometric mean. At an unchanged reference and 5.65× starting point, both decode workloads would need 1.535× if prefill stayed fixed. Improving just one workload would need 2.356× for that workload. The latest attribution runs measure correctness only. Historical timing, analysis and projected targets are separate.

## Measured accuracy

KL improvement is original minus variant. The two sets use different denominators. The W8 QKVZ/QKV comparison is B1 only and has no stress entry.
| Trial | Dev KL | Dev misses | Dev KL improvement | Stress KL | Stress misses |
|---|---:|---:|---:|---:|---:|
| Compact original | 0.00171935 | 21 | +0.00000000 | 0.00164694 | 36 |
| Compact exact head | 0.00157301 | 21 | +0.00014635 | 0.00158043 | 36 |
| Compact bf16 prefill attention | 0.00172549 | 21 | -0.00000614 | 0.00160819 | 47 |
| Compact coarse only | 0.00200389 | 27 | -0.00028453 | 0.00171370 | 50 |
| bf16 attention | 0.00157508 | 20 | +0.00014427 | 0.00154725 | 47 |
| bf16 decode mlp | 0.00152592 | 18 | +0.00019343 | 0.00144107 | 34 |
| bf16 decode gdn projection | 0.00154582 | 24 | +0.00017353 | 0.00147281 | 28 |
| bf16 decode attention projection | 0.00163010 | 21 | +0.00008925 | 0.00155995 | 35 |
| bf16 decode all decode weights | 0.00132322 | 16 | +0.00039613 | 0.00122590 | 27 |
| Historical original | 0.00239646 | 32 | +0.00000000 | 0.00362681 | 64 |
| Historical exact head | 0.00216443 | 32 | +0.00023203 | 0.00346025 | 64 |
| Historical bf16 prefill attention | 0.00240114 | 30 | -0.00000468 | 0.00372890 | 73 |
| Historical coarse only | 0.00265850 | 37 | -0.00026204 | 0.00379567 | 72 |
| Historical FP16 windows | 0.00213745 | 32 | +0.00025901 | 0.00209832 | 38 |
| Historical group-128 prefill | 0.00232044 | 28 | +0.00007602 | 0.00341345 | 64 |

| Compact decode weight replacement | Dev KL | Dev misses | Dev KL improvement | Stress KL | Stress misses |
|---|---:|---:|---:|---:|---:|
| mlp 0-7 | 0.00162501 | 20 | +0.00009434 | 0.00160393 | 41 |
| mlp 8-15 | 0.00168212 | 19 | +0.00003723 | 0.00159530 | 38 |
| mlp 16-23 | 0.00161096 | 24 | +0.00010839 | 0.00156365 | 44 |
| gdn projection 0-7 | 0.00161760 | 21 | +0.00010175 | 0.00154774 | 46 |
| gdn projection 8-15 | 0.00167630 | 18 | +0.00004305 | 0.00159376 | 43 |
| gdn projection 16-23 | 0.00165238 | 20 | +0.00006697 | 0.00160116 | 32 |

Using the existing W8 GDN and attention QKV paths at B1 changed KL from 0.00258192 to 0.00186002 on 152 development positions. Both runs missed two positions. The cost is 48.464 MB more logical reads per B1 step.

## Interpretation

FP8 window state accounts for the largest isolated loss in the historical long-run test. FP16 reduced mean KL by 0.00152849 there. The development KL of 0.00213745 still exceeded the limit. The historical B1 KL of 0.00455079 is unaffected by the B32 state change.

On the compact model, the full BF16 head restored 0.00014635 development KL with unchanged agreement. All decode body weights restored 0.00039613 with 16 development misses. This is about 23% of the starting KL and requires BF16 across the body. The measured single-family and eight-layer restorations support testing selective precision. They do not show that three to five small tensors recover half of the budget. BF16 attention produced lower mean KL but exceeded the stress mismatch cap of 44.

The middle MLP group has the smallest development KL change on restoring BF16. It is a candidate for an isolated compression trial. Recovery under upcasting alone does not rank the same weights under W4. The baseline for any such trial should retain FP16 windows and evaluate the full vocabulary on development and extended prompts.
