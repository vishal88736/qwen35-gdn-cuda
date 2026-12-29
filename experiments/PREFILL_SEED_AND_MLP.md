# Prefill seeding, decode recurrence and low-bit MLP probes

Run on the local RTX 4050 using experiments/.build/compact21, the candidate that scored 5.6467×. The development gate allows at most 24 misses out of 1,712 and mean KL ≤ 0.00174. The stress gate allows at most 44 misses out of 3,072 and uses the same KL limit. All evaluations use the same full vocabulary and teacher-forced reference logits.

The compact candidate already uses BF16 activations in all decode cases used here (B ≤ 32). The previous BF16 decode-weight test retained the Hadamard rotation. The new unrotated BF16 test keeps compact prefill, uses original BF16 decode body weights, skips the input/SwiGLU rotations and reverses the rotation in GDN and attention outputs before the output projections. This introduces a BF16 rounding difference at that interface. The coarse head and rerank stay fixed. The difference between the two tests is a joint effect of the rotation, BF16 rounding and arithmetic ordering.

Reference prefill uses the repository's BF16 model and FP32 GDN recurrence. The seeded compact decoder receives its causal convolution history, recurrent state and K/V in compact layout, including the compact INT8 KV packing and FP16 SSM storage. The full prefill-seed trial returns reference logits for the first 75 development positions. The development decode columns below exclude those positions. The partial seed probes keep compact prefill logits and swap only the requested cached fields. Mixed cache states inherit per-layer approximation errors from the two different prefill passes. Their KL changes are sensitivity measurements.

The sequential GDN trial uses the reference recurrence with FP32 elementwise arithmetic and FP32 persistent state. It retains the compact causal convolution, gated output epilogue and projections. The two starting states are the compact prefill's FP16-rounded state upcast to FP32 and the same prefill's state written directly to FP32. These tests remove Win32 and change the recurrence reduction order. Baseline input/weights are held fixed.

The middle MLP numerical probe keeps prefill fixed and tests zero-based layers 8–15. W6 uses group-128, W4 group-64, and both use the existing H128 basis and weight-only scale fitting. Matrices were reconstructed to BF16 for these tests, which adds rounding and means memory traffic and speed must be measured with packed kernels. The optional packed B1 probe uses true split 4+2-bit storage and a CUDA GEMV with BF16 input and output. The kernel accumulates against unpacked integer codes and FP16 scales. Reference and candidate timings interleave 32 graph replay steps, using six measured pairs after two warmups.

For compact B1 there is a 0.624 ms difference between 4.061 ms measured and the 3.437 ms ideal one-read weight-stream estimate. It mixes bandwidth efficiency, overlap and work beyond weight reads. It is neither a separately measured cost nor a portable constant for the L4. The GPU timing evidence here is local.

## Precision toggles

| Probe | Dev KL | Dev misses | Dev decode KL | 96-step KL | 96-step misses | Gates |
|---|---:|---:|---:|---:|---:|---|
| original | 0.00171935 | 21 | 0.00170914 | 0.00164694 | 36 | Pass |
| reference prefill seed | 0.00139714 | 22 | 0.00146116 | 0.00140998 | 41 | Pass |
| fp32 recurrence from fp16 seed | 0.00168796 | 27 | 0.00167631 | 0.00164247 | 45 | Fail |
| fp32 recurrence from fp32 seed | 0.00168258 | 19 | 0.00167068 | 0.00162088 | 47 | Fail |
| bf16 decode unrotated weights and activations | 0.00129953 | 20 | 0.00127009 | 0.00118293 | 31 | Pass |
| reference seed ssm | 0.00152795 | 24 | 0.00150898 | 0.00150359 | 45 | Fail |
| reference seed conv | 0.00166467 | 24 | 0.00165195 | 0.00161459 | 43 | Pass |
| reference seed kv | 0.00161738 | 17 | 0.00160250 | 0.00156928 | 43 | Pass |
| reference seed ssm conv | 0.00151321 | 20 | 0.00149355 | 0.00148156 | 42 | Pass |

## Middle-layer compression

| Probe | Dev KL | Dev misses | Dev decode KL | 96-step KL | 96-step misses | Gates |
|---|---:|---:|---:|---:|---:|---|
| w6 middle gate up | 0.00201681 | 23 | 0.00202023 | 0.00210348 | 50 | Fail |
| w6 middle down | 0.00192662 | 22 | 0.00192591 | 0.00192719 | 48 | Fail |
| w6 middle both | 0.00227718 | 26 | 0.00229252 | 0.00237109 | 57 | Fail |
| w4 middle gate up | 0.00673036 | 58 | 0.00694974 | 0.00809326 | 120 | Fail |
| w4 middle down | 0.00504201 | 40 | 0.00518403 | 0.00572628 | 93 | Fail |
| w4 middle both | 0.01030839 | 75 | 0.01069169 | 0.01200498 | 155 | Fail |
| packed b1 w6 middle down | 0.00173170 | 20 | 0.00172205 | 0.00164694 | 36 | Pass |

## Interpretation

The reference prefill replay reduced development decode KL by 0.00024799 and stress KL by 0.00023696. Replacing only the GDN state and convolution history together recovered 0.00021559 on development decode and 0.00016538 on stress. Both sets passed. BF16-reference K/V packed into the existing INT8 cache also passed, recovering 0.00010665 and 0.00007765 respectively. This identifies prefill history as a meaningful source of drift, particularly the GDN histories, without identifying a specific prefill matrix or accumulator as the sole cause. The first mixed-cache attempt exceeded VRAM when both prefill models held their state on GPU. The completed run stages the reference cache in system RAM.

Moving the compact recurrence to FP32 recovered only 0.00003283 on development decode using the same starting state, or 0.00003846 when the compact prefill stored its starting state directly in FP32. Both configurations missed the stress top-1 gate. The unrotated BF16 decode recovered 0.00041982 overall on development and 0.00046401 on stress. Compared with the prior BF16 body-weight probe, the incremental KL recovery was 0.00002369 and 0.00004297 respectively.

Both W6 and W4 across all eight middle layers failed when enabled for all decode batches. The B1-only packed W6 down projection logically saves 7.799 MB of weights and scales per B1 step. It keeps the B32 path unchanged and passed both accuracy gates. No W4 kernel was timed.

## Packed W6 timing

Medians ± median absolute deviation for 32 B1 decode steps on RTX 4050. All 12 paired measurements favored W6.

| Context | W8 ms | W6 ms | Latency reduction |
|---|---:|---:|---:|
| 512 | 130.415 ± 0.188 | 129.513 ± 0.117 | 0.69% |
| 4096 | 135.071 ± 0.136 | 134.227 ± 0.065 | 0.62% |

The native kernel uses 37 registers per thread with zero compiler-reported shared and local bytes. Its BF16 logits agreed with the reconstructed weight dot product within BF16 rounding tolerances. The packed trial is isolated in the diagnostics. Its 0.00173170 development KL leaves 0.00000830 of margin. The B32 stress report matched the original. The suite did not measure a new full four-shape geomean.

Run from the lab root with the same local model and PYTHONPATH as the earlier diagnostics. kl23.py reproduces the full precision and numerical compression screen, the --seed-components flag runs the four partial-cache tests, and kl23_packed.py runs the native CUDA test and paired timings. These scripts use the existing compact21 build and the shared kl22.py reference collection. JSON includes all phase, batch and context rows.
