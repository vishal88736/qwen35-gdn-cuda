"""Every number the evaluation uses: benchmark shapes, correctness tolerances, kernel weights, end-to-end scenarios."""

# ---------------------------------------------------------------------------------------------------------------
# Kernel benchmarks (timed). Prefill shapes are (batch, seq_len); decode shapes are batch sizes; gated_rmsnorm
# shapes are row counts (rows = tokens x 16 heads).
BENCH_SHAPES = {
    "conv1d_prefill": [(1, 4096), (4, 2048), (1, 16384)],
    "conv1d_decode": [1, 32, 256],
    "gdn_prefill": [(1, 4096), (4, 2048), (1, 16384)],
    "gdn_decode": [1, 32, 256],
    "gated_rmsnorm": [16, 4096, 65536, 262144],
}

# Extra shapes that are only checked for correctness (tiny inputs, odd sizes, lengths that are not multiples of 64).
CHECK_SHAPES = {
    "conv1d_prefill": [(1, 1), (2, 3), (3, 37), (2, 1000)],
    "conv1d_decode": [3, 7],
    "gdn_prefill": [(1, 1), (2, 37), (1, 64), (3, 1000)],
    "gdn_decode": [3, 7],
    "gated_rmsnorm": [1, 7, 1000],
}

# ---------------------------------------------------------------------------------------------------------------
# Correctness tolerances, per output tensor of each kernel, compared with gdnbench/reference.py:
#     (max relative L2 error, max abs error / max |reference|)          (0.0, 0.0) means "must match exactly"
# Calibrated against an optimized bf16 implementation (a legitimate fast implementation), whose worst cases are
#   conv y 5.3e-5 / 1.6e-3, gdn_prefill o 4.6e-3 / 8.8e-3 and state 4.1e-3 / 6.1e-3,
#   gdn_decode o 2.4e-5 / 9.5e-4 and state 1.0e-7 / 2.4e-7, gated_rmsnorm 3.6e-5 / 1.2e-3.
# Room for a few bf16 roundings in the elementwise kernels, ~3x that error for the chunked delta rule, and a tight
# limit on the fp32 decode state (its error would otherwise build up over thousands of generated tokens).
TOLERANCES = {
    "conv1d_prefill": [(1e-2, 2e-2), (0.0, 0.0)],          # y, conv_state (a copy of inputs: exact)
    "conv1d_decode": [(1e-2, 2e-2), (0.0, 0.0)],           # y, updated conv_state (exact)
    "gdn_prefill": [(1.5e-2, 3e-2), (1.5e-2, 2.5e-2)],     # o, final state (fp32)
    "gdn_decode": [(1e-2, 2e-2), (1e-3, 2e-3)],            # o, updated state (fp32)
    "gated_rmsnorm": [(1e-2, 2e-2)],                       # y
}

# ---------------------------------------------------------------------------------------------------------------
# End-to-end (the backbone). Correctness is top-1 agreement with the base model (the organizers' pipeline with the
# reference kernels, bf16) on a test set of batches: each batch is a prompt [B, T] plus a continuation [B, D].
# The backbone prefills the prompt, then decodes the continuation token by token (teacher-forced: it is fed the true
# tokens); at every position the argmax of its logits must be a token the base model also ranks first (tie-aware:
# the base returns bf16 logits, and exact ties for first place are common; any tied token counts as a match).
# The final evaluation uses a large hidden test set in the same format; data/dev_test_set.json is for development.
DEV_TEST_SET = "dev_test_set.json"          # in data/
E2E_TOP1_MIN = 0.98                         # min fraction of positions whose top-1 token agrees with the base model
E2E_KL_MAX = 1e-2                           # sanity bound on mean KL(base || yours): logits must be real logits
# Calibration (development set, tie-aware): exact implementations agree on 99.1-100% of positions (two optimized
# bf16 kernel sets 99.1-99.2%, also 99.2% on a 43k-position set; the base model with an fp32 LM head 100%); the
# remaining misses are near-ties. The 98% threshold leaves the rest of the margin for approximations (quantization...).
# Strict top-1 would penalize fp32 logits for breaking bf16 ties (97.1% for that same correct backbone).
# A backbone that drops one layer agrees on 43%; fake one-hot logits fail the KL bound.
# Inputs a backbone must handle (the hidden test set and the timing scenarios stay inside these limits).
E2E_LIMITS = dict(max_batch=64, max_prompt=4096, max_decode_steps=256)

# End-to-end speed scenarios. Decode scenarios prefill the prompt (untimed), then time `steps` decode steps.
E2E_SCENARIOS = [
    dict(name="prefill_b1_t4096", kind="prefill", batch=1, prompt=4096),
    dict(name="prefill_b8_t512", kind="prefill", batch=8, prompt=512),
    dict(name="decode_b1_ctx512", kind="decode", batch=1, prompt=512, steps=32),
    dict(name="decode_b32_ctx256", kind="decode", batch=32, prompt=256, steps=32),
]
E2E_ROUNDS = 11         # prefill: rounds of back-to-back baseline/submission runs; decode: 11 // 3 rounds of paired steps
