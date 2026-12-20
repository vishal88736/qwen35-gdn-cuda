# Codebase guide

This handout contains a complete Qwen3.5-0.8B inference pipeline, written in plain PyTorch. Its five Gated DeltaNet kernels can be swapped out (part 1), the whole model can be replaced by your own backbone (part 2), and it comes with the tools that check and time both. The problem statement (`GDN_Kernel_Challenge.pdf`) says *what* to build; this file explains *how the code works*.

```
handout/
├── GDN_Kernel_Challenge.pdf               the problem statement
├── CODEBASE.md                            this file
├── requirements.txt
├── evaluate.py                            check + time a submission (kernels and end-to-end)  ← main tool
├── profile_slots.py                       where the time goes inside the model
├── submission_template/solution.py        start here: the five kernel functions (+ an optional Backbone class)
├── examples/
│   ├── triton_conv_decode/                a Triton kernel for conv1d_decode
│   └── cuda_rmsnorm/                      a CUDA C++ kernel for gated_rmsnorm (via gdnbench.cuda)
├── data/
│   ├── dev_test_set.json                  development test set for the backbone's top-1 check
│   └── eval_tokens.json, eval_text.txt    the text it is cut from (token ids, and the source text)
└── gdnbench/
    ├── model.py         the organizers' Qwen3.5-0.8B pipeline; calls the five slots
    ├── backbone.py      the backbone interface, and SlotBackbone (the pipeline behind that interface)
    ├── weights.py       loads the checkpoint's text weights
    ├── reference.py     the five kernels as in the paper: the baseline AND the correctness reference
    ├── slots.py         the slot names; loads your solution.py (kernels and Backbone)
    ├── cuda.py          compile .cu files and call them from Python (ctypes)
    ├── kernel_bench.py  per-kernel correctness + timing
    ├── e2e_bench.py     backbone correctness (top-1 vs the base model) + end-to-end timing
    ├── timing.py        CUDA-event timing helpers (L2 flush, launch-overhead hiding, interleaving)
    ├── settings.py      every number used: shapes, tolerances, limits, scenarios
    └── config.py        model location and dimensions
```

You write code only in your submission directory. Everything else is fixed, and the organizers evaluate with their own copy.

## Quick start

```
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3.5-0.8B          # or: export GDN_MODEL_PATH=/path/to/local/copy
python evaluate.py --baseline                       # sanity check: every speedup ~1.0
cp -r submission_template my_submission
python evaluate.py my_submission --slots gated_rmsnorm --kernels-only --quick
python evaluate.py my_submission --e2e-only --quick
```

## 1. The model pipeline: `gdnbench/model.py`

`gdnbench.weights.load_weights()` reads the text weights of the checkpoint into a dict of CUDA tensors named as in the checkpoint (`embed_tokens.weight`, `layers.0.linear_attn.in_proj_qkv.weight`, ...). They are cast to bf16, exactly as `transformers` does with `from_pretrained(dtype=...)`. `Qwen35(weights, dims)` builds the model from that dict, and `Qwen35.from_pretrained()` does both steps. It groups the tensors into one dict per layer; a Gated DeltaNet layer's dict holds:

| key | shape | used by |
|---|---|---|
| `qkv`, `z`, `a`, `b` | projection weights | fixed code (`F.linear`) |
| `conv_w` | `[6144, 4]` bf16 | `conv1d_prefill` / `conv1d_decode` |
| `A_log`, `dt_bias` | `[16]` fp32 | `gdn_prefill` / `gdn_decode` |
| `norm_w` | `[128]` fp32 | `gated_rmsnorm` |
| `out` | projection weight | fixed code |

`model.forward(ids, cache, slots, all_logits=False)` runs the model:
- **Prefill:** the first call on a fresh cache processes a whole prompt `ids [B, T]`.
- **Decode:** every later call must pass exactly one token per sequence, `ids [B, 1]`.

It returns logits for the last position, or for all positions if `all_logits=True`. The `Cache` holds the state each layer type needs:
- per Gated DeltaNet layer: `conv[i]` `[B, C, K]` and `ssm[i]` `[B, H, D, D]` fp32;
- per attention layer: `k[i]` and `v[i]`.

The five slots are called in `Qwen35._gdn`, the whole of which is:

```python
qkv = F.linear(x, L["qkv"]); z = F.linear(x, L["z"]); b = F.linear(x, L["b"]); a = F.linear(x, L["a"])
if not decode:
    qkv, cache.conv[i] = slots.conv1d_prefill(qkv, L["conv_w"])
    o, cache.ssm[i]    = slots.gdn_prefill(qkv, a, b, L["A_log"], L["dt_bias"])
else:
    q1 = slots.conv1d_decode(qkv[:, 0], cache.conv[i], L["conv_w"])                    # updates cache.conv[i]
    o  = slots.gdn_decode(q1, a[:, 0], b[:, 0], L["A_log"], L["dt_bias"], cache.ssm[i])  # updates cache.ssm[i]
y = slots.gated_rmsnorm(o.reshape(-1, 128), z.reshape(-1, 128), L["norm_w"], eps)
return F.linear(y.reshape(B, T, -1), L["out"])
```

The real code also calls `.contiguous()` on every slot input, so your kernels always receive contiguous tensors. Everything else in this pipeline is plain PyTorch: the projections, the MLPs, the full-attention layers (SDPA), the norms, RoPE and the LM head. It runs eagerly, one PyTorch call at a time, without CUDA graphs. In part 2 you may replace all of it (section 4).

Running the model yourself:

```python
from gdnbench import load_submission
from gdnbench.model import Qwen35
m = Qwen35.from_pretrained()
sub = load_submission("my_submission")                          # sub.slots, sub.provided, sub.backbone
tokens, _ = m.generate(prompt_ids, n_new=32, slots=sub.slots)   # greedy decoding with your kernels
```

The pipeline was checked against the Hugging Face `transformers` implementation of Qwen3.5. In fp32 the maximum logit difference is 4e-5 and the greedy text is identical. In bf16 it is as close to fp32 as transformers' own bf16 model is.

## 2. The reference kernels: `gdnbench/reference.py`

These five functions are both the **baseline** you are timed against and the **reference** your outputs are compared with. They are a direct, unoptimized implementation of the paper, computed in fp32 (TF32 disabled) and cast back to bf16.

| function | how it is implemented |
|---|---|
| `conv1d_prefill` | Pads the time axis with K−1 zeros, sums 4 shifted copies times the weights, applies SiLU, and keeps the last K inputs as the state. |
| `conv1d_decode` | Shifts the state, appends x, then a dot product with the weights and SiLU. |
| `gdn_prefill` | `prepare()` splits qkv, l2-normalizes q and k, scales q, and computes g and β. `delta_rule_chunked()` is the paper's chunkwise algorithm. |
| `gdn_decode` | `prepare()`, then one step of the recurrence on the `[B, H, D, D]` state. |
| `gated_rmsnorm` | RMS-normalizes each row, multiplies by the weight and by silu(z). |

`delta_rule_sequential()` is the token-by-token recurrence: the easiest place to read the math, and a slow but exact cross-check. `delta_rule_chunked()` computes the same thing with chunks of 64 tokens. It works on the `[B, H, T, D]` layout, and the variable names follow the paper:

1. `gc`: the cumulative sum of g inside each chunk, i.e. the log of the decay from the start of the chunk.
2. `decay[i, j] = exp(gc_i − gc_j)` for j ≤ i; the upper triangle is masked.
3. `A = (β k) kᵀ ⊙ decay` is the strictly lower-triangular system of the WY / UT representation. `solve_triangular` with `I + A` gives:
   - `u`, the "new values" (from βv);
   - `w`, the decayed keys that read the old state (from βk·e^gc).
4. The loop over chunks: `vn = u − w S` is the part of the values the state doesn't already predict. Then `o = (q e^gc) S + (q kᵀ ⊙ decay) vn`, and the state update is `S = e^{gc_last} S + (k e^{gc_last − gc})ᵀ vn`.

Only the loop in step 4 is sequential over chunks; steps 1–3 are independent per chunk. Where the work goes, and therefore what to optimize, is up to you.

## 3. Submissions: `gdnbench/slots.py`

- `SLOT_NAMES` lists the five slots, and `baseline_slots()` returns the reference functions.
- `load_submission(dir)` imports `dir/solution.py` and returns a `Submission` with:
  - `slots`: your five kernel functions. All five are required, and loading fails with a clear error if one is missing. A kernel you don't optimize keeps the template's baseline call;
  - `provided`: the kernels you provide;
  - `backbone`: your `Backbone` class, if `solution.py` defines one, else `None`.
- The submission directory is put on `sys.path`, so `solution.py` can import helper modules that sit next to it.

## 4a. Writing kernels

### Triton

Write `@triton.jit` kernels directly in `solution.py` and launch them from the slot function. See `examples/triton_conv_decode/solution.py`: one program per block of channels, with the in-place state shift, accumulation in fp32, and SiLU.

### CUDA C++

Put your `.cu` files next to `solution.py` and load them with `gdnbench.cuda`:

```python
import ctypes, os, torch
from gdnbench.cuda import load_cuda, ptr, stream
lib = load_cuda([os.path.join(os.path.dirname(__file__), "my_kernels.cu")], name="mine")
lib.my_launch.restype = ctypes.c_int

def gated_rmsnorm(x, z, weight, eps):
    y = torch.empty_like(x)
    err = lib.my_launch(ptr(x), ptr(z), ptr(weight), ptr(y), ctypes.c_int(x.shape[0]), ctypes.c_float(eps), stream())
    if err:
        raise RuntimeError(f"CUDA error {err}")
    return y
```

How `load_cuda` works:
- It runs `nvcc -O3 -arch=sm_XX -shared` for the current GPU and caches the library in `.build/`. It rebuilds only when the sources or flags change.
- Exported functions must be `extern "C"`.
- Pass `ptr(tensor)` for data and `stream()` for torch's current stream, and launch your kernels on that stream.
- Pass `extra_flags=[...]` for things like `-lineinfo` or `--use_fast_math`. Fast math is allowed only if you still meet the tolerances.
- `examples/cuda_rmsnorm/` is a complete example.

This route works with any nvcc that supports your GPU. `torch.utils.cpp_extension` works too, but only if your nvcc matches the CUDA version your PyTorch was built with.

### Checklist

- Return **new** output tensors with exactly the specified shapes and dtypes. `conv_state` from prefill is `[B, C, K]` bf16, and the final `state` is fp32.
- Update the in-place states (`conv_state`, `state`) in place, and **don't** write to any other input.
- Handle any B and T, including T = 1, T < 4 for the convolution, and T not divisible by your block size.
- Don't synchronize with the host inside a slot (e.g. `.item()` or `torch.cuda.synchronize()`). It's legal, but it costs time.
- Don't change process-global state: PyTorch or CUDA flags, device limits, the allocator, background work on other streams, or other modules. See the problem statement's rules.

## 4b. Writing a backbone: `gdnbench/backbone.py`

A backbone is a class named `Backbone` in your `solution.py`, with three methods (contracts in the problem statement, section 4):

```python
class Backbone:
    def __init__(self, weights, dims):          # weights: your own copy of the bf16 tensors (from load_weights)
        ...
    def prefill(self, input_ids, max_len):      # [B, T] int64 -> next-token logits [B, vocab]; starts a new batch
        ...
    def decode(self, input_ids):                # [B] int64 -> logits [B, vocab]; one step for the current batch
        ...
```

`SlotBackbone` in `gdnbench/backbone.py` is the simplest correct backbone: the organizers' pipeline with a given set of kernels. With the baseline kernels it is the base model you are compared with, and the baseline backbone you are timed against. Without a `Backbone` class, your part 2 entry is `SlotBackbone` with your five kernels.

Useful starting points:
- **Subclass `SlotBackbone`** and replace pieces of `self.model` (a `Qwen35`), or copy `gdnbench/model.py` into your submission and change it freely.
- **Re-layout weights in `__init__`**, which isn't timed. For example, concatenate projections that read the same input, or pre-transpose for your kernels. The dict is your private copy.
- **Capture decode steps in CUDA graphs** (`torch.cuda.CUDAGraph`). Graphs need static shapes and addresses, so use preallocated caches (you know `max_len` at prefill) and capture once per batch size. The evaluation's warm-up runs before every timed scenario.
- **Go further:** fused per-layer kernels, or a persistent megakernel for the whole decode step.

Checking a backbone: `python evaluate.py my_submission --e2e-only --quick` runs the top-1 check on `data/dev_test_set.json`, then a quick timing. The final evaluation uses a much larger hidden test set in the same format, so make sure all your code paths are exercised: batch sizes 1–64, prompt lengths 1–4096, and up to 256 decode steps.

## 5. Evaluation: `evaluate.py`

```
python evaluate.py DIR [--slots a,b] [--kernels-only | --e2e-only] [--test-set FILE] [--share-weights] [--quick] [--out FILE]
python evaluate.py --baseline
```

`evaluate.py` runs these steps. The timing parts are the **development versions** of the two timing setups; the final GPU and timing methodology will be described in a separate document.

1. It loads your `solution.py`, the weights and the base model, and records the real inputs that three Gated DeltaNet layers receive while the model processes real text (prefill and decode).
2. **End-to-end** (`gdnbench/e2e_bench.py`):
   - Your backbone is your `Backbone` class, built from a private copy of the weights, or else `SlotBackbone` with your kernels. On GPUs with 8 GB or less, `--share-weights` gives your backbone the base model's tensors instead of a copy; your backbone must then not modify them in place.
   - Correctness: on every batch of the test set (default `data/dev_test_set.json`, or `--test-set FILE`), your backbone and the base model prefill the prompt, then decode the continuation, both fed the same true tokens. At every position the argmax of your logits must be a token the base model also ranks first; exact ties in the base model's bf16 logits all count as matches. `settings.E2E_TOP1_MIN` is the minimum agreement. The mean KL divergence must stay under the sanity bound `settings.E2E_KL_MAX`.
   - Speed: the 4 scenarios in `settings.E2E_SCENARIOS`, always measured in pairs:
     - Prefill: 11 rounds, each timing the baseline backbone and yours back to back.
     - Decode: both backbones prefill the same batch, then alternate single decode steps, each timed on its own.
     - The speedup is the median of the paired ratios. Pairing keeps CPU-speed fluctuations out of host-bound scenarios such as the baseline's batch-1 decode.
3. **Kernels** (`gdnbench/kernel_bench.py`), for each kernel you provide:
   - Correctness: outputs are compared with `reference.py` on the shapes in `settings.CHECK_SHAPES` and `settings.BENCH_SHAPES`, and on the recorded real inputs. For every output tensor it reports `rel_l2` = ‖Δ‖/‖ref‖ and `max_rel` = max|Δ| / max|ref|, against `settings.TOLERANCES`. Inputs must be unchanged afterwards, except the in-place state.
   - Timing (`gdnbench/timing.py`): for each benchmark shape, baseline and submission calls alternate on the same buffers. Before each call the L2 cache is flushed, and a ~1 ms GPU busy-wait hides host launch overhead, so the time is pure GPU time. The median is used.
   - Outputs are re-checked during timing. Afterwards, new data is written into the same buffers and the result must change accordingly.
   - Speedup = the geometric mean over shapes of baseline time / your time.
4. It prints a summary and writes `score.json`. That file holds, for every kernel, the correctness cases with their error metrics and the per-shape timings. It also holds the end-to-end results: top-1 agreement, KL and per-scenario timings.

`evaluate.py` reports your speedups. How they become points is described in a separate scoring document.

**Iterating quickly:** `--slots gdn_decode --kernels-only --quick` checks and times a single kernel in well under a minute. If a check fails, the failing case and its error metrics are printed, and the full details are in `score.json` under `kernels.<slot>.correctness`.

## 6. Profiling: `profile_slots.py`

`profile_slots.py` shows where the time goes in the **organizers' pipeline** (`SlotBackbone`) for each end-to-end scenario. It runs each scenario three ways:
- with the given kernels;
- with one slot at a time replaced by a stub that does no work;
- with all five replaced.

The differences give each slot's real cost inside the pipeline. The all-stubs run shows how much time remains outside the five kernels: the part a backbone of your own can attack.

```
python profile_slots.py                # baseline kernels
python profile_slots.py my_submission  # yours
```

## 7. Settings and configuration

- `gdnbench/settings.py` holds every shape, tolerance, limit and scenario. Read it, but don't change it for your submission, because the organizers' copy is used for scoring.
- `gdnbench/config.py` finds the model (`GDN_MODEL_PATH` or the Hugging Face cache) and reads its dimensions.
