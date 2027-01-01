# Qwen3.5-0.8B inference in CUDA and Triton

[**Research paper**](docs/Qwen-GDN-Research.pdf) · [**Submission**](my_submission/) · [**Six one-page guides**](my_submission/docs/) · [**Entry point**](my_submission/solution.py)

We built five standalone operators and a complete inference pipeline. Our main design choice was to process the prompt in parallel wherever possible, then reuse the resulting state when generating each token. The model keeps its original weights, all 24 layers and all 248,320 vocabulary scores.

## Our implementation

```mermaid
flowchart TB
    A["Read the prompt"] --> P["Prefill · 24 layers<br/>Chunked GDN scan and tiled attention<br/>Fused gate, up, SwiGLU and INT8 packing"]
    P --> G["GDN memory<br/>State + convolution history"]
    P --> K["Attention cache<br/>INT8 keys and values"]
    G --> D["Decode · replay 24 layers<br/>FP16 or FP12 state updates<br/>Split the cache and merge softmax results"]
    K --> D
    P -->|Last prompt position| F["Final normalization"]
    D -->|Each new position| F
    F --> H["W5 or W8 vocabulary projection<br/>Refine candidates in BF16"]
    H --> O["Return all 248,320 logits"]
    style G fill:#dcf2eb,stroke:#398879,color:#124b43
    style K fill:#e5edf8,stroke:#6189b4,color:#173752
```

The arrows show the saved data each path uses. The actual layer order is three GDN layers followed by one attention layer, repeated six times. Every layer includes a feed-forward network and residual connections. Both prefill and decode use the same final scoring step.

## Four decisions worth inspecting

| Problem | What we built | Evidence |
|---|---|---|
| Large intermediate tensors | [One Triton kernel](my_submission/quant_gemm.py#L145) combines gate and up projections, SwiGLU, a Hadamard rotation and activation packing. | [Data movement analysis](docs/Qwen-GDN-Research.pdf#page=1) |
| Different batch sizes need different reductions | [GDN decode](my_submission/gdn_decode.cu) switches to warp-local reductions at batch 64. | [13 batch sizes](https://github.com/vishal88736/qwen35-gdn-cuda/blob/97cd3162e9e2be2aacb17ca235086b733dbf396d/experiments/results/p0/dispatch.json) |
| Tied scores could exceed the rescore budget | [W5 rescoring](my_submission/w5_lm25.cu) limits the cutoff bin to the remaining slots. | [Eight tie and budget cases](https://github.com/vishal88736/qwen35-gdn-cuda/blob/97cd3162e9e2be2aacb17ca235086b733dbf396d/experiments/test_cap31.py) |
| Rounding can change the next token | [The backbone](my_submission/backbone.py) keeps W8 down projections in the first and last four layers, with W6 in the middle during single-sequence decode. | [Precision comparisons](https://github.com/vishal88736/qwen35-gdn-cuda/blob/97cd3162e9e2be2aacb17ca235086b733dbf396d/experiments/STAGE31_REPORT.md) |

**Validation status.** The [local evaluator](https://github.com/vishal88736/qwen35-gdn-cuda/blob/97cd3162e9e2be2aacb17ca235086b733dbf396d/experiments/results/p0/final.json) passed the standalone and full-model checks. A [separate held-out batch-one test](https://github.com/vishal88736/qwen35-gdn-cuda/blob/97cd3162e9e2be2aacb17ca235086b733dbf396d/experiments/results/stage32/base_gate.json) missed our top-1 target. The [follow-up experiments](https://github.com/vishal88736/qwen35-gdn-cuda/blob/97cd3162e9e2be2aacb17ca235086b733dbf396d/experiments/STAGE32_REPORT.md) isolate the effect of projection precision. Hidden-set accuracy, latency and peak memory on the L4 remain unverified.

## Review the submission

| Part | Implementation | Description |
|---|---|---|
| GDN prefill | [Chunk scan](my_submission/gdn_prefill.py) and [triangular solve](my_submission/solve_tril.cu) | [PDF](my_submission/docs/gdn_prefill.pdf) |
| GDN decode | [Recurrent update](my_submission/gdn_decode.cu) | [PDF](my_submission/docs/gdn_decode.pdf) |
| Gated RMSNorm | [Normalization and gate](my_submission/elem_conv_kernels.cu) | [PDF](my_submission/docs/gated_rmsnorm.pdf) |
| Conv1D prefill | [Prompt filtering](my_submission/elem_conv_kernels.cu) | [PDF](my_submission/docs/conv1d_prefill.pdf) |
| Conv1D decode | [History update](my_submission/elem_conv_kernels.cu) | [PDF](my_submission/docs/conv1d_decode.pdf) |
| Full model | [Backbone and CUDA Graphs](my_submission/backbone.py) | [PDF](my_submission/docs/backbone.pdf) |

The evaluator loads [solution.py](my_submission/solution.py). Keep the entire [my_submission](my_submission/) directory together, including the CUDA sources and PDFs.

<details>
<summary><strong>Run the evaluator</strong></summary>


Use Linux with CUDA-enabled PyTorch, Triton and `nvcc`. Run from the repository root. Both checks load the model. If you already have a local snapshot, set `GDN_MODEL_PATH` to its directory and skip the download.

```bash
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B')"
```

Run a quick check first, then the full evaluation.

```bash
python evaluate.py my_submission --kernels-only --quick --out /tmp/qwen-kernels.json
python evaluate.py my_submission --out /tmp/qwen-eval.json
```

In the full JSON report, check `passed` for all five entries under `kernels` and for `e2e.correctness`. The model must return finite logits, reach at least 98% tie-aware top-1 agreement and keep mean KL divergence at or below 0.01.

</details>

[Development archive](https://github.com/vishal88736/qwen35-gdn-cuda/tree/97cd3162e9e2be2aacb17ca235086b733dbf396d) includes the original handout, experiments, profiling tools and historical results.
