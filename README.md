# Qwen3.5-0.8B · Gated DeltaNet

[**Submission**](my_submission/) · [**Research paper**](docs/Qwen-GDN-Research.pdf) · [**Six one-page descriptions**](my_submission/docs/)

We use CUDA and Triton to process a prompt in chunks and generate one token at a time. The model keeps all 24 layers and returns all 248,320 vocabulary scores.

## Architecture

```mermaid
flowchart LR
    A["Input tokens"] --> B
    subgraph layers["Repeat six times"]
        B["3 Gated DeltaNet layers<br/>Update the running state"] --> C["1 full attention layer<br/>Read cached keys and values"]
    end
    C --> D["Score the vocabulary"] --> E["Refine likely tokens<br/>with BF16 weights"]
    style B fill:#dcf2eb,stroke:#398879,color:#124b43
    style C fill:#e5edf8,stroke:#6189b4,color:#173752
```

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

## Run the evaluator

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

The target is the 24 GB NVIDIA L4. Performance and peak memory on that GPU still need validation.

[Development archive](https://github.com/vishal88736/qwen35-gdn-cuda/tree/97cd3162e9e2be2aacb17ca235086b733dbf396d) includes the original handout, experiments, profiling tools and historical results.
