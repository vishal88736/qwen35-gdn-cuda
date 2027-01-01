# Qwen3.5-0.8B on NVIDIA L4

[**Read the five-page technical report**](docs/Qwen-GDN-Research.pdf) · [Submission code](my_submission/) · [Evaluator](evaluate.py)

We keep all 24 layers and return all 248,320 vocabulary scores. The CUDA and Triton kernels process prompts in chunks and reuse saved state when generating each new token.

## How it works

```mermaid
flowchart TD
    A["Prompt or new token"] --> B
    subgraph layers["Repeat 6 times"]
      B["3 Gated DeltaNet layers<br/>Update a running summary"] --> C["1 full-attention layer<br/>Look back at individual tokens"]
    end
    C --> D["Score all 248,320 tokens"]
    D --> E["Recheck likely choices at higher precision"]
    E --> F["Return next-token scores"]
    style B fill:#dcf2eb,stroke:#398879,color:#124b43
    style C fill:#e5edf8,stroke:#6189b4,color:#173752
```

- **Reading a prompt** — We prepare chunks in parallel, then pass the summary forward in order.
- **Generating a token** — We reuse saved state and replay GPU operations with CUDA Graphs.
- **Choosing a token** — We use fewer bits to read weights faster, then recheck likely choices using the original weights.

The submitted model uses a 5-bit vocabulary head for batches of one or two, with up to 512 rows rescored in BF16. Larger batches use an 8-bit head. The report explains these choices and the verification plan. **Peak memory and performance on the 24 GB L4 still need hardware validation.**

<details>
<summary><strong>Where is the code?</strong></summary>

| Component | Where to start |
|---|---|
| Challenge entry points and fallback paths | [solution.py](my_submission/solution.py) |
| GDN prefill and triangular solve | [gdn_prefill.py](my_submission/gdn_prefill.py), [solve_tril.cu](my_submission/solve_tril.cu) |
| Single-token GDN update | [gdn_decode.cu](my_submission/gdn_decode.cu) |
| Gated RMSNorm and both convolution kernels | [elem_conv_kernels.cu](my_submission/elem_conv_kernels.cu) |
| Model execution, buffers and graph replay | [backbone.py](my_submission/backbone.py), [backbone_kernels.cu](my_submission/backbone_kernels.cu) |
| Quantized projections, attention and fused GDN path | [quant_gemm.py](my_submission/quant_gemm.py), [sage_attn.py](my_submission/sage_attn.py), [gdn_fused_epilogue.py](my_submission/gdn_fused_epilogue.py) |
| Deferred state updates and vocabulary rescoring | [s0_fp10_win32.cu](my_submission/s0_fp10_win32.cu), [rerank25_fast.cu](my_submission/rerank25_fast.cu), [w5_lm25.cu](my_submission/w5_lm25.cu) |
| Reference and evaluation | [evaluate.py](evaluate.py), [gdnbench](gdnbench/), [development inputs](data/) |

</details>

<details>
<summary><strong>How do I run the submission?</strong></summary>

Use Linux with an NVIDIA GPU, CUDA-enabled PyTorch, Triton and a CUDA toolkit with `nvcc`. Run these commands from the repository root on your own GPU. The model download requires network access.

```bash
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B')"
python evaluate.py my_submission --kernels-only --quick --out /tmp/qwen-kernels.json
python evaluate.py my_submission --out /tmp/qwen-submission.json
```

For an existing local snapshot, set `GDN_MODEL_PATH` to its directory instead of downloading. Set `GDN_NVCC` if the compiler is outside your PATH.

</details>

[Development archive](experiments/) · Experimental variants are separate from the submitted code.
