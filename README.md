# Qwen3.5-0.8B on a single GPU

[**Read the research paper (PDF)**](docs/Qwen-GDN-Research.pdf) · [Submission source](my_submission/) · [Kernel results](experiments/STAGE38_L40S.md) · [Full-model results](experiments/STAGE37_L40S.md) · [Run the evaluator](#run-the-evaluator)

We optimized the [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) text model for the IICPC Gated DeltaNet Kernel Challenge using CUDA C++, Triton and PyTorch. We kept all 24 layers and returned scores for every vocabulary entry.

On an **NVIDIA L40S**, one 4,096-token prompt took **24.83 ms** in our fastest recorded development build and **227.45 ms** in the PyTorch reference. The geometric mean across four development workloads was **9.8092×**. The competition GPU is a **24 GB NVIDIA L4**. Its speed, memory headroom and hidden-set results remain unverified.

> **Which code produced that result?** The measured build is `s37_base`, a copy of `s35_gemm128`. [Rebuild it below](#reproduce-the-research-build). The [submission folder](my_submission/) contains the earlier Stage 31 checkpoint. Its [score.json](my_submission/score.json) and one-page PDFs are historical. The 5.47× figure in those files belongs to Stage 14 on an RTX 4050.

## Architecture

The model reads the prompt once, then processes one new token per sequence at each decode step. Three Gated DeltaNet layers update compact memories. The fourth layer looks back at individual tokens through full attention. Every layer includes a residual connection and a feed-forward network (MLP).

```mermaid
flowchart TD
    A["Prompt or new token"] --> B["Embedding • 1,024 values"]
    subgraph Group["Repeat this group six times"]
      direction TB
      C["Three GDN layers in sequence<br/>Convolution → state update → gate → MLP"]
      D["One full-attention layer<br/>Causal attention → gate → MLP"]
      C --> D
    end
    B --> C
    C <--> E["Fixed memory per GDN layer<br/>Four samples and a 128 × 128 state per head"]
    D <--> F["Growing memory per attention layer<br/>INT8 key and value cache"]
    D --> G["After all 24 layers<br/>Normalize and score 248,320 tokens"]
    G --> H["Rescore selected rows with BF16 weights<br/>Return the complete logit vector"]
    classDef gdn fill:#DCF2EB,color:#124B43,stroke:#398879
    classDef att fill:#E5EDF8,color:#173752,stroke:#6189B4
    class C,E gdn
    class D,F att
```

**Prefill** prepares chunks in parallel, then carries the recurrent state forward in order. **Decode** reuses those states and the attention cache. The standalone GDN kernels keep FP32 state. The backbone uses FP16 at smaller batches and a 12-bit checkpoint with 32 pending updates at larger batches.

## Source map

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

## Results and limitations

| L40S development workload | Reference | s37_base | Speedup |
|---|---:|---:|---:|
| Prefill 1 × 4,096 | 227.446 ms | 24.826 ms | 9.1742× |
| Prefill 8 × 512 | 172.751 ms | 20.131 ms | 8.5868× |
| Decode batch 1, context 512 | 18.713 ms | 1.274 ms | 14.6944× |
| Decode batch 32, context 256 | 20.462 ms | 2.557 ms | 7.9981× |

Prefill times cover the batch. Decode times cover one step. The evaluator reports the median of paired ratios for each workload, which may differ from dividing the displayed medians. [Raw Stage 37 JSON](experiments/results/stage37_l40s/l40s_stage37.json) contains the timings and checks.

- **Accuracy.** The research build passed 58 kernel checks and seven internal groups. It matched 1,692 of 1,712 development predictions under tie-aware scoring (98.83%, mean KL 0.002053). The [Stage 31 checkpoint missed three stricter stress groups on L40S](experiments/STAGE32_REPORT.md).
- **Kernel scheduling.** The [Stage 38 study](experiments/STAGE38_L40S.md) includes all ten kernel shapes. The standalone prefill change cut median time from 2.0408 to 1.4469 ms at 64 × 512. Long-prompt backbone prefill uses a separate fused path.
- **Competition timing.** [Stage 37](experiments/STAGE37_L40S.md) also compares all five competition workloads, timing 32 consecutive decode steps after untimed prefill. Development repetitions differ from the official three-round protocol. Points depend on the fastest correct submission per workload.

## Run the evaluator

Use Linux with an NVIDIA GPU, CUDA-enabled PyTorch, Triton and a CUDA toolkit with `nvcc`. The L40S study used Python 3.12, PyTorch 2.14.0 and CUDA 13.0. Run these commands from the repository root on your own GPU. The model download requires network access.

```bash
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B')"
python evaluate.py my_submission --kernels-only --quick --out /tmp/qwen-kernels.json
python evaluate.py my_submission --out /tmp/qwen-submission.json
```

For an existing local snapshot, set `GDN_MODEL_PATH` to its directory instead of downloading. Set `GDN_NVCC` if the compiler is outside your PATH. An explicit output path preserves the archived score file.

## Reproduce the research build

In a fresh checkout, the two builders below generate isolated source folders in `experiments/.build/`. The last command runs the development evaluator on the research snapshot. It does not start a Modal job.

```bash
python experiments/build_s35_cloud.py
python experiments/build_s37_cloud.py
python evaluate.py experiments/.build/s37_cloud/s37_base --out /tmp/qwen-s37-base.json
```

The [Stage 35 builder](experiments/build_s35_cloud.py) starts from the [tracked Stage 34 candidate](experiments/stage34_candidate/). The [Stage 37 builder](experiments/build_s37_cloud.py) copies the tile-only variant into `s37_base`. Use the [Stage 37 runner](experiments/l40s_s37_runner.py) to inspect how we measured the additional stress groups and paired workloads. These checks go beyond the standard evaluator.

## Research trail

| Question | Evidence |
|---|---|
| Which operations move the most data? | [Profiling and rejected variants](experiments/REPORT.md) |
| Where did rounding change predictions? | [Precision and bytes](experiments/KL_AND_BYTES.md), [prefill state and MLP probes](experiments/PREFILL_SEED_AND_MLP.md) |
| Which changes survived stricter checks? | [Stage 31](experiments/STAGE31_REPORT.md), [Stage 33](experiments/STAGE33_REPORT.md), [Stage 34](experiments/STAGE34_REPORT.md), [Stage 35](experiments/STAGE35_L40S.md) |
| What did later experiments change? | [Attention](experiments/STAGE37_L40S.md), [GDN scheduling](experiments/STAGE38_L40S.md), [batch-64 gate fusion](experiments/STAGE39_L40S.md) |

The challenge supplied the evaluator, reference operations and CUDA loader. The project implements the custom CUDA and Triton kernels, quantization paths, scheduling and experiment harnesses. [Page 2 of the paper](docs/Qwen-GDN-Research.pdf) links the research sources to the decisions they informed and describes AI assistance.
