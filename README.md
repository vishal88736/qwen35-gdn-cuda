# Qwen3.5-0.8B inference with CUDA and Triton

[Video walkthrough (2:39)](https://github.com/vishal88736/qwen35-gdn-cuda/releases/tag/project-demo) · [Technical report](docs/Qwen-GDN-Research.pdf) · [Submission](my_submission/) · [One-page guides](my_submission/docs/) · [Validation data](docs/validation.json)

**Stage 37 · `s37_base`** measured **9.81×** in the original NVIDIA L40S evaluation and **8.98×** on an independent repeat. Both passed all 58 kernel cases and matched 98.83% of development positions. The original run also passed seven accuracy groups. NVIDIA L4 performance and peak memory remain unverified.

## Run the evaluation

### 1. Check the machine

Use Linux, Python 3.10 or newer, Git, a CUDA-capable NVIDIA driver and a CUDA toolkit with `nvcc` and a compatible C++ host compiler. The kernels target Ada (SM 8.9). The recorded L40S run used PyTorch 2.14.0+cu130, CUDA 13.0 and Triton 3.8.0. Other hardware and software combinations may give different results.

```bash
nvidia-smi
nvcc --version
python3 --version
```

### 2. Clone and install

Run the following in Bash. Keep the same shell open and stay at the repository root.

```bash
git clone https://github.com/vishal88736/qwen35-gdn-cuda.git
cd qwen35-gdn-cuda
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python - <<'PY'
import torch, triton
assert torch.cuda.is_available(), "CUDA is unavailable to PyTorch"
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "Triton", triton.__version__)
PY
```

If the CUDA check fails, install a CUDA-enabled PyTorch build compatible with the driver. If the toolkit is outside your PATH, set `GDN_NVCC` to the absolute path of its `nvcc` executable.

### 3. Download the model once

```bash
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.5-0.8B'))"
```

The evaluator reads the local Hugging Face cache offline. If you already have the weights outside that cache, skip the download and set `export GDN_MODEL_PATH=/absolute/path/to/snapshot` to the directory containing `config.json` and the safetensors files.

### 4. Check the kernels

```bash
python evaluate.py my_submission --kernels-only --quick --out /tmp/qwen-kernels.json
```

The first invocation compiles CUDA sources into `my_submission/.build/` and loads the model. Allow extra time. To isolate one operation, add `--slots gdn_decode` to this command.

### 5. Run the full benchmark

```bash
python evaluate.py my_submission --out score.json
```

This runs all five operations and the complete model using the default [development set](data/dev_test_set.json). For a shorter timing run, add `--quick`. If you run out of VRAM, `--share-weights` reduces memory use for development. The reported benchmark used neither option.

### 6. Check correctness before comparing speed

```bash
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("score.json").read_text())
assert len(r["kernels"]) == 5 and all(k["provided"] and k["passed"] for k in r["kernels"].values()), "Kernel check failed"
e = r["e2e"]
c = e["correctness"]
print("Device", r["gpu"], "Accuracy", c)
assert e.get("error") is None and c["passed"] and c["finite"], "Model check failed"
for row in e["timing"]:
    print(row["scenario"], row["submission_ms"], row["unit"])
print("Geometric mean speedup", e["speedup"])
PY
```

The evaluator requires finite logits, at least 98% tie-aware top-1 agreement and mean KL divergence at most 0.01. The separate seven-group stress evaluation used 98.4% and 0.005 per group. Its recorded results are in [validation.json](docs/validation.json). The default command runs the development set only. To use another compatible input file, add `--test-set /path/to/test.json`.

## Architecture

```mermaid
flowchart TD
    P["Prompt prefill"] --> G["3 Gated DeltaNet layers"]
    G --> A["1 causal attention layer"]
    A -->|Repeat for six groups total| G
    A -->|After group six| N["Final RMSNorm"]
    G --> S["Recurrent state and convolution history"]
    A --> K["INT8 key and value cache"]
    S --> D["Next token · CUDA Graph replay"]
    K --> D
    D --> G
    N --> H["Score all 248,320 rows and refine candidates in BF16"]
```

Every layer includes a feed-forward network and residual connections. The main prefill projections use row scales at 1,024 or more token rows. Single-sequence decode uses six-bit input and down projections only in layers 8–15 (zero-based). Batches below 32 keep FP16 state. Larger batches merge pending changes into FP12 checkpoints every 32 steps.

| Batch | Prefill vocabulary head | Decode vocabulary head |
|---|---|---|
| 1 | W5 | W4 |
| 2 | W5 | W5 |
| 3–31 | W8 | W8 |
| 32+ | W4 | W4 |

W4 and W5 paths rescore up to 512 candidates. The table follows the active branches in [backbone.py](my_submission/backbone.py). Its opening comment predates these rules. The measured source files are preserved byte for byte.

## Original L40S evaluation

| Workload | Reference | Stage 37 | Speedup |
|---|---:|---:|---:|
| Prefill 1 × 4,096 | 227.446 ms | 24.826 ms | 9.17× |
| Prefill 8 × 512 | 172.751 ms | 20.131 ms | 8.59× |
| Decode batch 1, context 512 | 18.713 ms | 1.274 ms | 14.69× |
| Decode batch 32, context 256 | 20.462 ms | 2.557 ms | 8.00× |

Prefill times cover the prompt batch and decode times cover one step. The evaluator takes the median of paired ratios for each workload. On 1,712 development positions, 1,692 matched the reference under the tie-aware rule (98.83%). Mean KL was 0.002053.

## Independent L40S repeat and memory profile

The repeat measured 8.98× across the same four development scenarios. For batch-one decode, submission time moved from 1.274 to 1.269 ms while reference time fell from 18.713 to 16.026 ms. Both evaluations recorded 20 mismatches in 1,712 positions and mean KL of 0.002053.

We also profiled each competition shape in a fresh process on the L40S. Each peak includes initialization, the reference weights and the submission’s private copy, warmup and five measured trials. PyTorch reserved memory includes allocated memory. The counters exclude CUDA driver and other non-PyTorch allocations.

| Operation | Batch × context | Peak allocated (GiB) | Peak reserved (GiB) | Median (ms) |
|---|---:|---:|---:|---:|
| Prefill | 1 × 4,096 | 4.47 | 4.72 | 24.169 |
| Prefill | 8 × 512 | 4.47 | 4.69 | 19.554 |
| Prefill | 8 × 4,096 | 5.31 | 6.12 | 192.084 |
| Decode, 32 steps | 1 × 4,096 | 4.47 | 4.72 | 42.150 |
| Decode, 32 steps | 64 × 1,024 | 6.26 | 7.21 | 123.432 |

The decode interval excludes prefill. Its memory measurement includes prefill. These standalone trials are separate from the original interleaved timings on page 5 of the report. [Full repeat and memory samples](docs/stage37_memory.json)

<details>
<summary>Verify the measured source files without a GPU</summary>

From the repository root, run this with Python 3.

```bash
python3 - <<'PY'
from pathlib import Path
import hashlib, json
src = Path("my_submission")
expected = json.loads(Path("docs/validation.json").read_text())["source_sha256"]
actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir() if p.suffix in (".cu", ".py")}
assert actual == expected, "Source differs from the measured build"
print(len(actual), "files match the Stage 37 manifest")
PY
```

</details>

## Repository map

- [my_submission/solution.py](my_submission/solution.py) exposes the five operators and the complete backbone. Keep the submission folder together.
- [my_submission/docs/](my_submission/docs/) contains one PDF for each operator and one for the backbone.
- [evaluate.py](evaluate.py), [gdnbench/](gdnbench/) and [data/](data/) provide the evaluation harness and sample inputs.
- [docs/](docs/) contains the six-page technical report and the matching results.
