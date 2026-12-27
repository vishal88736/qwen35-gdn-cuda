"""Single bounded Modal L40S session for Stage 32 (gpu=L40S, timeout<=1200s, retries=0).

Uploads only handout code/data, Stage 32 runner/heldout inputs, and candidate sources.
Excludes .git, .venv, compiled libs, caches, reference tensors, logs, docs, and results.
"""
import json
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent  # ada-lab
MODEL_ID = "Qwen/Qwen3.5-0.8B"
CANDS = json.loads(os.environ.get("S32_CANDS", '["base", "s32_cand_e8_nt", "s32_cand_nt"]'))
PAIRS = json.loads(os.environ.get("S32_PAIRS", '[["base", "s32_cand_e8_nt"], ["base", "s32_cand_nt"]]'))

CAND_IGNORE = [
    ".build", ".build/**",
    "__pycache__", "__pycache__/**",
    "*.so", "*.json", "*.pt", "*.log", "*.pdf",
    "docs", "docs/**",
]

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_file(str(HERE / "evaluate.py"), "/root/handout/evaluate.py")
    .add_local_dir(str(HERE / "gdnbench"), "/root/handout/gdnbench", ignore=["__pycache__", "__pycache__/**"])
    .add_local_dir(str(HERE / "data"), "/root/handout/data")
    .add_local_file(str(HERE / "experiments/heldout32.json"), "/root/handout/experiments/heldout32.json")
    .add_local_file(str(HERE / "experiments/l40s_s32_runner.py"), "/root/handout/experiments/l40s_s32_runner.py")
)
for _c in CANDS:
    image = image.add_local_dir(str(HERE / "experiments/.build/s32" / _c), f"/root/candidates/{_c}", ignore=CAND_IGNORE)

app = modal.App("gdn-stage32-l40s-once", image=image)


@app.function(gpu="L40S", timeout=1200, retries=0)
def run_once(cands_json: str, pairs_json: str) -> str:
    from huggingface_hub import snapshot_download
    print("[modal-l40s] downloading model snapshot...", flush=True)
    model_path = snapshot_download(MODEL_ID)
    env = os.environ.copy()
    env["GDN_MODEL_PATH"] = model_path
    env["PYTHONPATH"] = "/root/handout"
    env["PYTHONUNBUFFERED"] = "1"
    env["S32_CANDS"] = cands_json
    env["S32_PAIRS"] = pairs_json
    subprocess.run(["python", "experiments/l40s_s32_runner.py"], cwd="/root/handout", env=env, check=True)
    return Path("/tmp/l40s_stage32.json").read_text(encoding="utf-8")


@app.local_entrypoint()
def main() -> None:
    cands_json = json.dumps(CANDS)
    pairs_json = json.dumps(PAIRS)
    payload = run_once.remote(cands_json, pairs_json)
    out_path = HERE / "experiments/results/stage32/l40s_stage32.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    print(f"Saved L40S Stage 32 report to: {out_path}", flush=True)
