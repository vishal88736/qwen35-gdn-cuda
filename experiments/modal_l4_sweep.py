"""Single-session Modal NVIDIA L4 unified sweep (does not modify modal_eval.py or my_submission/)."""
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent  # ada-lab
MODEL_ID = "Qwen/Qwen3.5-0.8B"
CANDS = [
    "stage29_w4_dn_fp12",
    "stage29_w5_k512_dn_fp12",
    "stage29_w5_k512_dn_fp12_bt16",
    "stage28_w4_dn_fp10",
]

HANDOUT_IGNORE = [
    ".build", ".build/**", "**/.build", "**/.build/**",
    ".venv", ".venv/**", "**/.venv", "**/.venv/**",
    ".git", ".git/**", "**/.git", "**/.git/**",
    "__pycache__", "__pycache__/**", "**/__pycache__", "**/__pycache__/**",
    "score*.json", "**/score*.json",
    "l4_probe*.json", "**/l4_probe*.json",
    "experiments/results", "experiments/results/**",
]
CAND_IGNORE = [".build", ".build/**", "__pycache__", "__pycache__/**", "*.so", "*.json"]

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/models/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(HERE), "/root/handout", ignore=HANDOUT_IGNORE)
)
for _c in CANDS:
    image = image.add_local_dir(str(HERE / "experiments/.build" / _c), f"/root/candidates/{_c}", ignore=CAND_IGNORE)

app = modal.App("gdn-l4-unified-sweep", image=image)
weights = modal.Volume.from_name("qwen35-weights", create_if_missing=True)


def _ensure_model_cached() -> str:
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(MODEL_ID, local_files_only=True)
        print(f"[modal] model already cached at: {path}", flush=True)
        return path
    except Exception as exc:
        print(f"[modal] downloading {MODEL_ID} ({type(exc).__name__})...", flush=True)
        path = snapshot_download(MODEL_ID)
        weights.commit()
        return path


@app.function(gpu="L4", volumes={"/models": weights}, timeout=2400)
def run_sweep() -> str:
    model_path = _ensure_model_cached()
    env = os.environ.copy()
    env["GDN_MODEL_PATH"] = model_path
    env["PYTHONPATH"] = "/root/handout"
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(["python", "experiments/l4_sweep_runner.py"], cwd="/root/handout", env=env, check=True)
    return Path("/tmp/l4_unified_sweep.json").read_text(encoding="utf-8")


@app.local_entrypoint()
def main() -> None:
    payload = run_sweep.remote()
    out_path = HERE / "experiments/results/l4_unified_sweep.json"
    out_path.write_text(payload, encoding="utf-8")
    print(f"Saved unified L4 sweep report to: {out_path}", flush=True)
