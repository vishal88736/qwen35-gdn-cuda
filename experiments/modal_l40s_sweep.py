"""Single-shot Modal L40S test (default unconstrained region, no volume pinning).

All outputs are written to experiments/results/l40s_unified_sweep.json and strictly
labeled L40S (never L4). Does not modify modal_eval.py or my_submission/.
"""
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
    .env({"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(HERE), "/root/handout", ignore=HANDOUT_IGNORE)
)
for _c in CANDS:
    image = image.add_local_dir(str(HERE / "experiments/.build" / _c), f"/root/candidates/{_c}", ignore=CAND_IGNORE)

app = modal.App("gdn-l40s-once", image=image)


@app.function(gpu="L40S", timeout=1800)
def run_l40s_sweep() -> str:
    from huggingface_hub import snapshot_download
    print("[modal-l40s] downloading model (no volume pinning, default region)...", flush=True)
    model_path = snapshot_download(MODEL_ID)
    env = os.environ.copy()
    env["GDN_MODEL_PATH"] = model_path
    env["PYTHONPATH"] = "/root/handout"
    env["PYTHONUNBUFFERED"] = "1"
    env["ALLOW_L40S"] = "1"
    subprocess.run(["python", "experiments/l4_sweep_runner.py"], cwd="/root/handout", env=env, check=True)
    return Path("/tmp/l4_unified_sweep.json").read_text(encoding="utf-8")


@app.local_entrypoint()
def main() -> None:
    payload = run_l40s_sweep.remote()
    out_path = HERE / "experiments/results/l40s_unified_sweep.json"
    out_path.write_text(payload, encoding="utf-8")
    print(f"Saved L40S sweep report to: {out_path}", flush=True)
