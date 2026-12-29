"""Single bounded Modal L40S session for Stage 34 (gpu=L40S, timeout<=1200s, retries=0).

Compares preserved Stage 33 (s33_fla16_e8_fp16, 9.3294862934x) against 3 NEW Stage 34
candidates inside ONE L40S session with official full private-weight evaluate.py,
7-group accuracy gates, paired interleaved 5 scored + 2 dev shapes, and L40S microbenches.
Preserves partial results even on exception. Zero .git/cache/binaries/weights/secrets uploaded.
"""
import json
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent  # ada-lab
MODEL_ID = "Qwen/Qwen3.5-0.8B"
S33_REF = "s33_fla16_e8_fp16"
S34_CANDS = ["s34_g128_nt_ns", "s34_i8r_nt_ns_n1024", "s34_i8r_e8_ns_n1024"]
ALL_CANDS = [S33_REF] + S34_CANDS
PAIRS = [
    [S33_REF, "s34_g128_nt_ns"],
    [S33_REF, "s34_i8r_nt_ns_n1024"],
    [S33_REF, "s34_i8r_e8_ns_n1024"],
    ["s34_g128_nt_ns", "s34_i8r_nt_ns_n1024"],
]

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
    .add_local_file(str(HERE / "experiments/l40s_s34_runner.py"), "/root/handout/experiments/l40s_s34_runner.py")
)
for _c in ALL_CANDS:
    image = image.add_local_dir(str(HERE / "experiments/.build/s32" / _c), f"/root/candidates/{_c}", ignore=CAND_IGNORE)

app = modal.App("gdn-stage34-l40s-once", image=image)


@app.function(gpu="L40S", timeout=1200, retries=0)
def run_once(cands_json: str, pairs_json: str) -> str:
    from huggingface_hub import snapshot_download
    print("[modal-l40s-s34] downloading model snapshot...", flush=True)
    model_path = snapshot_download(MODEL_ID)
    env = os.environ.copy()
    env["GDN_MODEL_PATH"] = model_path
    env["PYTHONPATH"] = "/root/handout"
    env["PYTHONUNBUFFERED"] = "1"
    env["S34_CANDS"] = cands_json
    env["S34_PAIRS"] = pairs_json
    rc = subprocess.call(["python", "experiments/l40s_s34_runner.py"], cwd="/root/handout", env=env)
    out_file = Path("/tmp/l40s_stage34.json")
    if out_file.exists():
        data = json.loads(out_file.read_text(encoding="utf-8"))
        data["runner_returncode"] = rc
        return json.dumps(data, indent=2, default=str)
    return json.dumps({"fatal_returncode": rc, "error": "runner did not emit /tmp/l40s_stage34.json"})


@app.local_entrypoint()
def main() -> None:
    payload = run_once.remote(json.dumps(ALL_CANDS), json.dumps(PAIRS))
    out_path = HERE / "experiments/results/stage34/l40s_stage34.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    print(f"Saved L40S Stage 34 report to: {out_path}", flush=True)
