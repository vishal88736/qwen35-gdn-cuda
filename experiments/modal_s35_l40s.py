"""Single bounded Modal L40S session for Stage 35 2x2 ablation (gpu=L40S, timeout=1200s, retries=0).

Compares exact Stage 34 (s35_s34_base) against 3 ablation variants built from experiments/stage34_candidate:
  - s35_comb     : 128x128_w8_s3 for 1024<=M<=8192 + FP12 Win32 all18 flush cap 256
  - s35_gemm128  : 128x128_w8_s3 for 1024<=M<=8192 only
  - s35_fg256    : FP12 Win32 all18 flush cap 256 only

ONE remote call total, retries=0, timeout=1200s. Same image as Stage 34.
Uploads only clean sources and necessary handout inputs (zero .git/secrets/cache/binaries/weights).
"""
import json
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent  # ada-lab
MODEL_ID = "Qwen/Qwen3.5-0.8B"

SPECS = {
    "s35_s34_base": {"gemm128": False, "fg256": False},
    "s35_comb": {"gemm128": True, "fg256": True},
    "s35_gemm128": {"gemm128": True, "fg256": False},
    "s35_fg256": {"gemm128": False, "fg256": True},
}
ALL_CANDS = ["s35_s34_base", "s35_comb", "s35_gemm128", "s35_fg256"]
PAIRS = [
    ["s35_s34_base", "s35_comb"],
    ["s35_s34_base", "s35_gemm128"],
    ["s35_s34_base", "s35_fg256"],
    ["s35_fg256", "s35_comb"],
    ["s35_gemm128", "s35_comb"],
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
    .add_local_file(str(HERE / "experiments/l40s_s35_runner.py"), "/root/handout/experiments/l40s_s35_runner.py")
)
for _c in ALL_CANDS:
    image = image.add_local_dir(
        str(HERE / "experiments/.build/s35_cloud" / _c),
        f"/root/candidates/{_c}",
        ignore=CAND_IGNORE,
    )

app = modal.App("gdn-stage35-l40s-once", image=image)


@app.function(gpu="L40S", timeout=1200, retries=0)
def run_once(cands_json: str, pairs_json: str, specs_json: str) -> str:
    from huggingface_hub import snapshot_download
    print("[modal-l40s-s35] downloading model snapshot...", flush=True)
    model_path = snapshot_download(MODEL_ID)
    env = os.environ.copy()
    env["GDN_MODEL_PATH"] = model_path
    env["PYTHONPATH"] = "/root/handout"
    env["PYTHONUNBUFFERED"] = "1"
    env["S35_CANDS"] = cands_json
    env["S35_PAIRS"] = pairs_json
    env["S35_SPECS"] = specs_json
    rc = None
    err = None
    try:
        rc = subprocess.call(["python", "experiments/l40s_s35_runner.py"], cwd="/root/handout", env=env)
    except Exception as ex:
        err = repr(ex)
    out_file = Path("/tmp/l40s_stage35.json")
    if out_file.exists():
        data = json.loads(out_file.read_text(encoding="utf-8"))
        data["runner_returncode"] = rc
        if err is not None:
            data["wrapper_error"] = err
        return json.dumps(data, indent=2, default=str)
    return json.dumps({"fatal_returncode": rc, "wrapper_error": err, "error": "runner did not emit /tmp/l40s_stage35.json"})


@app.local_entrypoint()
def main() -> None:
    payload = run_once.remote(json.dumps(ALL_CANDS), json.dumps(PAIRS), json.dumps(SPECS))
    out_path = HERE / "experiments/results/stage35_l40s/l40s_stage35.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    print(f"Saved L40S Stage 35 report to: {out_path}", flush=True)
