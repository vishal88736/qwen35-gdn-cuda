"""Single bounded Modal L40S session for Stage 39 ablation (gpu=L40S, timeout=1200s, retries=0).

Reads variant specs and source hashes dynamically from
experiments/.build/s39_cloud/manifest.json (built by experiments/build_s39_cloud.py
from exact Stage 38 baseline s38_base / Stage 37 combined).

ONE remote call total, retries=0, timeout=1200s. Reuses proven Stage 38 image.
Uploads only clean sources and necessary handout inputs (zero .git/secrets/cache/binaries/weights).
"""
import json
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent  # ada-lab
BUILD_ROOT = HERE / "experiments" / ".build" / "s39_cloud"
MANIFEST_PATH = BUILD_ROOT / "manifest.json"
MODEL_ID = "Qwen/Qwen3.5-0.8B"

CAND_IGNORE = [
    ".build", ".build/**",
    "__pycache__", "__pycache__/**",
    "*.so", "*.json", "*.pt", "*.log", "*.pdf",
    "docs", "docs/**",
    ".env*", "*.pem", "*.key", "*.toml",
]

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"})
)

if modal.is_local():
    assert MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}; run experiments/build_s39_cloud.py first"
    MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ALL_CANDS = ["s39_base", "s39_pre", "s39_gate", "s39_state", "s39_comb"]
    PAIRS = [
        ["s39_base", "s39_pre"],
        ["s39_base", "s39_gate"],
        ["s39_base", "s39_state"],
        ["s39_base", "s39_comb"],
    ]
    assert set(ALL_CANDS) == set(MANIFEST["variants"].keys()), (
        f"Manifest variants {sorted(MANIFEST['variants'].keys())} != expected {sorted(ALL_CANDS)}"
    )
    SPECS = {nm: MANIFEST["variants"][nm]["spec"] for nm in ALL_CANDS}

    assert len(ALL_CANDS) == 5, f"Expected 5 candidates total, got {ALL_CANDS}"
    assert ALL_CANDS[0] == "s39_base", f"Base candidate must be s39_base, got {ALL_CANDS[0]}"

    image = (
        image
        .add_local_file(str(HERE / "evaluate.py"), "/root/handout/evaluate.py")
        .add_local_dir(str(HERE / "gdnbench"), "/root/handout/gdnbench", ignore=["__pycache__", "__pycache__/**"])
        .add_local_dir(str(HERE / "data"), "/root/handout/data")
        .add_local_file(str(HERE / "experiments/heldout32.json"), "/root/handout/experiments/heldout32.json")
        .add_local_file(str(HERE / "experiments/l40s_s39_runner.py"), "/root/handout/experiments/l40s_s39_runner.py")
    )
    for _c in ALL_CANDS:
        image = image.add_local_dir(
            str(BUILD_ROOT / _c),
            f"/root/candidates/{_c}",
            ignore=CAND_IGNORE,
        )
else:
    MANIFEST = {}
    ALL_CANDS = []
    PAIRS = []
    SPECS = {}

app = modal.App("gdn-stage39-l40s-once", image=image)


@app.function(gpu="L40S", timeout=1200, retries=0)
def run_once(cands_json: str, pairs_json: str, specs_json: str, manifest_json: str) -> str:
    from huggingface_hub import snapshot_download
    print("[modal-l40s-s39] downloading model snapshot...", flush=True)
    model_path = snapshot_download(MODEL_ID)
    env = os.environ.copy()
    env["GDN_MODEL_PATH"] = model_path
    env["PYTHONPATH"] = "/root/handout"
    env["PYTHONUNBUFFERED"] = "1"
    env["S39_CANDS"] = cands_json
    env["S39_PAIRS"] = pairs_json
    env["S39_SPECS"] = specs_json
    env["S39_MANIFEST"] = manifest_json
    rc = None
    err = None
    try:
        rc = subprocess.call(["python", "experiments/l40s_s39_runner.py"], cwd="/root/handout", env=env)
    except Exception as ex:
        err = repr(ex)
    out_file = Path("/tmp/l40s_stage39.json")
    prog_file = Path("/tmp/l40s_stage39_progress.log")
    prog_text = prog_file.read_text(encoding="utf-8") if prog_file.exists() else ""
    if out_file.exists():
        data = json.loads(out_file.read_text(encoding="utf-8"))
        data["runner_returncode"] = rc
        if err is not None:
            data["wrapper_error"] = err
        if prog_text and "progress" not in data:
            data["progress"] = prog_text.splitlines()
        return json.dumps(data, indent=2, default=str)
    return json.dumps({
        "fatal_returncode": rc,
        "wrapper_error": err,
        "progress_text": prog_text,
        "error": "runner did not emit /tmp/l40s_stage39.json",
    }, indent=2)


@app.local_entrypoint()
def main() -> None:
    payload = run_once.remote(
        json.dumps(ALL_CANDS),
        json.dumps(PAIRS),
        json.dumps(SPECS),
        json.dumps(MANIFEST),
    )
    out_dir = HERE / "experiments/results/stage39_l40s"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "l40s_stage39.json"
    out_path.write_text(payload, encoding="utf-8")
    try:
        data = json.loads(payload)
        prog_lines = data.get("progress") or []
        if not prog_lines and data.get("progress_text"):
            prog_lines = data["progress_text"].splitlines()
        if prog_lines:
            (out_dir / "runner_progress.log").write_text("\n".join(prog_lines) + "\n", encoding="utf-8")
    except Exception:
        pass
    print(f"Saved L40S Stage 39 report to: {out_path}", flush=True)
