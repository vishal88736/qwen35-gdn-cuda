"""Run GDN Kernel Challenge evaluations and L4 scoring probes on Modal NVIDIA L4.

Usage:
    modal run modal_eval.py --mode eval --args "my_submission --quick"
    modal run modal_eval.py --mode probe --args "my_submission"

Notes:
- Mirrors the scoring container: nvidia/cuda:13.0.2-devel-ubuntu24.04, Python 3.12,
  torch==2.14.0, safetensors, huggingface_hub, NVIDIA L4 (24 GB).
- Never uploads local .build/, .venv/, .git/, __pycache__, or score*.json files.
- Caches Qwen/Qwen3.5-0.8B once in the persistent Modal Volume `qwen35-weights`.
"""
import os
import shlex
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = "Qwen/Qwen3.5-0.8B"
REMOTE_HANDOUT = "/root/handout"

IGNORE_PATTERNS = [
    ".build",
    ".build/**",
    "**/.build",
    "**/.build/**",
    ".venv",
    ".venv/**",
    "**/.venv",
    "**/.venv/**",
    ".git",
    ".git/**",
    "**/.git",
    "**/.git/**",
    "__pycache__",
    "__pycache__/**",
    "**/__pycache__",
    "**/__pycache__/**",
    "score*.json",
    "**/score*.json",
    "l4_probe*.json",
    "**/l4_probe*.json",
]

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/models/hf"})
    .add_local_dir(HERE, REMOTE_HANDOUT, ignore=IGNORE_PATTERNS)
)

app = modal.App("gdn-l4-eval", image=image)
weights = modal.Volume.from_name("qwen35-weights", create_if_missing=True)


def _ensure_model_cached() -> str:
    """Fast-path if Qwen/Qwen3.5-0.8B is already in /models/hf; otherwise download and commit."""
    from huggingface_hub import snapshot_download

    try:
        path = snapshot_download(MODEL_ID, local_files_only=True)
        print(f"[modal] model already cached at: {path}", flush=True)
        return path
    except Exception as exc:
        print(f"[modal] model not cached locally ({type(exc).__name__}); downloading {MODEL_ID}...", flush=True)
        path = snapshot_download(MODEL_ID)
        weights.commit()
        print(f"[modal] downloaded and committed model at: {path}", flush=True)
        return path


def _print_env() -> None:
    for cmd in (
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        ["nvcc", "--version"],
        ["gcc", "--version"],
        ["python", "-c", "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cap', torch.cuda.get_device_capability(0))"],
    ):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
            first = out.splitlines()[0] if cmd[0] == "gcc" else out
            print(f"[env] {cmd[0]}: {first}", flush=True)
        except Exception as e:
            print(f"[env] {cmd[0]}: unavailable ({e})", flush=True)


def _run_cmd(cmd: list[str], model_path: str) -> None:
    env = os.environ.copy()
    env["GDN_MODEL_PATH"] = model_path
    env["PYTHONUNBUFFERED"] = "1"
    print(f"[modal] running: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=REMOTE_HANDOUT, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command exited with code {proc.returncode}: {' '.join(cmd)}")


@app.function(gpu="L4", volumes={"/models": weights}, timeout=3600)
def evaluate(args: str = "my_submission --quick") -> str:
    """Run evaluate.py in /root/handout and return /tmp/score.json text."""
    _print_env()
    model_path = _ensure_model_cached()
    tokens = shlex.split(args)
    if "--out" in tokens:
        raise ValueError("Do not pass --out in --args; modal_eval.py writes /tmp/score.json automatically.")
    cmd = ["python", "evaluate.py", *tokens, "--out", "/tmp/score.json"]
    _run_cmd(cmd, model_path)
    with open("/tmp/score.json", "r", encoding="utf-8") as f:
        return f.read()


@app.function(gpu="L4", volumes={"/models": weights}, timeout=3600)
def probe(submission: str = "my_submission") -> str:
    """Run l4_scoring_probe.py in /root/handout and return /tmp/l4_probe.json text."""
    _print_env()
    model_path = _ensure_model_cached()
    cmd = ["python", "l4_scoring_probe.py", submission, "--out", "/tmp/l4_probe.json"]
    _run_cmd(cmd, model_path)
    with open("/tmp/l4_probe.json", "r", encoding="utf-8") as f:
        return f.read()


@app.local_entrypoint()
def main(mode: str = "eval", args: str = "my_submission --quick") -> None:
    if mode == "eval":
        payload = evaluate.remote(args)
        out_path = os.path.join(HERE, "score_modal.json")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(payload)
        print(f"Saved Modal eval report to: {out_path}")
    elif mode == "probe":
        submission = "my_submission" if args == "my_submission --quick" else args
        payload = probe.remote(submission)
        out_path = os.path.join(HERE, "l4_probe_modal.json")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(payload)
        print(f"Saved Modal L4 probe report to: {out_path}")
    else:
        raise ValueError(f"Unsupported --mode {mode!r}; expected 'eval' or 'probe'.")
