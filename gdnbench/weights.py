"""Load the text-model weights of Qwen3.5-0.8B from its .safetensors file."""
import os

import torch
from safetensors import safe_open

from .config import model_path

PREFIX = "model.language_model."       # the checkpoint also holds a vision encoder and an MTP head; both are unused


def load_weights(path: str | None = None, device="cuda", dtype=torch.bfloat16) -> dict:
    """Returns {name: tensor} for every text-model weight, with the prefix removed, e.g.
    "embed_tokens.weight", "layers.0.linear_attn.in_proj_qkv.weight", "layers.3.self_attn.q_proj.weight".
    Every tensor is cast to `dtype`, exactly as transformers' from_pretrained(dtype=...) does (this includes A_log and
    the gated-norm weight, which are stored in fp32 in the checkpoint). The LM head is tied to embed_tokens."""
    path = path or model_path()
    weights = {}
    for fn in sorted(f for f in os.listdir(path) if f.endswith(".safetensors")):
        with safe_open(os.path.join(path, fn), "pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(PREFIX):
                    weights[key[len(PREFIX):]] = f.get_tensor(key).to(device=device, dtype=dtype)
    return weights
