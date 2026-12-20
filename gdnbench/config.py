"""Model location and dimensions (read from the checkpoint's config.json)."""
import json
import os
from dataclasses import dataclass

MODEL_ID = "Qwen/Qwen3.5-0.8B"


def model_path() -> str:
    """Local snapshot of the checkpoint. Set GDN_MODEL_PATH to override; otherwise the HF cache is used (offline)."""
    p = os.environ.get("GDN_MODEL_PATH")
    if p:
        return p
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_ID, local_files_only=True)


@dataclass(frozen=True)
class Dims:
    hidden: int
    n_layers: int
    layer_types: tuple
    vocab: int
    intermediate: int
    eps: float
    n_heads: int          # full-attention query heads
    n_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    lin_heads: int        # Gated DeltaNet heads (key heads == value heads for this model)
    lin_dk: int
    lin_dv: int
    conv_k: int

    @property
    def conv_dim(self) -> int:
        return 2 * self.lin_heads * self.lin_dk + self.lin_heads * self.lin_dv

    @property
    def gdn_layers(self):
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def attn_layers(self):
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]


def load_dims(path: str | None = None) -> Dims:
    cfg = json.load(open(os.path.join(path or model_path(), "config.json")))
    t = cfg.get("text_config", cfg)
    rope = t["rope_parameters"]
    assert t["linear_num_key_heads"] == t["linear_num_value_heads"], "this harness assumes Hk == Hv"
    return Dims(
        hidden=t["hidden_size"], n_layers=t["num_hidden_layers"], layer_types=tuple(t["layer_types"]),
        vocab=t["vocab_size"], intermediate=t["intermediate_size"], eps=t["rms_norm_eps"],
        n_heads=t["num_attention_heads"], n_kv_heads=t["num_key_value_heads"], head_dim=t["head_dim"],
        rotary_dim=int(t["head_dim"] * rope.get("partial_rotary_factor", 1.0)), rope_theta=float(rope["rope_theta"]),
        lin_heads=t["linear_num_value_heads"], lin_dk=t["linear_key_head_dim"], lin_dv=t["linear_value_head_dim"],
        conv_k=t["linear_conv_kernel_dim"],
    )
