"""gdnbench: a Qwen3.5-0.8B inference pipeline with five pluggable Gated DeltaNet kernel slots, the reference
(= baseline) kernels, and the benchmark harness. See CODEBASE.md for a tour."""
from .config import MODEL_ID, load_dims, model_path
from .slots import SLOT_NAMES, Slots, Submission, baseline_slots, load_submission
