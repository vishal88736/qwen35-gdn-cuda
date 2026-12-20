"""The backbone interface: a complete Qwen3.5-0.8B implementation, as used by the end-to-end evaluation.

A backbone is any class with this interface:

    class Backbone:
        def __init__(self, weights: dict, dims): ...
            # weights: {name: bf16 CUDA tensor} from gdnbench.weights.load_weights (your own copy: re-layout as you like)
            # dims:    gdnbench.config.Dims (layer types, sizes)
        def prefill(self, input_ids, max_len) -> logits:
            # input_ids: [B, T] int64 on the GPU (all sequences in a batch have the same length T)
            # starts a NEW batch (forget any previous one); max_len = T + the number of decode steps that will follow
            # returns the next-token logits for the last position: [B, vocab], any float dtype
        def decode(self, input_ids) -> logits:
            # input_ids: [B] int64, one new token per sequence of the current batch; returns [B, vocab] logits

The evaluation calls prefill once per batch and then decode up to (max_len - T) times. A submission's solution.py
may define a class named `Backbone`; if it doesn't, the end-to-end evaluation uses SlotBackbone below, i.e. the
organizers' pipeline with the submission's kernels in the five slots.
"""
from .model import Qwen35


class SlotBackbone:
    """The organizers' pipeline (gdnbench/model.py) behind the backbone interface, with the given slot kernels.
    With the baseline slots this is the base model (correctness) and the baseline backbone (speed)."""

    def __init__(self, weights: dict, dims, slots):
        self.model = Qwen35(weights, dims)
        self.slots = slots
        self.cache = None

    def prefill(self, input_ids, max_len):
        self.cache = None                           # free the previous batch's cache before allocating a new one
        self.cache = self.model.new_cache(input_ids.shape[0], max_len)
        return self.model.forward(input_ids, self.cache, self.slots)[:, -1]

    def decode(self, input_ids):
        return self.model.forward(input_ids[:, None], self.cache, self.slots)[:, -1]
