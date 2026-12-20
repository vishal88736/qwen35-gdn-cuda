"""The five kernel slots, and how a submission's solution.py is loaded."""
import importlib.util
import os
import sys
from dataclasses import dataclass, field

SLOT_NAMES = ("conv1d_prefill", "conv1d_decode", "gdn_prefill", "gdn_decode", "gated_rmsnorm")


@dataclass
class Slots:
    """One implementation per slot. `origin` records where each came from ("baseline" or "submission")."""
    conv1d_prefill: object
    conv1d_decode: object
    gdn_prefill: object
    gdn_decode: object
    gated_rmsnorm: object
    origin: dict = field(default_factory=dict)


@dataclass
class Submission:
    slots: Slots            # the five kernels (baseline where the submission doesn't provide one)
    provided: list          # names of the kernels the submission provides
    backbone: object        # the submission's Backbone class, or None (then the end-to-end part uses SlotBackbone)


def _from_module(module, origin: str) -> Slots:
    return Slots(**{name: getattr(module, name) for name in SLOT_NAMES}, origin={n: origin for n in SLOT_NAMES})


def baseline_slots() -> Slots:
    """The baseline: gdnbench/reference.py, the direct implementation of the paper (also the correctness reference)."""
    from . import reference
    return _from_module(reference, "baseline")


def load_submission(path: str) -> Submission:
    """Import <path>/solution.py. It must define all five kernel functions (a kernel you don't optimize simply calls
    the baseline, as in submission_template/). A class named `Backbone`, if present, is used for the end-to-end part."""
    path = os.path.abspath(path)
    solution = os.path.join(path, "solution.py") if os.path.isdir(path) else path
    if not os.path.exists(solution):
        raise FileNotFoundError(f"no solution.py at {path}")
    sys.path.insert(0, os.path.dirname(solution))           # so solution.py can import files next to it
    spec = importlib.util.spec_from_file_location("submission_solution", solution)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    missing = [name for name in SLOT_NAMES if not callable(getattr(module, name, None))]
    if missing:
        raise ValueError(f"{solution} must define all five kernel functions; missing: {', '.join(missing)}. "
                         f"Keep the template's version (which calls the baseline) for kernels you don't optimize.")
    slots, provided = baseline_slots(), []
    for name in SLOT_NAMES:
        setattr(slots, name, getattr(module, name))
        slots.origin[name] = "submission"
        provided.append(name)
    return Submission(slots=slots, provided=provided, backbone=getattr(module, "Backbone", None))
