"""Follow-up paired RTX 4050 timing:
1) Re-test 64x1024x32 with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (previous OOM was 32 MiB short).
2) Add 32x256x32 (both_resident) so DeltaLog flush_grid=256 vs 512 is directly exercised end-to-end
   inside the full model (step 31 flush fires on 32x256x32, whereas B=1 never runs Win32 flush).
3) Add 1x4096x0 / 8x512x0 clean 7-rep re-check for s34_ref vs s35_tile_tuned.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import json
import sys
import time
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "experiments"))
from gdnbench import load_dims
from gdnbench.weights import load_weights
from pair_s35 import pair_one

OUT_PATH = Path("experiments/results/stage35/pair_extra_4050.json")


def main():
    t0 = time.time()
    dims = load_dims()
    weights_cpu = {k: v.cpu() for k, v in load_weights().items()}
    torch.cuda.empty_cache()

    res = {"alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "pairs": {}}
    # 1) 32x256x32 exercises DeltaLog flush end-to-end (B=32, 32 steps -> flush fires at step 31)
    #    plus 64x1024x32 attempt with expandable_segments:True
    dl_shapes = [
        ("32x256x32", 32, 256, 32, 2, 7, True),
        ("64x1024x32", 64, 1024, 32, 1, 3, False),
    ]
    res["pairs"]["s34_ref_vs_s35_deltalog_g256"] = pair_one(
        "s34_ref", "s35_deltalog_g256", dl_shapes, weights_cpu, dims
    )

    # 2) Clean 7-rep re-check on tile-tuned active shapes (1x4096x0, 8x512x0) + 64x1024x32
    tile_shapes = [
        ("1x4096x0", 1, 4096, 0, 3, 7, True),
        ("8x512x0", 8, 512, 0, 3, 7, True),
        ("64x1024x32", 64, 1024, 32, 1, 3, False),
    ]
    res["pairs"]["s34_ref_vs_s35_tile_tuned"] = pair_one(
        "s34_ref", "s35_tile_tuned", tile_shapes, weights_cpu, dims
    )
    res["wall_seconds"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"[done] saved {OUT_PATH} in {res['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
