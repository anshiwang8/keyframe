"""Run a model over a clip and cache masks + per-frame latency.

python scripts/cache_masks.py data/vtest.avi --weights weights/yolo11x-seg.pt   # pseudo GT
python scripts/cache_masks.py data/vtest.avi --weights weights/yolo11n-seg.pt   # tiny baseline
"""

import argparse
from pathlib import Path

import torch

from keyframe_lab.cache import build_cache
from keyframe_lab.models import YoloPersonSegmenter

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--weights", required=True)
p.add_argument("--out", default=None, help="run dir; default runs/<clip name>")
p.add_argument("--max-frames", type=int, default=None)
p.add_argument(
    "--long-side", type=int, default=None, help="downscale frames so the long side is this"
)
p.add_argument(
    "--threads", type=int, default=None, help="torch CPU threads (fix it so timings compare)"
)
a = p.parse_args()

if a.threads:
    torch.set_num_threads(a.threads)
out = Path(a.out or f"runs/{Path(a.video).stem}")
path = build_cache(YoloPersonSegmenter(a.weights), a.video, out, a.max_frames, a.long_side)
print("wrote", path)
