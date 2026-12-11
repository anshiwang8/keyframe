"""Cache heavy + tiny person masks for every DAVIS sequence in a folder.

    python scripts/cache_davis.py data/DAVIS --threads 4

Writes runs/davis/<seq>/<model>.npz. Skips sequences already cached, so it can be resumed.
"""

import argparse
from pathlib import Path

import torch

from keyframe_lab.cache import build_cache, cache_path
from keyframe_lab.models import TARGETS, YoloPersonSegmenter

p = argparse.ArgumentParser()
p.add_argument("davis_root")
p.add_argument("--out", default="runs/davis")
p.add_argument("--weights", nargs="+", default=["weights/yolo11x-seg.pt", "weights/yolo11n-seg.pt"])
p.add_argument("--seqs", nargs="*", help="default: every sequence under JPEGImages/480p")
p.add_argument("--imgsz", type=int, nargs="+", default=[640], help="one cache per (weights, imgsz)")
p.add_argument("--threads", type=int, default=4)
p.add_argument("--target", default="person", choices=sorted(TARGETS))
a = p.parse_args()

torch.set_num_threads(a.threads)
jpeg = Path(a.davis_root) / "JPEGImages" / "480p"
seqs = a.seqs or sorted(d.name for d in jpeg.iterdir() if d.is_dir())
for w, sz in [(w, sz) for w in a.weights for sz in a.imgsz]:
    seg = YoloPersonSegmenter(w, imgsz=sz, target=a.target)
    for s in seqs:
        out = Path(a.out) / s
        if cache_path(out, seg.name).exists():
            continue
        build_cache(seg, str(jpeg / s), out, log_every=0)
        print(seg.name, s, "done", flush=True)
