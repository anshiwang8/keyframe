"""Cache masks from ONNX Runtime models (e.g. INT8 exports from scripts/export_onnx.py) for
the lean sweep. Same layout as cache_davis.py: runs/davis/<seq>/<model>@<device>.npz.

    python scripts/cache_ort.py data/DAVIS weights/yolo11m-seg_384x640_int8.onnx --seqs ...
"""

import argparse
from pathlib import Path

from keyframe_lab.cache import build_cache, cache_path
from keyframe_lab.ort_seg import OrtSegmenter

p = argparse.ArgumentParser()
p.add_argument("davis_root")
p.add_argument("models", nargs="+")
p.add_argument("--out", default="runs/davis")
p.add_argument("--seqs", nargs="+", required=True)
p.add_argument("--device", default="cpu")
p.add_argument("--threads", type=int, default=4)
p.add_argument("--target", default="person", help="person, ball, ... (see models.TARGETS)")
a = p.parse_args()
jpeg = Path(a.davis_root) / "JPEGImages" / "480p"
for m in a.models:
    seg = OrtSegmenter(m, a.device, target=a.target, threads=a.threads)
    for s in a.seqs:
        if not cache_path(Path(a.out) / s, seg.name).exists():
            build_cache(seg, str(jpeg / s), Path(a.out) / s, log_every=0)
    print(seg.name, "done", flush=True)
