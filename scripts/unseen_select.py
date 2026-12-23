"""Which YouTube-VOS videos have their people labelled? The rule DAVIS clips went through.

A video is dropped when more than a quarter of the person pixels that YOLO11x finds lie outside
every labelled person: any correct segmentation would then score badly. YOLO11x takes part in no
comparison. Writes runs/ytvos/kept.json, {video: share of unlabelled person pixels}.

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/unseen_select.py dev
"""

import json
import sys
from pathlib import Path

import numpy as np

from keyframe_lab import ytvos
from keyframe_lab.masks import unpack

CACHE = Path("runs/ytvos")
KEPT = CACHE / "kept.json"


def reference(video):
    with np.load(CACHE / video / "yolo11x-seg.npz") as z:
        return dict(zip(z["index"].tolist(), unpack(z["masks"], int(z["width"]))))


def main():
    kept = json.loads(KEPT.read_text()) if KEPT.exists() else {}
    for part in sys.argv[1:]:
        names = ytvos.videos(part)
        share = {v: ytvos.unlabeled(reference(v), ytvos.load_labels(v)) for v in names}
        good = {v: round(s, 4) for v, s in share.items() if s <= ytvos.MAX_UNLABELED}
        kept |= good
        frames = sum(len(ytvos.frame_numbers(v)) for v in good)
        print(f"{part}: {len(good)} of {len(names)} videos kept, {frames} frames")
    KEPT.write_text(json.dumps(kept, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
