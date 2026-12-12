"""Compare resetting one live pipeline with constructing a new pipeline for each clip.

Run from the root of the revision to test, with the same caches for both revisions.
    python scripts/check_flow_order.py data/DAVIS --out runs/order.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.cwd()))

from keyframe_lab.cache import MaskCache  # noqa: E402
from keyframe_lab.davis import jpeg_dir  # noqa: E402
from keyframe_lab.eff import EffChained, EffPipeline  # noqa: E402
from keyframe_lab.models import SegResult  # noqa: E402
from keyframe_lab.video import load_frames  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("davis_root", type=Path)
    p.add_argument("--run-root", type=Path, default=Path("runs/davis"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(4)
    with Path("docs/stage2/sequences.csv").open() as f:
        seqs = [r["seq"] for r in csv.DictReader(f) if r["kept"] == "True"]

    def new_pipeline():
        # Both pipelines read the exact same detector output at index t.
        cfg = EffChained(3, snap=1e-3, snap_r=8, snap_key=True)
        return EffPipeline(lambda frame: SegResult(masks[t], 0), cfg)

    reused = new_pipeline()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seq", "frames", "changed_frames", "changed_pixels"])
        for s in seqs:
            masks = MaskCache.load(a.run_root / s / "yolo11m-seg_288x512_int8_npu@npu.npz").masks
            frames = load_frames(str(jpeg_dir(a.davis_root, s)))
            reused.reset()
            fresh = new_pipeline()
            changed = []
            for t, frame in enumerate(frames):
                a_mask, b_mask = reused.step(frame)[0], fresh.step(frame)[0]
                changed.append(np.count_nonzero(a_mask != b_mask))
            writer.writerow([s, len(frames), np.count_nonzero(changed), sum(changed)])


if __name__ == "__main__":
    main()
