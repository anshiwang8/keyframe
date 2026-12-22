"""Does showing the detector a crop find people that the shrunk full frame misses?

Same model, same 288x512 input, sampled frames of the UAV123 people clips. The crop is
centred on the label from `--lag` frames earlier, like a prediction that is slightly out of
date, so this measures detection alone, not a working tracker (scripts/follow_uav123.py does
that). A person counts as found when a detection overlaps the label with IoU >= 0.5.

    $env:PYTHONPATH='.'
    python scripts/follow_zoom_check.py --part dev --weights .../yolo11m-seg_288x512_int8_npu.onnx
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab.follow import FollowConfig, Follower, _iou, color_signature
from keyframe_lab.ort_seg import OrtSegmenter
from keyframe_lab.uav123 import clips, split

GRID = {
    "full": None,
    **{f"f{f:g}_m{m}": (f, m) for f in (0.15, 0.25, 0.4) for m in (96, 144, 216, 288)},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/UAV123")
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="npu")
    p.add_argument("--cache-dir")
    p.add_argument("--part", choices=("dev", "test"), default="dev")
    p.add_argument("--every", type=int, default=30, help="use one frame in this many")
    p.add_argument("--lag", type=int, default=3)
    p.add_argument("--only", nargs="*", help="settings to run (default: all)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(4)
    seg = OrtSegmenter(a.weights, a.device, threads=4, cache_dir=a.cache_dir)
    grid = {k: v for k, v in GRID.items() if not a.only or k in a.only}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    chosen = split(clips(a.root))[a.part == "test"]
    with a.out.open("w") as out:
        for clip in chosen:
            gt = clip.boxes()
            for t in range(a.lag, len(clip), a.every):
                if np.isnan(gt[t]).any() or np.isnan(gt[t - a.lag]).any():
                    continue
                frame = cv2.imread(str(clip.path(t)))
                row = dict(clip=clip.name, t=t, h=round(gt[t][3] - gt[t][1], 1), found={})
                for name, spec in grid.items():
                    region = None
                    if spec:
                        f = Follower(seg, FollowConfig(person_frac=spec[0], min_crop=spec[1]))
                        f.shape, f.miss = frame.shape[:2], 0
                        f.box = tuple(gt[t - a.lag])
                        region = f._region()
                    dets = seg.instances(frame, region, 0.10)
                    ious = [_iou(d.box, gt[t]) for d in dets]
                    k = int(np.argmax(ious)) if ious else -1
                    hit = k >= 0 and ious[k] >= 0.5
                    row["found"][name] = round(dets[k].score, 3) if hit else 0
                    if name == "f0.25_m144" and hit:  # colors: the target, then everyone else
                        sig = color_signature(frame, dets[k].mask, dets[k].origin)
                        if sig is not None:
                            row["sig"] = np.round(sig, 4).tolist()
                        others = [
                            color_signature(frame, d.mask, d.origin)
                            for d, i in zip(dets, ious)
                            if i < 0.1 and d.score > 0.3
                        ]
                        row["others"] = [np.round(o, 4).tolist() for o in others if o is not None]
                out.write(json.dumps(row) + "\n")
            print(clip.name, flush=True)


if __name__ == "__main__":
    main()
