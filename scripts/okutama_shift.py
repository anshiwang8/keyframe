"""By how many frames do the labels of an Okutama-Action video run ahead of its pictures?

At 24 moments of a video YOLO11m looks for people in overlapping 1280x720 tiles. For every possible
shift, the labels are compared with what it found; the shift with the best mean overlap over all
moments wins. One whole number per video comes out (keyframe_lab/okutama.SHIFT), nothing else about
the detections is used.

    $env:PYTHONPATH='.'
    .venv-npu\\Scripts\\python.exe scripts/okutama_shift.py train test --out runs/okutama_shift.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab import okutama

WEIGHTS = "weights/yolo11m-seg_288x512_int8_npu_lean.onnx"
RANGE = range(-12, 61)
TILES = [(x, y, x + 1280, y + 720) for y in (0, 480, 960, 1440) for x in (0, 640, 1280, 1920, 2560)]


def overlap(boxes, found):
    """Mean over `boxes` of the best IoU with any of `found`."""
    a, b = np.array(boxes)[:, None], np.array(found)[None]
    wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = wh.prod(-1)
    area = lambda v: (v[..., 2:] - v[..., :2]).prod(-1)  # noqa: E731
    return (inter / (area(a) + area(b) - inter)).max(1).mean()


def measure(seg, part, video, moments=24):
    n = okutama.length(part, video)
    at: dict[int, list] = {}
    for boxes in okutama.read_labels(part, video).values():
        for t, box in boxes.items():
            at.setdefault(t, []).append(box)
    want = set(np.linspace(n * 0.03, n * 0.97, moments).astype(int).tolist())
    score, seen = np.zeros(len(RANGE)), np.zeros(len(RANGE))
    for t, frame in okutama.frames(part, video):
        if t not in want:
            continue
        found = [i.box for tile in TILES for i in seg.instances(frame, tile, 0.4)]
        for k, shift in enumerate(RANGE):
            if found and at.get(t + shift):
                score[k] += overlap(at[t + shift], found)
                seen[k] += 1
    mean = np.where(seen >= 0.6 * max(seen.max(), 1), score / np.maximum(seen, 1), 0)
    best = int(mean.argmax())
    return dict(
        shift=RANGE[best],
        overlap=round(float(mean[best]), 3),
        unshifted=round(float(mean[list(RANGE).index(0)]), 3),
        moments=int(seen[best]),
    )


def main():
    from keyframe_lab.ort_seg import OrtSegmenter

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("parts", nargs="+", choices=("train", "test"))
    p.add_argument("--only", nargs="*", help="these videos")
    p.add_argument(
        "--weights", default=WEIGHTS, help="another detector should find the same shifts"
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(2)
    seg = OrtSegmenter(a.weights, "npu", threads=2)
    out = {}
    for part in a.parts:
        for video in okutama.videos(part):
            if not a.only or video in a.only:
                out[video] = measure(seg, part, video)
                print(video, out[video], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
