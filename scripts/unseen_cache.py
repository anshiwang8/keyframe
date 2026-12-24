"""Detections for the YouTube-VOS people videos (keyframe_lab/ytvos.py) and, with `--part mots`,
for MOTS20 (keyframe_lab/mots.py). Labels are never read here.

$env:PYTHONPATH='.'
# every frame with the two compared detectors, on the NPU
..\\.venv-npu\\Scripts\\python.exe scripts/unseen_cache.py npu weights/yolo11m-seg_288x512_int8_npu_lean.onnx
# YOLO11x on the labelled frames only, to find videos whose people are not all labelled
python scripts/unseen_cache.py reference weights/yolo11x-seg.pt --threads 6
"""

import argparse
import time
from pathlib import Path

import numpy as np

from keyframe_lab import mots, ytvos
from keyframe_lab.masks import pack

OUT = {ytvos: Path("runs/ytvos"), mots: Path("runs/mots")}


def store(path, index, masks, ms):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    masks = np.stack(masks)
    np.savez_compressed(
        tmp, index=index, masks=pack(masks), width=masks.shape[-1], ms=np.float32(ms)
    )
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("kind", choices=["npu", "reference"])
    p.add_argument("weights")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--part", choices=["dev", "test", "mots"])
    a = p.parse_args()
    if a.kind == "npu":
        from keyframe_lab.ort_seg import OrtSegmenter

        seg = OrtSegmenter(a.weights, "npu", threads=a.threads)
        if seg.providers[0] != "VitisAIExecutionProvider":
            raise RuntimeError("the NPU is not available")
    else:
        import torch

        from keyframe_lab.models import YoloPersonSegmenter

        torch.set_num_threads(a.threads)
        seg = YoloPersonSegmenter(a.weights)
    data = mots if a.part == "mots" else ytvos
    names = data.videos(a.part)
    t0, n = time.time(), 0
    for i, video in enumerate(names):
        path = OUT[data] / video / f"{seg.name}.npz"
        if path.exists():
            continue
        numbers = data.frame_numbers(video)
        index = list(range(len(numbers)))
        if a.kind == "reference":  # the names of the label files, not their contents
            stems = sorted(int(f.stem) for f in (ytvos.ROOT / "Annotations" / video).glob("*.png"))
            index = [s - numbers[0] for s in stems]
        results = [seg(f) for f in data.load_frames(video, only=index)]
        store(path, index, [r.mask for r in results], [r.ms for r in results])
        n += len(index)
        if i % 20 == 0:
            print(f"{i + 1}/{len(names)} {n} frames {time.time() - t0:.0f} s", flush=True)
    print(seg.name, "done:", len(names), "videos,", n, "new frames")


if __name__ == "__main__":
    main()
