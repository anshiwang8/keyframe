"""Per-call latency of every keyframe-model variant, on an idle machine.

    python scripts/bench_heavy.py data/DAVIS/JPEGImages/480p/dance-twirl --out docs/lean/bench_heavy.json

Names match the cache names used by run_lean.py, so lean_report.py can look them up.
dance-twirl is not one of the 36 evaluated clips; it is only used for timing (and INT8
calibration), so nothing here leaks into accuracy.
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from keyframe_lab.models import YoloPersonSegmenter
from keyframe_lab.video import load_frames

p = argparse.ArgumentParser()
p.add_argument("clip")
p.add_argument("--torch", nargs="+", default=["x:640", "l:640", "m:640", "m:384", "n:640"])
p.add_argument("--onnx", nargs="+", default=["weights/yolo11x-seg_384x640_int8.onnx",
                                             "weights/yolo11l-seg_384x640_int8.onnx",
                                             "weights/yolo11m-seg_384x640_int8.onnx"])
p.add_argument("--threads", type=int, default=4)
p.add_argument("--calls", type=int, default=30)
p.add_argument("--out", default="docs/lean/bench_heavy.json")
a = p.parse_args()

torch.set_num_threads(a.threads)
frames = load_frames(a.clip)
out = {"machine": f"{platform.processor() or platform.machine()} / {platform.system()}", "threads": a.threads,
       "clip": a.clip, "ms": {}}


def time_it(seg):
    seg.warmup(frames[0])
    ms = [seg(frames[i % len(frames)]).ms for i in range(a.calls)]
    out["ms"][seg.name] = float(np.median(ms))
    print(seg.name, round(out["ms"][seg.name], 1), flush=True)


for spec in a.torch:
    size, sz = spec.split(":")
    time_it(YoloPersonSegmenter(f"weights/yolo11{size}-seg.pt", imgsz=int(sz)))
for path in a.onnx:
    if Path(path).exists():
        from keyframe_lab.ort_seg import OrtSegmenter

        time_it(OrtSegmenter(path, "cpu", threads=a.threads))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=2))
print("wrote", a.out)
