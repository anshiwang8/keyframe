"""Upper bound on what QAT could buy: NPU latency of the all-INT8 export (wrong masks on the NPU,
but every op on it) vs the deployed export that keeps C2PSA and the proto upsample in float on
the CPU. Also counts process CPU time per call. Run alone on an idle machine (.venv-npu).

    python scripts/npu_float_cost.py weights/yolo11m-seg_384x640_int8.onnx weights/yolo11m-seg_384x640_int8_npu.onnx
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keyframe_lab.ort_seg import OrtSegmenter  # noqa: E402
from keyframe_lab.video import load_frames  # noqa: E402

frames = load_frames(str(ROOT / "data/DAVIS/JPEGImages/480p/dance-twirl"))
proc = psutil.Process()
for path in sys.argv[1:]:
    seg = OrtSegmenter(path, "npu", threads=4)
    seg.warmup(frames[0], 10)
    ts, c0 = [], sum(proc.cpu_times()[:2])
    t_all = time.perf_counter()
    for f in frames[:200]:
        ts.append(seg(f).ms)
    wall = time.perf_counter() - t_all
    cpu = sum(proc.cpu_times()[:2]) - c0
    print(
        json.dumps(
            {
                "model": path,
                "providers": seg.providers,
                "ms_p50": float(np.median(ts)),
                "ms_p95": float(np.percentile(ts, 95)),
                "cpu_ms_per_call": cpu * 1e3 / 200,
                "cpu_cores_busy": cpu / wall,
            }
        )
    )
