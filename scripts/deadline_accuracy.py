"""Offline IoU of deadline_bench configs on cached detections, with optional spec overrides.

Same inputs as scripts/deadline_parity.py (cached YOLO11m INT8 NPU masks, FP32 refiner on the
CPU, so scores differ from live runs by the INT8 refiner only). Timing-dependent settings are
replayed deterministically: a bounded wait (adopt_ms) adopts on the next frame, as almost all
live adoptions do. Prints pooled frame IoU on all clips and on val8, and detector calls.

    $env:PYTHONPATH='.'
    .venv-sched\\Scripts\\python.exe scripts/deadline_accuracy.py fixed early --set snap_scale=2
"""

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.eff import EffChained
from keyframe_lab.masks import iou
from keyframe_lab.models import SegResult
from keyframe_lab.refiner_lite import RefinerLite
from keyframe_lab.refresh import RefreshPipeline
from keyframe_lab.thumbnail import ThumbnailPolicy
from keyframe_lab.video import load_frames
from scripts.deadline_bench import configs
from scripts.sched_live_check import clips

HEAVY = "yolo11m-seg_288x512_int8_npu@npu"


def clip_scores(job):
    spec, seq = job
    cv2.setNumThreads(1)
    frames = load_frames(str(jpeg_dir("data/DAVIS", seq)))
    det = spec.get("heavy_cache", HEAVY)
    cached = MaskCache.load(Path("runs/davis") / seq / f"{det}.npz").masks
    ref = MaskCache.load(Path("runs/davis") / seq / "yolo11x-seg.npz").masks
    gt = person_gt(load_ids("data/DAVIS", seq), ref, 0.5).mask
    index = {hashlib.blake2b(f.tobytes(), digest_size=16).digest(): t for t, f in enumerate(frames)}

    def heavy(frame):
        return SegResult(
            cached[index[hashlib.blake2b(frame.tobytes(), digest_size=16).digest()]], 0
        )

    cfg = EffChained(
        spec["n"], snap=spec["snap"], snap_r=spec["snap_r"], snap_key=spec["snap_key"],
        retry_empty=spec["retry_empty"], snap_scale=spec.get("snap_scale", 1),
    )  # fmt: skip
    policy = ThumbnailPolicy(
        spec.get("trigger_model"), spec.get("tau", 0.0), spec.get("variant", "guarded"),
        spec.get("risk_model"),
    )  # fmt: skip
    refiner = RefinerLite.load("models/refiner_lite_m288snap.onnx", onnx=True)
    pipe = RefreshPipeline(
        heavy, cfg, refiner, policy, deferred=spec.get("deferred", False),
        rescue=spec.get("rescue", False), urgent=spec.get("urgent"),
    )  # fmt: skip
    try:
        rows = list(pipe.run(frames))
    finally:
        pipe.close()
    scores = [iou(m, g) for (m, _), g in zip(rows, gt, strict=True) if g.any()]
    return seq, scores, sum(int(info["keyframe"]) for _, info in rows), len(frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], help="spec overrides, key=json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    over = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}
    train, val = clips()
    available = configs()
    report = {}
    with Pool(a.workers) as pool:
        for name in a.methods:
            spec = dict(available[name], **over)
            res = pool.map(clip_scores, [(spec, s) for s in sorted(train + val)])
            every = np.concatenate([r[1] for r in res])
            in_val = np.concatenate([r[1] for r in res if r[0] in val])
            row = dict(
                iou=float(every.mean()),
                val_iou=float(in_val.mean()),
                val_p10=float(np.quantile(in_val, 0.1)),
                calls=sum(r[2] for r in res),
                val_calls=sum(r[2] for r in res if r[0] in val),
                frames=sum(r[3] for r in res),
            )
            report[name] = dict(
                row, overrides=over, clips={r[0]: float(np.mean(r[1])) for r in res}
            )
            print(name, over or "", {k: round(v, 5) for k, v in row.items()}, flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
