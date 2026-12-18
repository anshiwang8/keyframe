"""RefreshPipeline on cached detections must reproduce deadline_train.simulate exactly.

Same inputs as the schedule tables: cached YOLO11m INT8 NPU masks, FP32 refiner on the CPU.
Checks every detector call and every scored frame's IoU for the named deadline_bench
configs. Rescue and timing-dependent bounded adoption are excluded: use the
corresponding one-frame deferred method, e.g. lean_late, for exact replay.

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/deadline_parity.py fixed fixed_late
"""

import argparse
import hashlib
import json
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
from keyframe_lab.schedule import Table, TreeEnsemble
from keyframe_lab.thumbnail import NAMES, ThumbnailPolicy
from keyframe_lab.video import load_frames
from scripts.deadline_bench import configs
from scripts.deadline_train import HEAVY, observations, simulate
from scripts.sched_live_check import clips


def digest(frame):
    return hashlib.blake2b(frame.tobytes(), digest_size=16).digest()


def check(spec, seq, refiner):
    tab = Table.load(Path("runs/sched/tables") / f"{seq}.npz")
    x = observations(tab, Path("runs/deadline/thumbnails"))
    frames = load_frames(str(jpeg_dir("data/DAVIS", seq)))
    cached = MaskCache.load(Path("runs/davis") / seq / f"{HEAVY}.npz").masks
    ref = MaskCache.load(Path("runs/davis") / seq / "yolo11x-seg.npz").masks
    gt = person_gt(load_ids("data/DAVIS", seq), ref, 0.5).mask
    index = {digest(f): t for t, f in enumerate(frames)}

    def heavy(frame):
        return SegResult(cached[index[digest(frame)]], 0)

    cfg = EffChained(
        spec["n"], snap=spec["snap"], snap_r=spec["snap_r"], snap_key=spec["snap_key"],
        retry_empty=spec["retry_empty"], snap_scale=spec.get("snap_scale", 1),
    )  # fmt: skip
    policy = ThumbnailPolicy(
        spec.get("trigger_model"), spec.get("tau", 0.0), spec.get("variant", "guarded"),
        spec.get("risk_model"),
    )  # fmt: skip
    deferred = spec.get("deferred", False)
    pipe = RefreshPipeline(
        heavy, cfg, refiner, policy, deferred=deferred, urgent=spec.get("urgent")
    )
    try:
        rows = list(pipe.run(frames))
    finally:
        pipe.close()
    keys = [t for t, (_, info) in enumerate(rows) if info["keyframe"]]
    got = np.array([iou(m, g) for (m, _), g in zip(rows, gt, strict=True) if g.any()])

    if spec.get("trigger_model"):
        tree = TreeEnsemble.load(spec["trigger_model"])
        scores = tree.predict(x.reshape(-1, len(NAMES))).reshape(x.shape[:2])
        tau, variant = spec["tau"], spec.get("variant", "guarded")
    else:  # fixed cadence: the policy never fires
        scores, tau, variant = np.zeros(x.shape[:2]), np.inf, "tree"
    risks = None
    if spec.get("risk_model"):
        risk = TreeEnsemble.load(spec["risk_model"])
        risks = risk.predict(x.reshape(-1, len(NAMES))).reshape(x.shape[:2])
    k, sync, late, _ = simulate(
        tab, x, scores, tau, variant, spec.get("urgent"), risks, gap=spec["n"]
    )
    want = np.asarray(late if deferred else sync)[tab.scored]
    return dict(
        seq=seq,
        calls=len(keys),
        same_keys=keys == k,
        max_abs_diff=float(np.max(np.abs(got - want))) if len(got) == len(want) else np.inf,
        iou_sum=float(got.sum()),
        scored=len(got),
        frames=len(frames),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--out", type=Path, default=Path("runs/deadline/parity.json"))
    a = ap.parse_args()
    cv2.setNumThreads(4)
    train, val = clips()
    seqs = val if a.split == "val" else train
    refiner = RefinerLite.load("models/refiner_lite_m288snap.onnx", onnx=True)
    available = configs()
    report = {}
    ok = True
    for name in a.methods:
        spec = available[name]
        if spec.get("rescue") or spec.get("adopt_ms") is not None:
            raise ValueError(f"{name}: the simulator does not model rescue or bounded adoption")
        rows = [check(spec, s, refiner) for s in seqs]
        exact = all(r["same_keys"] and r["max_abs_diff"] <= 1e-12 for r in rows)
        ok &= exact
        frames = sum(r["frames"] for r in rows)
        summary = dict(
            exact=exact,
            calls=sum(r["calls"] for r in rows),
            call_rate=sum(r["calls"] for r in rows) / frames,
            iou=sum(r["iou_sum"] for r in rows) / sum(r["scored"] for r in rows),
            clips=rows,
        )
        report[name] = summary
        print(name, {k: v for k, v in summary.items() if k != "clips"}, flush=True)
        for r in rows:
            if not (r["same_keys"] and r["max_abs_diff"] <= 1e-12):
                print("  MISMATCH", r, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
