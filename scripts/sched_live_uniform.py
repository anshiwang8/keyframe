"""Compare learned schedules with uniform fractional gaps at matched calls, not timing.

Select gaps only from retry-inclusive call counts. Use the same live detector,
refiner and DAVIS person-label selection as run_npu_async.py for the actual IoUs.
"""

import argparse
import json
from pathlib import Path
from statistics import median_low

import cv2
import numpy as np

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.eff import EffChained, EffPipeline
from keyframe_lab.masks import iou
from keyframe_lab.ort_seg import OrtSegmenter, make_session
from keyframe_lab.refiner_lite import RefinerLite
from keyframe_lab.schedule import Table, replay
from keyframe_lab.video import load_frames
from scripts.sched_live_check import clips


def choose_gaps(tables, targets, grid=range(2000, 7001)):
    """Start on a 0.001-frame grid. Ties use the lower median of the best gaps."""

    def calls(gap):
        return sum(replay(t, gap, metric="agree").calls for t in tables)

    counts = {m / 1000: calls(m / 1000) for m in grid}
    for label, target in targets.items():
        best = min(abs(n - target) for n in counts.values())
        ties = [g for g, n in counts.items() if abs(n - target) == best]
        gap = median_low(ties)
        if best:
            # round(i * gap) can hit a unique schedule at a half-integer:
            # simultaneous ties at different i may round in opposite directions.
            limit = max(t.T for t in tables)
            edges = sorted(
                {
                    (k + 0.5) / i
                    for i in range(1, limit)
                    for k in range(limit)
                    if grid[0] / 1000 < (k + 0.5) / i < grid[-1] / 1000
                }
            )
            candidates = edges + [(a + b) / 2 for a, b in zip(edges, edges[1:])]
            exact = [g for g in candidates if calls(g) == target]
            if exact:
                gap = median_low(exact)
        if calls(gap) != target:
            raise ValueError(f"no exact uniform match for {target} detector calls")
        yield dict(target_label=label, target_calls=target, gap=gap, offline_calls=target)


def live_cadence(pipe, frames, gap):
    """Set the next regular call to round(i * gap); a retry never shifts this phase."""
    pipe.reset()
    masks, keys, retries = [], [], []
    regular = 0
    for t, frame in enumerate(frames):
        mask, info = pipe.step(frame)
        masks.append(mask)
        if info["keyframe"]:
            keys.append(t)
            if info["retry"]:
                retries.append(t)
            else:
                regular += 1
                pipe.keys.due = round(regular * gap)
    return masks, keys, retries


def evaluate(pipe, tables, choice):
    all_ious, details = [], {}
    for tab in tables:
        seq, gap = tab.seq, choice["gap"]
        frames = load_frames(str(jpeg_dir("data/DAVIS", seq)))
        masks, keys, retries = live_cadence(pipe, frames, gap)
        expected = replay(tab, gap, metric="agree")
        if keys != expected.keys or retries != expected.retries:
            raise ValueError(f"{seq}: live schedule does not match replay")
        ref = MaskCache.load(Path("runs/davis") / seq / "yolo11x-seg.npz")
        gt = person_gt(load_ids("data/DAVIS", seq), ref.masks, 0.5).mask
        scores = [iou(m, g) for m, g in zip(masks, gt, strict=True) if g.any()]
        if len(scores) != tab.T:
            raise ValueError(f"{seq}: expected every frame scored")
        all_ious.extend(scores)
        details[seq] = dict(
            val=True,
            scored=len(scores),
            iou=float(np.mean(scores)),
            detector_calls=len(keys),
            keys=keys,
            retry_frames=retries,
        )
    calls = sum(c["detector_calls"] for c in details.values())
    if calls != choice["offline_calls"]:
        raise ValueError("live calls differed from the selected cadence")
    return dict(
        **choice,
        detector_calls=calls,
        frames=len(all_ious),
        clips=details,
        val_iou=float(np.mean(all_ious)),
        val_p10=float(np.quantile(all_ious, 0.1)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round1", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh --out")
    rows = {r["label"]: r for r in map(json.loads, args.round1.read_text().splitlines())}
    base = json.loads(Path("docs/validation/specs.json").read_text())[0]
    _, val = clips()
    targets = {}
    for label in ["Keyframe", "Learned train28 1/6", "Learned train28 1/3"]:
        if sorted(rows[label]["clips"]) != val:
            raise ValueError(f"{label}: unexpected validation clips")
        if label != "Keyframe":
            targets[label] = rows[label]["detector_calls"]
    if any(rows["Keyframe"][k] != v for k, v in base.items()):
        raise ValueError("base spec changed since the measured runs")
    tables = [Table.load(Path("runs/sched/tables") / f"{s}.npz") for s in val]
    if [t.seq for t in tables] != val or sum(t.T for t in tables) != 476:
        raise ValueError("unexpected validation tables")
    choices = list(choose_gaps(tables, targets))
    print(choices, flush=True)

    cv2.setNumThreads(4)
    det = OrtSegmenter(base["heavy"], base["device"], threads=4)
    ref = RefinerLite.load(base["refiner"], onnx=True)
    ref._ort = make_session(base["refiner_onnx"], base["refiner_device"])
    providers = dict(providers=det.providers, refiner_providers=ref._ort.get_providers())
    if not all(p[0] == "VitisAIExecutionProvider" for p in providers.values()):
        raise RuntimeError(f"expected VitisAI first on both models: {providers}")
    cfg = EffChained(**{k: base[k] for k in ("n", "snap", "snap_r", "snap_key", "retry_empty")})
    pipe = EffPipeline(det, cfg, ref)
    results = []
    for choice in choices:
        result = evaluate(pipe, tables, choice)
        print({k: v for k, v in result.items() if k != "clips"}, flush=True)
        results.append({**result, **providers})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for result in results:
            print(json.dumps(result), file=f)


if __name__ == "__main__":
    main()
