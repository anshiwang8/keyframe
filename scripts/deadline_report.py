"""Call rate, IoU and 33.33 ms deadline misses, split by ground-truth motion group.

    python scripts/deadline_report.py runs/deadline/pilot_fixed/round*.jsonl
    python scripts/deadline_report.py a.jsonl b.jsonl --run-root runs/davis --csv

Groups come from the DAVIS person masks alone (MaskCache plus person_gt, the GT the runner scores
against), never from a scheduler or model prediction: centroid shift in pixels via
cv2.moments(binaryImage=True) and 1 - mask IoU between consecutive frames. Strata: all, val clips,
GT-slow (shift <= 3 px and change <= 0.10), GT-fast (shift >= 12 px or change >= 0.40), and those
two restricted to val. Frame 0 and pairs with an empty mask have no motion, so they appear only in
all/val. Lines of one label are repetitions only when every behaviour-changing spec key, the clip
set and the trace keys match, so different clip sets never pool.

Aggregation over repetitions: one row per run group, every metric over the OBSERVATIONS, the
concatenation of the per-frame rows of each repetition (never averages of per-repeat averages).
late_pct is the share of all observations over 33.33 ms, p95_ms and p10_iou percentiles over the
same pooled observations, calls and calls_per_frame their means (the call rate is already
averaged over reps, so both may be fractional). The frames column is the UNIQUE frames that fall
IN the row's group (val rows show the val frames, not every frame), reps the repetition count;
since every repeat observes the same frames, dividing the group's observations by reps never
inflates. Only the motion/val/scored grouping rows are required to agree across repetitions: a
bounded wait (adopt_ms) may adopt a late detection on one run and serve the old chain on another,
so keys, lag, IoU and retry counts differing across repetitions is legitimate timing variation,
never a warning or a split. Deterministic specs (no adopt_ms) must still produce identical frames
and IoU in every repetition. Modes the runner never counts calls for (async, tiny) are filtered.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from keyframe_lab.cache import MaskCache  # noqa: E402
from keyframe_lab.davis import load_ids, person_gt, split  # noqa: E402

REF, DEADLINE = "yolo11x-seg", 1000 / 30  # masks that mark the person objects; 30 fps budget
SLOW, FAST = (3, 0.10), (12, 0.40)  # (centroid px, mask change) group thresholds
SPEC_KEYS = """mode n heavy device flow causal pace_fps snap snap_r snap_key snap_scale gate retry_empty
trigger trigger_model risk_model variant tau min_gap deferred rescue urgent adopt_ms
defer_above_ms pad_detector_ms refiner
refiner_device refiner_onnx threads ort_threads""".split()
STRATA = ("all", "val", "slow", "fast", "slow_val", "fast_val")
METRICS = (
    "frames",
    "reps",
    "group",
    "calls",
    "calls_per_frame",
    "iou",
    "p10_iou",
    "late_pct",
    "p95_ms",
    "sched_ms",
)
CALLS, SCHED, LAT, IOU, VAL, SLOW_ROW, FAST_ROW, SCORED = range(8)  # rows of the per-frame stack


def gt_motion(gt):
    """(centroid shift in px, 1 - mask IoU) of each frame vs the previous one. NaN on frame 0 and
    wherever either mask of the pair is empty, which keeps such frames out of the motion groups."""
    shift, change = np.full(len(gt), np.nan), np.full(len(gt), np.nan)
    cent, area = np.zeros((len(gt), 2)), np.zeros(len(gt))
    for i, m in enumerate(gt):  # binaryImage: the mask is a region, not a gray level
        area[i] = (mo := cv2.moments(m.astype(np.uint8), binaryImage=True))["m00"]
        if mo["m00"]:
            cent[i] = (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"])
    for i in range(1, len(gt)):
        if not (area[i - 1] and area[i]):
            continue  # empty mask in either frame: no motion to measure
        inter = float(np.logical_and(gt[i - 1], gt[i]).sum())
        union = area[i - 1] + area[i] - inter
        shift[i] = float(np.hypot(*(cent[i] - cent[i - 1])))
        change[i] = 1 - inter / union if union else 0.0
    return shift, change


def motion_groups(shift, change):
    """Slow: shift <= 3 px and change <= 0.10. Fast: shift >= 12 px or change >= 0.40."""
    known = ~np.isnan(shift)
    return {
        "slow": known & (shift <= SLOW[0]) & (change <= SLOW[1]),
        "fast": known & ((shift >= FAST[0]) | (change >= FAST[1])),
    }


def load_traced(paths):
    """Records whose every clip carries a full per-frame trace (--trace --details, paced --spec)
    and whose per-clip calls can be reconstructed: modes the runner never counts calls for
    (async, tiny) have no detector_calls and cannot be checked, so they are filtered out."""
    recs = []
    for path in map(Path, paths):
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line) if line.strip() else None
            clips = list((rec or {}).get("clips", {}).values())
            traced = [c.get("trace") for c in clips]
            needed = ("iou", "latency_ms", "keyframes", "scheduler_ms")
            counted = all("detector_calls" in c for c in clips)  # modes without calls: skip
            if traced and counted and all(t and all(k in t for k in needed) for t in traced):
                rec["_src"] = str(path)
                recs.append(rec)
    if not recs:
        sys.exit("no traced records: rerun with --trace --details and a paced --spec")
    return recs


def calls_of(trace, n, retry_frames, keyframe_calls):
    """Calls per frame, retries included, placed on the frames the trace lists. The runner's
    per-clip count is the total: each keyframe frame is one call, the leftover calls are retries.
    A retry frame also carries the keyframe flag, so it is already among the listed frames."""
    frames = [int(t) for t in trace["keyframes"] if 0 <= int(t) < n]
    if len(frames) > keyframe_calls:
        raise ValueError("more keyframe frames than the runner counted")
    calls = np.zeros(n, int)
    calls[np.asarray(frames, int)] = 1
    retries = {int(t) for t in retry_frames if 0 <= int(t) < n}
    for t in sorted(retries)[: keyframe_calls - len(frames)]:
        calls[t] += 1
    if calls.sum() != keyframe_calls:
        raise ValueError("cannot place the runner's calls on the traced frames")
    return calls


def per_frame(trace, calls, shift, change, is_val):
    """One column per frame of one clip of one run, rows being calls, scheduler ms, latency ms,
    IoU (NaN where the GT had no person), in-clip val, slow frames, fast frames, scored frames.
    Skips the leading frame of a run that reported one fewer latency than frames; only scored
    frames join a group."""
    lo = int(len(trace["latency_ms"]) < len(trace["iou"]))
    n = min(map(len, (trace["iou"], trace["latency_ms"], trace["scheduler_ms"], calls)))
    sl = slice(lo, n)
    io_u = np.array([np.nan if v is None else v for v in trace["iou"][sl]], float)
    groups = motion_groups(shift, change)
    scored = ~np.isnan(io_u)  # a frame with no person in the GT is scored None by the runner
    return np.vstack(
        [
            np.asarray(calls[sl], float),
            np.asarray(trace["scheduler_ms"][sl], float),
            np.asarray(trace["latency_ms"][sl], float),
            io_u,
            np.full(n - lo, is_val, float),
            (groups["slow"][sl] & scored).astype(float),
            (groups["fast"][sl] & scored).astype(float),
            scored.astype(float),  # so a cross-repetition check cannot dodge scored-frame drift
        ]
    )


def run_key(rec):
    """Identity of a run: every behaviour-changing spec key, its clip set with the scored-frame
    count of each clip (which frames enter the stack at all), and the trace keys reported. A key
    left out of the record and that key set to null (adopt_ms, variant, rescue, risk_model) can
    reach different code paths, so they are two identities, kept apart by listing keys that are
    present with their values. Pooling is only allowed among lines with the same identity, so
    different clip sets, differently-scored clips or different specs never mix."""
    spec = [(k, rec[k]) for k in SPEC_KEYS if k in rec]
    frames = {  # the clip set, which frames its GT scored, and the trace keys reported per clip
        s: (
            tuple(sorted(c["trace"])),
            tuple(t for t, v in enumerate(c["trace"]["iou"]) if v is not None),
        )
        for s, c in sorted(rec["clips"].items())
    }
    return json.dumps([spec, frames], sort_keys=True, default=str)


def run_stack(recs, mot, val):
    """Columns of one run group: every observation of every repetition, clip traces stacked in
    clip order and repetitions concatenated along frames, never averaged per frame. Rows are
    calls, scheduler ms, latency ms, IoU, in-clip val, slow frames, fast frames and scored (1
    where the trace's IoU is not null). The val, motion and scored rows come from the same
    input frames, so they must agree across repetitions for a column to enter one stratum; for
    a deterministic spec the calls and IoU columns must agree too, since machine timing cannot
    move them. A bounded wait (adopt_ms) may legitimately differ frame by frame, which is why
    its observations are pooled rather than averaged."""
    deterministic = all(rec.get("adopt_ms") is None for rec in recs)
    if any(set(rec["clips"]) != set(recs[0]["clips"]) for rec in recs[1:]):
        raise ValueError("repeats cover different clips")  # run_key should have split these
    clips = []
    for seq in sorted(recs[0]["clips"]):
        per = []
        for rec in recs:  # recs are one identity, so every one of them carries every clip
            clip, trace = rec["clips"][seq], rec["clips"][seq]["trace"]
            n = len(trace["scheduler_ms"])
            calls = calls_of(trace, n, clip.get("retry_frames", []), int(clip["detector_calls"]))
            per.append(per_frame(trace, calls, *mot[seq], seq in val))
        if any(p.shape != per[0].shape for p in per[1:]) or any(
            not np.array_equal(p[VAL:], per[0][VAL:]) for p in per[1:]
        ):
            raise ValueError(f"{seq}: repeats disagree on length or on val or motion grouping")
        if deterministic and any(
            not np.array_equal(p[[CALLS, IOU]], per[0][[CALLS, IOU]]) for p in per[1:]
        ):
            raise ValueError(f"{seq}: a deterministic spec (no adopt_ms) differs between repeats")
        clips.append(np.concatenate(per, axis=1))
    return np.concatenate(clips, axis=1)


def select(stack, group):
    """Frame mask of one stratum: all frames, val clips, or a GT-motion group (optionally val)."""
    if group == "all":
        return np.ones(stack.shape[1], bool)
    val = stack[VAL] > 0.5
    if group == "val":
        return val
    keep = stack[SLOW_ROW if group.startswith("slow") else FAST_ROW] > 0.5
    return keep & val if group.endswith("_val") else keep


def cross_check(recs, stack, frames):
    """The reconstruction must match what the runner reported, per record and never against a
    per-group average (the pooled-share comparison used to warn 816.5 vs 817 on runs whose
    repetitions legitimately differ). Per record: its frame count against the group's unique
    frames, its claimed scored total against what the pooled stack actually carries, its
    claimed calls against the stack's pooled call total, and the pooled stack's own internal
    consistency (clip-scored = non-null trace IoU per repetition). The record's own
    self-consistency (placed calls = claimed calls) is enforced by calls_of in run_stack,
    which raises long before this check runs."""
    total = int(stack[CALLS].sum())
    reps = max(len(recs), 1)
    pooled_scored = int(stack[SCORED].sum()) // reps  # what the stack says it scored, per run
    if (
        pooled_scored != int(np.sum(~np.isnan(stack[IOU]))) // reps  # scored row vs IoU nulls
        or pooled_scored * len(recs) != int(stack[SCORED].sum())  # every repeat scored the same
    ):
        print("warning: the pooled stack disagrees with itself on scored frames", file=sys.stderr)
    for i, rec in enumerate(recs):
        src = rec.get("_src", f"record {i}")
        clips = rec["clips"].values()
        mine = (
            sum(len(c["trace"]["iou"]) for c in clips),  # frames this record covers
            sum(int(c["scored"]) for c in clips),  # what it claims it scored
            int(clip_total(rec)),  # what it claims it called
        )
        if mine[0] != frames or mine[1] != pooled_scored or mine[2] > total:
            # frames and scored against the pooled truth, calls against the pooled ceiling:
            # never against a per-record mean, so unequal repetitions stay silent
            print(
                f"warning: {src} totals {mine} vs the pooled {(frames, pooled_scored, total)}",
                file=sys.stderr,
            )


def clip_total(rec):
    """The calls a record itself claims, straight from its clip blocks."""
    return sum(int(c.get("detector_calls", 0)) for c in rec["clips"].values())


def mean_or_nan(values, digits, fn=None):
    """Reduce a stratum's frames to one rounded number, or NaN when it holds no frame."""
    if not len(values):
        return float("nan")
    return round(float(fn(values) if fn else np.mean(values)), digits)


def aggregate(stack, reps):
    """Metrics per stratum over every observation in it (NaN where a stratum is empty), pooled
    across repetitions: frames counts the UNIQUE frames that fall in the stratum (observations
    divided by repetitions: every repeat observes the same frames, so this is never duplicate
    inflation and val reports the val frames, not all of them); calls the mean actual detector
    calls per run placed in the stratum, and calls_per_frame the observation mean call rate
    (already averaged over reps, so fractional); late_pct and p95_ms see each frame-latency
    observation against the deadline, never a per-repeat mean of them; p10_iou is the percentile
    of the same pooled IoU observations. IoU stats use only frames whose GT contained a person."""
    rows = []
    for group in STRATA:
        m = select(stack, group)
        iou, lat = stack[IOU][m], stack[LAT][m]
        iou = iou[~np.isnan(iou)]
        rows.append(
            [
                int(m.sum()) // reps,  # unique frames of this group, never the observation count
                mean_or_nan(stack[CALLS][m], 4, lambda v: v.sum() / reps),
                mean_or_nan(stack[CALLS][m], 5),
                mean_or_nan(iou, 5),
                mean_or_nan(iou, 5, lambda v: np.quantile(v, 0.1)),
                mean_or_nan(100 * (lat > DEADLINE), 2),
                mean_or_nan(lat, 2, lambda v: np.percentile(v, 95)),
                mean_or_nan(stack[SCHED][m], 4),
            ]
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description="Deadline report by ground-truth motion group.")
    ap.add_argument("jsonl", nargs="+", help="JSONL files written by run_npu_async.py --trace")
    ap.add_argument("--davis-root", default="data/DAVIS")
    ap.add_argument("--run-root", default="runs/davis", help="holds the yolo11x-seg mask caches")
    ap.add_argument("--csv", action="store_true", help="CSV instead of an aligned table")
    args = ap.parse_args()

    recs = load_traced(args.jsonl)
    val = set(split(args.davis_root, "val"))
    frames = sorted({s for r in recs for s in r["clips"]})
    motion = {}
    for seq in frames:  # the runner's own GT recipe: cached heavy masks -> person objects
        heavy = MaskCache.load(Path(args.run_root) / seq / f"{REF}.npz")
        motion[seq] = gt_motion(person_gt(load_ids(args.davis_root, seq), heavy.masks, 0.5).mask)
    bad = [  # traces are clip-local, so every clip here needs its own, same-length GT motion
        f"{rec['_src']}:{s}"
        for rec in recs
        for s in rec["clips"]
        if len(motion[s][0]) != len(rec["clips"][s]["trace"]["iou"])
    ]
    if bad:
        sys.exit(f"clip length mismatch for {bad}; rerun with --trace")

    by_label = defaultdict(dict)
    for rec in recs:
        by_label[str(rec.get("label") or "(no label)")].setdefault(run_key(rec), []).append(rec)

    rows = []
    for label, variants in sorted(by_label.items()):
        if len(variants) > 1:
            # one label, several run identities (clip sets, or behaviour-changing spec keys that
            # the records spelled differently): reported separately, never pooled
            sizes = ", ".join(str(len(v[0]["clips"])) for v in sorted(variants.values(), key=len))
            print(f"warning: {label!r}: variants over {sizes} clips, not pooled", file=sys.stderr)
        for variant in variants.values():
            stack = run_stack(variant, motion, val)
            frames = stack.shape[1] // len(variant)  # the run's unique frames, for cross_check
            cross_check(variant, stack, frames)
            for group, values in zip(STRATA, aggregate(stack, len(variant))):
                if values[0]:  # a stratum holding no unique frame of this group prints nothing
                    rows.append((label, values[0], len(variant), group, *values[1:]))

    head = ("label", *METRICS)
    if args.csv:
        writer = csv.writer(sys.stdout)
        writer.writerow(head)
        writer.writerows(rows)
    else:
        cells = [[a, str(b), str(c), g, *(f"{v:.5g}" for v in vs)] for a, b, c, g, *vs in rows]
        width = [max(len(str(r[i])) for r in (head, *cells)) for i in range(len(head))]
        for row in (head, *cells):
            print("  ".join(str(v).ljust(w) for v, w in zip(row, width)))


if __name__ == "__main__":
    main()
