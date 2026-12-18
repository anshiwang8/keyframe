"""Check matched --details NPU rounds (one JSONL per pass) before averaging timings."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

NPU = "VitisAIExecutionProvider"
MODES = ("sync", "eff")
COUNT_KEYS = ("frames", "scored_frames", "val_frames", "detector_calls")
SPEC_KEYS = """mode n heavy device flow causal pace_fps snap snap_r snap_key gate retry_empty
trigger trigger_model tau min_gap refiner refiner_device refiner_onnx threads ort_threads""".split()
TABLE_KEYS = (
    "val_iou",
    "mean_clip_iou",
    "val_p10",
    "detector_calls",
    "step_ms_mean",
    "cpu_ms_per_frame",
    "latency_ms_p95",
    "over_deadline_pct",
)
SCORED_KEYS = ("frames", "scored_frames", "val_frames")
METRICS = (
    "val_iou",
    "val_p10",
    "cpu_cores_busy",
    "ms_per_frame",
    "step_ms_mean",
    "latency_ms_p95",
    "frac_over_frame_interval",
)


def load_round(path):
    """One file = one round: nonempty label -> record, no duplicate labels."""
    recs = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not str(rec.get("label") or "").strip() or rec["label"] in recs:
            raise ValueError(f"{path}: blank or duplicate label {rec.get('label')!r}")
        recs[rec["label"]] = rec
    if not recs:
        raise ValueError(f"{path}: no records")
    return recs


def check_record(rec, where, problems):
    """Verify this study's all-val, fully scored, paced measurements."""
    clips = rec.get("clips")
    if not isinstance(clips, dict) or not clips:
        problems.append(f"{where}: missing or empty clips (--details was not used?)")
        return None
    for key in METRICS:
        if type(rec.get(key)) not in (int, float) or not math.isfinite(rec[key]):
            problems.append(f"{where}: missing or invalid {key}")
    if rec.get("mode") not in MODES:
        problems.append(f"{where}: mode {rec.get('mode')!r} not in {MODES}")
    for key in ("detector", "refiner"):
        if key == "refiner" and not rec.get("refiner"):
            continue
        providers = rec.get("providers" if key == "detector" else "refiner_providers")
        got = providers[0] if providers else None
        if got != NPU:
            problems.append(f"{where}: {key} provider is {got!r}, not {NPU}")
    scored = {}
    for name, clip in clips.items():
        if type(clip.get("iou")) not in (int, float) or not 0 <= clip["iou"] <= 1:
            problems.append(f"{where}/{name}: not a scored val clip")
        if not clip.get("val"):
            problems.append(f"{where}/{name}: not a val clip")
        if type(clip.get("scored")) is not int or clip["scored"] <= 0:
            problems.append(f"{where}/{name}: no scored frames")
            continue
        if type(clip.get("detector_calls")) is not int or not isinstance(
            clip.get("retry_frames"), list
        ):
            problems.append(f"{where}/{name}: missing call or retry counts")
            return None
        scored[name] = clip["scored"]
    if len(scored) != len(clips):
        return None
    calls = sum(clip["detector_calls"] for clip in clips.values())
    if calls != rec.get("detector_calls"):
        problems.append(
            f"{where}: per-clip detector_calls sum to {calls}, record says {rec.get('detector_calls')}"
        )
    retries = sum(len(clip["retry_frames"]) for clip in clips.values())
    if rec.get("retries") != retries:
        problems.append(
            f"{where}: retries says {rec.get('retries')}, per-clip lists hold {retries}"
        )
    sums = {key: rec.get(key) for key in COUNT_KEYS}
    total = sum(scored.values())
    if any(type(v) is not int for v in sums.values()):
        problems.append(f"{where}: counts {sums} are not all integers")
    elif any(rec[key] != total for key in SCORED_KEYS):
        detail = " ".join(f"{key}={sums[key]}" for key in SCORED_KEYS)
        problems.append(f"{where}: per-clip scored sum {total} != {detail}")
    return scored


def check_rounds(label, round_recs, problems):
    """Round 1 is the reference; disagreements are flagged, the label is not pooled."""
    ref_path, ref = round_recs[0]

    def spec(r):
        return {k: r[k] for k in SPEC_KEYS if k in r}

    for path, rec in round_recs[1:]:
        diff = [
            name
            for name, got, want in (
                ("spec", spec(rec), spec(ref)),
                ("clips", rec.get("clips"), ref.get("clips")),
                ("val_iou", rec.get("val_iou"), ref.get("val_iou")),
                ("val_p10", rec.get("val_p10"), ref.get("val_p10")),
            )
            if got != want
        ]
        if diff:
            problems.append(f"{label}: {path} differs from {ref_path} on {', '.join(diff)}")


def row(label, recs):
    """Scores are identical across passes. Average only timing statistics."""
    first = recs[0]
    mean = statistics.fmean
    return dict(
        label=label,
        rounds=len(recs),
        val_iou=first["val_iou"],
        val_p10=first["val_p10"],
        mean_clip_iou=mean(c["iou"] for c in first["clips"].values()),
        detector_calls=first["detector_calls"],
        step_ms_mean=mean(r["step_ms_mean"] for r in recs),
        cpu_ms_per_frame=mean(r["cpu_cores_busy"] * r["ms_per_frame"] for r in recs),
        latency_ms_p95=mean(r["latency_ms_p95"] for r in recs),
        over_deadline_pct=100 * mean(r["frac_over_frame_interval"] for r in recs),
    )


def table(rows):
    heads = ("label", "rounds", *TABLE_KEYS)
    bodies = [[r["label"], str(r["rounds"])] + [f"{r[k]:.4g}" for k in TABLE_KEYS] for r in rows]
    widths = [max(map(len, col)) for col in zip(list(heads), *bodies)]
    lines = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(parts, widths)) + " |"
        for parts in (list(heads), ["-" * w for w in widths], *bodies)
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Summarize paced live-scheduler rounds as Markdown.")
    ap.add_argument("jsonl", nargs="+", help="one JSONL file per round (--details output)")
    args = ap.parse_args(argv)
    try:
        rounds = [load_round(p) for p in args.jsonl]
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    labels = set(rounds[0])
    for recs in rounds[1:]:
        if set(recs) != labels:
            print(f"error: label sets differ: {sorted(labels ^ set(recs))}", file=sys.stderr)
            return 1
    problems, scored_maps = [], set()
    for path, recs in zip(args.jsonl, rounds):
        for label, rec in recs.items():
            scored = check_record(rec, f"{label} in {path}", problems)
            if scored is not None:
                scored_maps.add(frozenset(scored.items()))
    if len(scored_maps) > 1:
        problems.append("labels/rounds disagree on per-clip frame counts (one clip set expected)")
    for label in sorted(labels):
        pairs = [(str(p), recs[label]) for p, recs in zip(args.jsonl, rounds)]
        check_rounds(label, pairs, problems)
    if problems:
        print("error: " + "; ".join(problems), file=sys.stderr)
        return 1
    print(table([row(label, [r[label] for r in rounds]) for label in sorted(labels)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
