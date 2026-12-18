"""Offline checks of the archived deadline runs against docs/sched/deadline/README.md.

Only the committed archives under docs/sched/deadline are read (no DAVIS, models, NPU
or runs/). Verifies the headline rows: 36 clips, 2,410 frames of which 476 validate,
VitisAI as the primary execution provider, a reversed second pass, every recorded spec
key, trace lengths, per-clip keyframes equal to detector calls, and pooled late %/p95
plus validation IoU recomputed from the raw traces (the 1000/30 ms deadline applies to
every frame before any pooling, never to per-pass averages).
"""

import json
from pathlib import Path

import numpy as np
import pytest

ARCH = Path(__file__).resolve().parents[1] / "docs" / "sched" / "deadline"
DEADLINE_MS = 1000.0 / 30.0
TRACE_KEYS = ("iou", "latency_ms", "scheduler_ms", "wait_ms", "detect_ms", "lag")
VAL8 = {
    "bike-packing",
    "horsejump-high",
    "lab-coat",
    "loading",
    "motocross-jump",
    "paragliding-launch",
    "parkour",
    "shooting",
}
# label, calls, pooled late %, pooled p95 ms, val IoU (README tables, 2026-12-17/18).
HEADLINE = {
    "all36_bestperf": [
        ("Keyframe", 822, 5.44, 33.52, 0.8036),
        ("Keyframe, fast snap", 822, 0.06, 29.51, 0.8035),
        ("Anticipate sync", 817, 5.35, 33.55, 0.8106),
        ("Anticipate sync, fast snap", 817, 0.23, 29.71, 0.8104),
        ("Anticipate sync, fast snap + rescue", 817, 0.19, 29.78, 0.8122),
        ("Compact, bounded wait", 597, 0.27, 20.65, 0.7728),
        ("Compact, bounded wait, fast snap", 597, 0.00, 17.67, 0.7720),
        ("Delay-aware Compact, bounded wait", 610, 0.39, 21.36, 0.7727),
        ("YOLO11n every frame", 2410, 0.00, 17.68, 0.7380),
        ("YOLO11m every frame", 2410, 0.00, 27.54, 0.8024),
    ],
    "all36_slownpu": [
        ("Keyframe, NPU padded to 35 ms", 822, 34.69, 44.90, 0.8036),
        ("Anticipate sync + fast snap + rescue, NPU 35 ms", 817, 33.90, 40.78, 0.8122),
        ("Auto, NPU padded to 35 ms", 817, 2.28, 19.72, 0.7924),
        ("Compact bounded, NPU 35 ms", 597, 2.16, 18.92, 0.7720),
        # README lists this row as ".8069 / .8068": the two passes differ, so the
        # published figure is their mean and any value in [.8068, .8069] is accepted.
        ("Auto: Anticipate + fast snap + rescue", 817, 0.02, 28.87, 0.80685),
    ],
}
STUDIES = list(HEADLINE)
PASS_SPREAD = {"Auto: Anticipate + fast snap + rescue": 5e-5}


def read_jsonl(study, name):
    with (ARCH / study / name).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.fixture(scope="module")
def rounds():
    return {s: {n: read_jsonl(s, f"round{n}.jsonl") for n in (1, 2)} for s in STUDIES}


def pooled(recs):
    """Pool every raw observation of both passes: no averaging before thresholding."""
    obs = [v for r in recs for c in r["clips"].values() for v in c["trace"]["latency_ms"]]
    pool = np.array(obs)
    return 100.0 * np.mean(pool > DEADLINE_MS), float(np.percentile(pool, 95))


def val_iou(rec):
    """Validation IoU recomputed from the val clip traces, frame weighted."""
    values = [v for c in rec["clips"].values() if c["val"] for v in c["trace"]["iou"]]
    assert len(values) == 476
    return float(np.mean(values))


@pytest.mark.parametrize("study", STUDIES)
def test_plan_passes_and_traces(rounds, study):
    plan = json.loads((ARCH / study / "plan.json").read_text(encoding="utf-8"))
    assert len(plan["seqs"]) == len(set(plan["seqs"])) == 36
    specs = {s["label"]: s for s in plan["specs"]}
    by_pass = {n: [r["label"] for r in rounds[study][n]] for n in (1, 2)}
    assert by_pass[1] == [s["label"] for s in plan["specs"]]
    assert by_pass[2] == list(reversed(by_pass[1]))
    for rec in rounds[study][1] + rounds[study][2]:
        spec = specs[rec["label"]]
        assert all(rec[key] == value for key, value in spec.items())
        assert rec["providers"][0] == "VitisAIExecutionProvider"
        if spec.get("refiner_device") == "npu":
            assert rec["refiner_providers"][0] == "VitisAIExecutionProvider"
        assert rec["device"] == "npu"
        assert rec["frames"] == rec["scored_frames"] == 2410
        assert rec["val_frames"] == 476
        assert set(rec["clips"]) == set(plan["seqs"])
        assert {k for k, c in rec["clips"].items() if c["val"]} == VAL8
        assert sum(c["scored"] for c in rec["clips"].values()) == 2410
        for clip in rec["clips"].values():
            for key in TRACE_KEYS:
                assert len(clip["trace"][key]) == clip["scored"]


@pytest.mark.parametrize("study", STUDIES)
def test_headline_rows(rounds, study):
    both = rounds[study][1] + rounds[study][2]
    for label, calls, late, p95, iou in HEADLINE[study]:
        recs = [r for r in both if r["label"] == label]
        assert len(recs) == 2
        assert pooled(recs) == pytest.approx((late, p95), abs=0.005)
        for rec in recs:
            assert rec["val_iou"] == pytest.approx(val_iou(rec), abs=1e-9)
            assert rec["val_iou"] == pytest.approx(iou, abs=PASS_SPREAD.get(label, 5e-5))
            for name, clip in rec["clips"].items():
                # Count submissions, not when their results were adopted.
                assert len(clip["trace"]["keyframes"]) == clip["detector_calls"], name
            assert rec["detector_calls"] == sum(c["detector_calls"] for c in rec["clips"].values())
            assert rec["detector_calls"] == calls


@pytest.mark.parametrize("study,discards", [("all36_bestperf", 5), ("all36_slownpu", 0)])
def test_load_log_accepts_each_position_once(rounds, study, discards):
    rows = read_jsonl(study, "load.jsonl")
    n_runs = len(rounds[study][1])
    positions = {(r["round"], r["run"]) for r in rows}
    assert positions == {(rd, n) for rd in (1, 2) for n in range(1, n_runs + 1)}
    assert len(rows) == 2 * n_runs + discards
    assert sum(r["other_cores"] > 1.0 for r in rows) == discards
    for pos in positions:
        attempts = [r for r in rows if (r["round"], r["run"]) == pos]
        assert sum(r["other_cores"] <= 1.0 for r in attempts) == 1
