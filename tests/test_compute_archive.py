"""The table in docs/compute/README.md, recomputed from the archived benchmark traces."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
# label: val IoU, calls, step ms, CPU ms per frame, p95 latency, late %
TABLE = {
    "YOLO11n every frame, lean export": (0.7380, 2410, 17.39, 11.39, 20.5, 0.02),
    "YOLO11m every frame, lean export": (0.8023, 2410, 23.90, 14.65, 27.0, 0.12),
    "Keyframe accurate": (0.8118, 817, 16.92, 12.87, 29.9, 0.12),
    "Keyframe balanced": (0.8011, 822, 14.72, 10.44, 28.5, 0.08),
    "Keyframe fast": (0.7815, 615, 12.90, 9.47, 28.3, 0.10),
}


@pytest.fixture(scope="module")
def runs():
    root = DOCS / "compute/all36"
    return [
        [json.loads(line) for line in (root / f"round{n}.jsonl").read_text().splitlines()]
        for n in (1, 2)
    ]


def test_passes_are_complete_and_in_opposite_orders(runs):
    plan = json.loads((DOCS / "compute/all36/plan.json").read_text())
    labels = [s["label"] for s in plan["specs"]]
    assert [r["label"] for r in runs[0]] == labels
    assert [r["label"] for r in runs[1]] == labels[::-1]
    for r in runs[0] + runs[1]:
        assert r["frames"] == 2410 and r["val_frames"] == 476
        assert r["providers"][0] == "VitisAIExecutionProvider"
    load = [json.loads(x) for x in (DOCS / "compute/all36/load.jsonl").read_text().splitlines()]
    accepted = [(x["round"], x["run"]) for x in load if x["other_cores"] <= 1.0]
    assert sorted(accepted) == [(i, j) for i in (1, 2) for j in range(1, len(labels) + 1)]


def test_table_matches_the_traces(runs):
    for label, (iou, calls, step, cpu, p95, late) in TABLE.items():
        both = [next(r for r in rows if r["label"] == label) for rows in runs]
        for r in both:
            val = [v for c in r["clips"].values() if c["val"] for v in c["trace"]["iou"]]
            assert np.mean(val) == pytest.approx(iou, abs=6e-5)
            assert sum(c["detector_calls"] for c in r["clips"].values()) == calls
        lat = np.concatenate([c["trace"]["latency_ms"] for r in both for c in r["clips"].values()])
        assert np.percentile(lat, 95) == pytest.approx(p95, abs=0.05)
        assert 100 * np.mean(lat > 1000 / 30) == pytest.approx(late, abs=0.006)
        assert np.mean([r["step_ms_mean"] for r in both]) == pytest.approx(step, abs=0.006)
        used = np.mean([r["cpu_cores_busy"] * r["ms_per_frame"] for r in both])
        assert used == pytest.approx(cpu, abs=0.006)


def test_keyframe_uses_less_cpu_than_the_small_model_in_every_pass(runs):
    for rows in runs:
        cpu = {r["label"]: r["cpu_cores_busy"] * r["ms_per_frame"] for r in rows}
        small = cpu["YOLO11n every frame, lean export"]
        assert max(cpu["Keyframe balanced"], cpu["Keyframe fast"]) < small


def test_drone_table_matches_the_per_clip_results():
    with (DOCS / "drone/per_clip.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["part"] == "held-out"]
    want = {
        "full1 (YOLO11n)": (80.1, 12.9, 1.00),
        "full1": (89.3, 7.7, 1.00),
        "full3": (87.9, 8.9, 0.48),
        "zoom3 (YOLO11n)": (91.4, 5.3, 0.48),
        "zoom1 (YOLO11n)": (92.9, 2.6, 1.00),
        "zoom1": (96.7, 1.3, 1.00),
        "zoom6": (93.6, 3.6, 0.34),
        "zoom3": (95.2, 2.5, 0.46),
    }
    for setting, (on, lost, calls) in want.items():
        mine = [r for r in rows if r["setting"] == setting]
        assert len(mine) == 31 and sum(int(r["frames"]) for r in mine) == 30691
        mean = {
            k: np.mean([float(r[k]) for r in mine])
            for k in ("on_target", "lost", "calls_per_frame")
        }
        assert 100 * mean["on_target"] == pytest.approx(on, abs=0.06)
        assert 100 * mean["lost"] == pytest.approx(lost, abs=0.06)
        assert mean["calls_per_frame"] == pytest.approx(calls, abs=0.006)
