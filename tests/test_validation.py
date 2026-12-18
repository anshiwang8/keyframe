"""Cross-check the published measurements without requiring the laptop or video data."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
STUDY = DOCS / "validation"


def read_csv(name):
    with (STUDY / name).open() as f:
        return list(csv.DictReader(f))


def test_flow_order_and_recovery_records():
    original = read_csv("order-before.csv")
    fixed = read_csv("order-fixed.csv")
    assert [(c["seq"], c["frames"]) for c in original] == [(c["seq"], c["frames"]) for c in fixed]
    assert sum(int(c["changed_frames"]) for c in original) == 636
    assert sum(int(c["changed_frames"]) for c in fixed) == 0
    cuts = read_csv("recovery.cuts.csv")
    assert len(cuts) == 144
    assert all(c["retry_nonempty_frames"] == "0" for c in cuts)
    assert all(c["bridge_nonempty"] == "1" and int(c["bridge_pixels"]) > 0 for c in cuts)
    covered = [int(c["bridge_pixels"]) / int(c["frame_pixels"]) for c in cuts]
    assert round(100 * np.median(covered), 1) == 4.5
    backgrounds = read_csv("backgrounds.csv")
    assert len(backgrounds) == 20 and all(c["pixels"] == "0" for c in backgrounds)
    off, on = [json.loads(line) for line in (STUDY / "retry.jsonl").read_text().splitlines()]
    assert not off["retry_empty"] and on["retry_empty"]
    assert off["detector_calls"] + on["retries"] == on["detector_calls"]
    reverse = json.loads((STUDY / "reverse.jsonl").read_text())
    assert list(reverse["clips"]) == list(reversed(on["clips"]))
    assert reverse["clips"] == on["clips"]
    changed = {s for s, c in on["clips"].items() if c["val"] and c["iou"] != off["clips"][s]["iou"]}
    assert changed == {"motocross-jump"}


def test_battery_results_recompute_from_trace_and_clips():
    data = json.loads((STUDY / "energy.json").read_text())
    specs = json.loads((STUDY / "specs.json").read_text())
    meta = data["meta"]
    assert len(data["results"]) == len(specs) * meta["repeats"] == 12
    t, w = np.asarray(meta["battery_samples"]).T
    assert (np.diff(t) > 0).all() and (w > 0).all()
    start, end = meta["idle_window"][0]
    idle = w[(t >= start) & (t <= end)].mean()
    assert idle == pytest.approx(meta["idle_w"]["Battery discharge [W]"])
    for i, r in enumerate(data["results"]):
        rnd, position = divmod(i, len(specs))
        spec = specs[(rnd + position) % len(specs)]
        assert r["round"] == rnd + 1 and all(r[k] == v for k, v in spec.items())
        assert not r["plugged"] and not r["plugged_end"]
        assert r["battery_pct_end"] > 30 and r["max_sample_gap_s"] <= 1
        assert r["providers"][0] == "VitisAIExecutionProvider"
        if "refiner" in r:
            assert r["refiner_providers"][0] == "VitisAIExecutionProvider"
        # Recompute the means directly from the timestamps, independent of the logger.
        samples = [w[(t >= a) & (t <= b)] for a, b in r["windows"]]
        watts = np.concatenate(samples)
        assert len(watts) == r["samples"]
        assert watts.mean() == pytest.approx(r["power_w"])
        seconds = sum(b - a for a, b in r["windows"])
        factor = 1000 * seconds / r["frames"]
        assert r["mj_per_frame_gross"] == pytest.approx(factor * watts.mean())
        assert r["mj_per_frame"] == pytest.approx(factor * (watts.mean() - idle))
        clips = list(r["clips"].values())
        assert len(clips) == len(r["windows"]) == 36
        assert sum(c["detector_calls"] for c in clips) == r["detector_calls"]
        assert sum(len(c["retry_frames"]) for c in clips) == r["retries"]
        val = [c for c in clips if c["val"]]
        assert len(val) == 8
        for group, count, score in [(clips, 2410, "iou_davis"), (val, 476, "val_iou")]:
            assert sum(c["scored"] for c in group) == count
            iou = sum(c["iou"] * c["scored"] for c in group) / count
            assert iou == pytest.approx(r[score])


def test_battery_saving_is_robust_to_sensor_lag():
    data = json.loads((STUDY / "energy.json").read_text())
    t, w = np.asarray(data["meta"]["battery_samples"]).T

    def energy(run, shift):
        windows = np.array(run["windows"])
        lo = np.searchsorted(t, windows[:, 0] + shift)
        hi = np.searchsorted(t, windows[:, 1] + shift, side="right")
        power = np.concatenate([w[a:b] for a, b in zip(lo, hi)]).mean()
        return power * np.diff(windows, axis=1).sum() / run["frames"]

    runs = data["results"]
    key = [r for r in runs if r["label"] == "Keyframe"]
    raw = [r for r in runs if r["label"] == "YOLO11m every frame"]
    assert len(key) == len(raw) == 3
    assert all(energy(a, 0) < energy(b, 0) for a, b in zip(key, raw))
    saving = [
        1 - sum(energy(r, s) for r in key) / sum(energy(r, s) for r in raw) for s in range(13)
    ]
    assert round(100 * saving[0], 1) == 15.8
    assert (round(100 * min(saving), 1), round(100 * max(saving), 1)) == (15.2, 16.1)


def test_rendered_person_clips_match_live_int8_results():
    video = json.loads((DOCS / "video/keyframe.json").read_text())
    runs = json.loads((STUDY / "energy.json").read_text())["results"]
    matched = {r["label"]: r["clips"] for r in runs if r["round"] == 1}
    assert video["refiner"] == "INT8 NPU"
    for clip in video["clips"]:
        for name in ("YOLO11n every frame", "YOLO11m every frame", "Keyframe"):
            result = matched[name][clip["seq"]]
            assert clip[name]["detector_calls"] == result["detector_calls"]
            assert clip[name]["retry_frames"] == result["retry_frames"]
            assert clip[name]["mean_iou"] == pytest.approx(result["iou"], abs=1e-7)


def test_live_scheduler_split_and_baselines_match_published_validation():
    live = DOCS / "sched/live"
    plan = json.loads((live / "plan.json").read_text())
    prior = json.loads((STUDY / "energy.json").read_text())["results"]
    reference = {r["label"]: r["clips"] for r in prior if r["round"] == 1}
    for split, is_val in [("train", False), ("val", True)]:
        assert plan[split] == sorted(
            s for s, clip in reference["Keyframe"].items() if clip["val"] == is_val
        )
    fit = plan["fits"][0]
    triggers = {f"Learned train28 1/{n}": fit[f"target_1_{n}"]["tau"] for n in (3, 6)}
    assert triggers.keys() <= {s["label"] for s in plan["specs"]}
    for i in (1, 2, 3):
        rows = (live / f"round{i}.jsonl").read_text().splitlines()
        specs = plan["specs"] if i % 2 else plan["specs"][::-1]
        for row, spec in zip(rows, specs, strict=True):
            run = json.loads(row)
            assert all(run[k] == v for k, v in spec.items())
            assert sorted(run["clips"]) == plan["val"]
            label = run["label"]
            if label in reference:
                assert run["clips"] == {s: reference[label][s] for s in plan["val"]}
            if label in triggers:
                assert run["trigger_model"] == fit["model"]
                assert run["tau"] == triggers[label]


def test_uniform_npu_controls_match_learned_call_budgets():
    live = DOCS / "sched/live"
    measured = {
        r["label"]: r for r in map(json.loads, (live / "round1.jsonl").read_text().splitlines())
    }
    controls = list(map(json.loads, (live / "uniform_exact.jsonl").read_text().splitlines()))
    assert [r["detector_calls"] for r in controls] == [93, 188]
    for run in controls:
        target = measured[run["target_label"]]
        assert run["providers"][0] == run["refiner_providers"][0] == "VitisAIExecutionProvider"
        assert run["clips"].keys() == target["clips"].keys()
        assert run["detector_calls"] == target["detector_calls"]
        calls = frames = score = 0
        for name, clip in run["clips"].items():
            n = clip["scored"]
            assert n == target["clips"][name]["scored"]
            regular = [round(i * run["gap"]) for i in range(n) if round(i * run["gap"]) < n]
            assert sorted(regular + clip["retry_frames"]) == clip["keys"]
            calls += len(clip["keys"])
            frames += n
            score += clip["iou"] * n
        assert calls == run["detector_calls"]
        assert frames == 476
        assert score / frames == pytest.approx(run["val_iou"])
