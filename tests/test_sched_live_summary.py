"""Unit tests for scripts/sched_live_summary.py: synthetic records in the run_npu_async --details schema."""

import contextlib
import io
import json

import pytest

from scripts import sched_live_summary as m

NPU = "VitisAIExecutionProvider"
CLIPS = {
    "bike-packing": {
        "val": True,
        "scored": 10,
        "iou": 0.8,
        "detector_calls": 5,
        "retry_frames": [],
    },
    "parkour": {"val": True, "scored": 20, "iou": 0.4, "detector_calls": 8, "retry_frames": []},
}


def rec(label="L", **over):
    """Synthetic paced eff record: 30 frames, all scored, 13 detector calls, no retries."""
    base = {
        "label": label,
        "mode": "eff",
        "n": 3,
        "heavy": "w.onnx",
        "device": "npu",
        "causal": True,
        "pace_fps": 30,
        "trigger_model": "t.npz",
        "frames": 30,
        "scored_frames": 30,
        "val_frames": 30,
        "clips": json.loads(json.dumps(CLIPS)),
        "detector_calls": 13,
        "retries": 0,
        "val_iou": 16 / 30,
        "val_p10": 0.35,
        "cpu_cores_busy": 2.0,
        "ms_per_frame": 10.0,
        "step_ms_mean": 5.0,
        "latency_ms_p95": 40.0,
        "frac_over_frame_interval": 0.02,
        "providers": [NPU, "CPUExecutionProvider"],
    }
    base.update(over)
    return base


def write(path, *recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return path


def run(*paths):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = m.main([str(p) for p in paths])
    return rc, out.getvalue(), err.getvalue()


def cells(out):
    return [[c.strip() for c in line.split("|")[1:-1]] for line in out.splitlines()]


def test_missing_deadline_metrics_cannot_silently_bias_averages(tmp_path):
    unpaced = rec("Every frame")
    del unpaced["frac_over_frame_interval"]
    del unpaced["latency_ms_p95"]
    rc, out, err = run(write(tmp_path / "r1.jsonl", unpaced))
    assert rc == 1 and out == "" and "frac_over_frame_interval" in err


def test_clean_rounds_print_table_with_stored_iou(tmp_path):
    r1, r2 = rec(), rec(step_ms_mean=5.0, latency_ms_p95=40.0)
    r2["ms_per_frame"], r2["step_ms_mean"] = 20.0, 7.0  # timings may differ
    rc, out, err = run(write(tmp_path / "r1.jsonl", r1), write(tmp_path / "r2.jsonl", r2))
    assert rc == 0 and err == ""
    rows = cells(out)
    assert rows[0] == ["label", "rounds", *m.TABLE_KEYS] and set(rows[1][0]) == {"-"}
    # stored val_iou/val_p10 verbatim; cpu ms/frame 2*10 and 2*20 averaged; 0.02 -> 2%
    assert rows[2] == ["L", "2", "0.5333", "0.6", "0.35", "13", "6", "30", "40", "2"]


def test_empty_file_is_rejected(tmp_path):
    rc, out, err = run(write(tmp_path / "r1.jsonl"))
    assert rc == 1 and "no records" in err and out == ""


def test_duplicate_and_missing_labels_are_rejected(tmp_path):
    rc, _, err = run(write(tmp_path / "a.jsonl", rec(), rec()))
    assert rc == 1 and "duplicate label" in err
    rc, _, err = run(
        write(tmp_path / "a.jsonl", rec(), rec("B")), write(tmp_path / "b.jsonl", rec())
    )
    assert rc == 1 and "label sets differ" in err and "'B'" in err


@pytest.mark.parametrize(
    ("patch", "needle"),
    [
        ({"mode": "async"}, "mode 'async' not in"),
        ({"scored_frames": 29}, "per-clip scored sum 30 != frames=30"),
        ({"val_frames": 28}, "per-clip scored sum 30 !="),
        ({"providers": ["CPUExecutionProvider", NPU]}, "detector provider is"),
    ],
)
def test_record_invariants_fail_closed(tmp_path, patch, needle):
    """Nothing crashes, whatever a field holds: a bad record exits 1 with a diagnostic."""
    write(tmp_path / "r1.jsonl", rec(**patch))
    rc, out, err = run(tmp_path / "r1.jsonl")
    assert rc == 1 and needle in err and out == ""


def test_retries_count_must_match_per_clip_lists(tmp_path):
    write(tmp_path / "r1.jsonl", rec(retries=3))  # per-clip retry lists are all empty
    rc, out, err = run(tmp_path / "r1.jsonl")
    assert rc == 1 and "retries says 3, per-clip lists hold 0" in err and out == ""


@pytest.mark.parametrize("patch", [{"val_iou": None}, {"frac_over_frame_interval": None}])
def test_non_numeric_fields_diagnose_instead_of_crashing(tmp_path, patch):
    write(tmp_path / "r1.jsonl", rec(**patch))
    rc, out, err = run(tmp_path / "r1.jsonl")
    assert rc == 1 and "Traceback" not in err and out == ""


def test_refiner_requires_npu_first_refiner_providers(tmp_path):
    write(tmp_path / "r1.jsonl", rec(refiner="r.onnx"))  # refiner set, no refiner_providers
    rc, _, err = run(tmp_path / "r1.jsonl")
    assert rc == 1 and "refiner provider is None" in err
    write(
        tmp_path / "r1.jsonl",
        rec(refiner="r.onnx", refiner_providers=[NPU, "CPUExecutionProvider"]),
    )
    assert run(tmp_path / "r1.jsonl")[0] == 0


def test_per_clip_calls_must_sum(tmp_path):
    bad = rec()
    bad["clips"]["parkour"]["detector_calls"] = 9  # sum 14 != 13
    rc, _, err = run(write(tmp_path / "r1.jsonl", bad))
    assert rc == 1 and "detector_calls sum to 14, record says 13" in err


def test_non_val_or_unscored_clip_is_flagged(tmp_path):
    bad = rec()
    bad["clips"]["parkour"].update(val=False, scored=0, iou=None)
    rc, _, err = run(write(tmp_path / "r1.jsonl", bad))
    assert rc == 1 and "parkour: not a val clip" in err and "parkour: no scored frames" in err


def test_labels_must_share_one_scored_map(tmp_path):
    other = rec("Other")
    other["clips"]["parkour"]["scored"] = 21
    other["frames"] = other["scored_frames"] = other["val_frames"] = 31
    rc, _, err = run(write(tmp_path / "r1.jsonl", rec(), other))
    assert rc == 1 and "per-clip frame counts" in err


def test_rounds_disagreeing_on_scores_spec_or_clips_are_flagged(tmp_path):
    r1, r2 = rec(), rec()
    r2["val_p10"] = 0.36  # stored frame-level p10 must match across rounds
    r3 = rec("M", trigger_model="other.npz")  # spec includes trigger_model
    r4 = rec("M")
    r4["clips"]["bike-packing"]["retry_frames"] = [16]  # clip dicts compared whole
    write(tmp_path / "a.jsonl", r1, r3)
    write(tmp_path / "b.jsonl", r2, r4)
    rc, out, err = run(tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    assert rc == 1 and out == ""
    assert "L:" in err and "val_p10" in err and "M:" in err and "spec, clips" in err
