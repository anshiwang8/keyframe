"""deadline_report aggregation: metrics over pooled observations, never averages of averages.

Synthetic records only (no DAVIS, no NPU): traces are hand-built so every expected
percentage, percentile and call rate below is a number worked out by hand here. By default
a record covers clip ``a`` (train) and clip ``b`` (val), 3 frames each, whose GT motion is
unknown (frame 0), slow (frame 1) and fast (frame 2).
"""

import json

import numpy as np
import pytest

from scripts.deadline_report import (
    DEADLINE,
    METRICS,
    STRATA,
    aggregate,
    calls_of,
    cross_check,
    load_traced,
    run_key,
    run_stack,
    select,
)


def motion(n=3):
    """GT motion of one clip of any length: frame 0 unknown (all/val only), the last frame
    fast, everything in between slow."""
    shift = np.zeros(n)
    change = np.zeros(n)
    shift[0], change[0] = np.nan, np.nan
    if n > 1:
        shift[-1], change[-1] = 20.0, 0.5
    return (shift, change)


def mot(n=3):
    """The standard 3-frame pattern: frame 1 slow, frame 2 fast."""
    return motion(n)


def clip_trace(n=3, lat=None, iou=None, keys=(0,), sched=1.0):
    """One clip's runner trace: n frames at 30 ms with a keyframe at frame 0 by default."""
    return {
        "iou": [0.5] * n if iou is None else list(iou),
        "latency_ms": [30.0] * n if lat is None else list(lat),
        "keyframes": list(keys),
        "scheduler_ms": [sched] * n,
    }


def rec(label="X", clips=None, **spec):
    """One runner-style record. ``clips`` maps a clip name to overrides: ``lat``, ``iou``,
    ``keys``, ``sched`` for the trace, ``calls`` (default len(keys)) and ``retries`` for
    the clip block, ``val`` for split membership. Extra kwargs are spec keys, written at
    the top level exactly as run_npu_async writes them. The default is clips a and b."""
    clips = {"a": {}, "b": {}} if clips is None else clips
    out = {}
    for seq, o in clips.items():
        trace = clip_trace(**{k: o[k] for k in ("lat", "iou", "keys", "sched") if k in o})
        out[seq] = {
            "val": o.get("val", seq == "b"),
            "scored": len(trace["iou"]),
            "iou": float(np.mean([v for v in trace["iou"] if v is not None])),
            "detector_calls": o.get("calls", len(o.get("keys", (0,)))),
            "retry_frames": list(o.get("retries", [])),
            "trace": trace,
        }
    return {"label": label, "clips": out, **spec}


def late_pct(values):
    """What the report must print for a pool of latencies: % strictly over 33.33 ms."""
    return round(100 * np.mean(np.asarray(values, float) > DEADLINE), 2)


def lat_of(*recs):
    """Every latency observation of every given record, in record then clip order."""
    return [v for r in recs for c in r["clips"].values() for v in c["trace"]["latency_ms"]]


def table(recs, mot_by=None, val=("b",)):
    """Rows the report would print, keyed by group then metric NAME. Default motions follow
    the standard pattern at each clip's own length (frame 0 unknown, last frame fast, the
    rest slow), so clips of unequal lengths need no special handling. The frames column must
    stay the unique frames of the GROUP in one run (observations divided by reps), never the
    pooled observation count, which the assertion below checks for the all group."""
    reps = len(recs)
    mot_by = mot_by or {s: motion(len(c["trace"]["iou"])) for s, c in recs[0]["clips"].items()}
    stack = run_stack(recs, mot_by, set(val))
    rows = dict(zip(STRATA, aggregate(stack, reps)))
    assert rows["all"][0] * reps == stack.shape[1], "duplicate inflation: frames != observations"
    return {
        g: dict(zip(("frames", "reps", "group", *METRICS[3:]), [r[0], reps, g, *r[1:]]))
        for g, r in rows.items()
    }


def test_pooled_observations_not_averages_of_averages():
    # One frame of one clip of one repeat misses the deadline. Averaged per frame across
    # repeats first (the old bug), that frame would sit under 33.33 ms and read 0% late.
    a = rec(clips={"a": {"lat": [40.0, 30.0, 30.0]}, "b": {}})
    b = rec()
    rows = table([a, b])
    pool = lat_of(a, b)  # 12 observations, exactly one over 33.33 ms
    assert rows["all"]["late_pct"] == late_pct(pool) == round(100 / 12, 2)
    assert rows["val"]["late_pct"] == 0.0  # the late frame is in train clip a, so val is clean
    assert rows["slow"]["late_pct"] == 0.0 and rows["fast"]["late_pct"] == 0.0  # frame 1, not 0
    # every frame of one repeat late, none of the other: half the observations miss
    c = rec(clips={"a": {"lat": [40.0] * 3}, "b": {"lat": [40.0] * 3}})
    rows = table([c, rec()])
    assert rows["all"]["late_pct"] == late_pct(lat_of(c, rec())) == 50.0
    assert rows["all"]["frames"] == 6 and rows["all"]["reps"] == 2  # no duplicate inflation


def test_p95_and_p10_over_the_same_pooled_observations():
    # Pooling changes p95: clip a's three late frames reach it while clip b's nine 30 ms
    # frames damp it. The val stratum (clip b only) would report 30.0 ms, under a deadline
    # the pooled run did miss.
    a = rec(
        clips={
            "a": {"lat": [40.0] * 3, "iou": [0.4, 0.7, 0.6], "keys": (0, 1, 2)},
            "b": {"lat": [30.0] * 3, "iou": [0.8] * 3},  # the val clip
        }
    )
    rows = table([a])
    assert rows["all"]["p95_ms"] == round(float(np.percentile([40.0] * 3 + [30.0] * 3, 95)), 2)
    assert rows["all"]["p95_ms"] > DEADLINE and rows["val"]["p95_ms"] == 30.0
    assert rows["all"]["late_pct"] == 50.0  # 3 late of 6 observations, pooled per frame
    # mean and p10 IoU come from the same pooled observations as p95 and late_pct
    pooled = [0.4, 0.7, 0.6, *[0.8] * 3]
    assert rows["all"]["iou"] == round(float(np.mean(pooled)), 5)
    assert rows["all"]["p10_iou"] == round(float(np.quantile(pooled, 0.1)), 5)
    # mean scheduler ms and mean calls per observation, fractional across reps by design.
    # Calls may differ per repeat only under a bounded wait, which also frees latency.
    r1 = rec(adopt_ms=15, clips={"a": {"keys": (0, 2)}, "b": {}})
    r1["clips"]["a"]["trace"]["scheduler_ms"] = [2.0] * 3  # scheduler cost is never guarded
    r2 = rec(adopt_ms=15, clips={"a": {}, "b": {"sched": 2.0, "lat": [31.0] * 3}})
    rows = table([r1, r2], val=("a", "b"))
    assert rows["all"]["calls_per_frame"] == round(5 / 12, 5)  # (3+1)+(1+1) calls, 12 obs
    assert rows["all"]["sched_ms"] == round((2 * 3 + 1 * 3 + 1 * 3 + 2 * 3) / 12, 4)


def test_per_group_unique_frames_and_calls_column():
    # Every group must report ITS OWN unique frame count, never the run's total (the all36
    # bug printed 2410 on the val rows too), and calls is the mean actual calls per run that
    # land in the group, fractional across reps by design.
    wide = {"keys": (0, 2), "calls": 2}  # a: keyframes on frame 0 and its fast frame 2
    r_hi = rec(adopt_ms=15, clips={"a": wide, "b": {}})  # 2 in a + 1 in b = 3 per run
    r_lo = rec(adopt_ms=15, clips={"a": {}, "b": {}})  # 1 + 1 = 2 per run: unequal is legal here
    rows = table([r_hi, r_lo], val=("b",))
    assert rows["all"]["frames"] == 6 and rows["val"]["frames"] == 3  # 12 obs / 2 reps = 6
    assert rows["slow"]["frames"] == 2 and rows["fast"]["frames"] == 2  # each clip's frames 1, 2
    assert rows["slow_val"]["frames"] == 1 and rows["fast_val"]["frames"] == 1  # clip b only
    assert rows["val"]["calls"] == round(2 / 2, 4)  # b's frame 0 holds 1 call in each run, mean 1.0
    assert rows["all"]["calls"] == round(5 / 2, 4)  # 3 + 2 calls per run, mean 2.5
    assert rows["all"]["calls_per_frame"] == round(5 / 12, 5)  # 5 obs-calls of 12 observations
    assert rows["slow"]["calls"] == 0.0  # no keyframe ever sits on a slow frame here
    # fast frames are a's frame 2 and b's frame 2: only r_hi keys a's, b's frame 2 never is
    assert rows["fast"]["calls"] == round(1 / 2, 4)


def test_run_key_splits_on_every_behaviour_changing_spec_key():
    base, one_clip = rec(), rec()
    del one_clip["clips"]["b"]
    for key, value in [
        ("deferred", True),
        ("adopt_ms", 15),
        ("adopt_ms", None),  # explicit null: a different code path than the missing key
        ("rescue", True),
        ("variant", "anticipate"),
        ("trigger_model", "runs/deadline/v1/iou.npz"),
        ("risk_model", "runs/deadline/risk.npz"),
        ("urgent", 25),
        ("tau", 0.3),
        ("refiner_device", "cpu"),
    ]:
        assert run_key(base) != run_key(rec(**{key: value})), key
    assert run_key(rec(adopt_ms=None)) != run_key(rec()), "explicit null must not merge"
    assert run_key(base) == run_key(rec()), "identical records are one identity"
    assert run_key(rec(label="Other")) == run_key(base), "label is not part of the identity"
    assert run_key(one_clip) != run_key(rec()), "clip set is part of the identity"
    less = rec()
    less["clips"]["a"]["trace"]["iou"][2] = None  # a differently-scored frame is a different run
    assert run_key(less) != run_key(base), "scored frames are part of the identity"


def test_bounded_variation_pools_without_splitting_or_warning(capsys):
    # Two bounded-wait runs whose late detections were adopted on different frames: keys,
    # retries, IoU and latency all differ frame by frame, yet they are one run group.
    r1 = rec(
        adopt_ms=15,
        clips={
            "a": {"lat": [30.0, 40.0, 30.0], "keys": (0, 1, 2)},
            "b": {"lat": [30.0, 30.0, 40.0], "keys": (0,)},
        },
    )
    r2 = rec(
        adopt_ms=15,
        clips={
            "a": {
                "lat": [40.0, 40.0, 30.0],
                "keys": (0, 1),
                "calls": 3,
                "retries": [1],
                "iou": [0.4, 0.7, 0.6],
            },
            "b": {"lat": [30.0, 30.0, 30.0], "keys": (0,)},
        },
    )
    assert run_key(r1) == run_key(r2), "different keys, IoU or retries under adopt_ms: one group"
    rows = table([r1, r2])
    pool = lat_of(r1, r2)  # [30,40,30, 30,30,40] + [40,40,30, 30,30,30]: 4 of 12 over
    assert rows["all"] == {
        "frames": 6,
        "reps": 2,
        "group": "all",
        "calls": 4.0,  # 3 + 1 calls in r1; 2 keyframes + 1 retry + 1 in r2
        "calls_per_frame": round(8 / 12, 5),  # the same 8 calls over 12 observations
        "iou": 0.51667,  # mean over the 12 scored observations of both runs
        "p10_iou": 0.5,  # the same pooled IoU observations
        "late_pct": 33.33,
        "p95_ms": round(float(np.percentile(pool, 95)), 2),
        "sched_ms": 1.0,
    }
    assert rows["all"]["late_pct"] == late_pct(pool)  # pooled, not a mean of percents
    assert rows["all"]["late_pct"] != (50.0 + 16.67) / 2  # what repeating means would give
    cross_check([r1, r2], run_stack([r1, r2], {s: mot(3) for s in ("a", "b")}, {"b"}), 6)
    assert "warning" not in capsys.readouterr().err  # timing variation is never a warning


def test_deterministic_repeat_guard_kept():
    mot_ab = {s: mot(3) for s in ("a", "b")}
    plain, explicit = rec(), rec(adopt_ms=None)  # both deterministic, so the guards stay on
    with pytest.raises(ValueError, match="deterministic"):  # a silent IoU change
        run_stack([plain, rec(clips={"a": {"iou": [0.5, 0.5, 0.6]}, "b": {}})], mot_ab, {"b"})
    with pytest.raises(ValueError, match="deterministic"):  # or a keyframe the trace moved
        run_stack(
            [explicit, rec(adopt_ms=None, clips={"a": {"keys": (0, 1)}, "b": {}})], mot_ab, {"b"}
        )
    ok = run_stack(
        [rec(adopt_ms=15), rec(adopt_ms=15, clips={"a": {"iou": [0.5, 0.5, 0.6]}, "b": {}})],
        mot_ab,
        {"b"},
    )
    assert ok.shape == (8, 12)  # the same variation pools instead of raising, under adopt_ms


def test_length_and_grouping_guards_even_under_a_bounded_wait():
    mot_ab = {s: mot(3) for s in ("a", "b")}
    good = rec(adopt_ms=15)
    with pytest.raises(ValueError, match="length"):  # one repeat lost frames (b kept full)
        run_stack(
            [good, rec(adopt_ms=15, clips={"a": {"lat": [30.0, 30.0]}, "b": {}})], mot_ab, {"b"}
        )
    # The GT grouping rows come from the input frames: swap clip a's slow/fast rows AND unscore
    # one of those frames and the two records describe different inputs: even with a scored row
    # in the stack, a fully-unscored frame's motion membership is invisible, so run_key and the
    # val/motion rows are the guards here, and both fire together.
    moved = dict(mot_ab)
    moved["a"] = (np.array([np.nan, 20.0, 0.0]), np.array([np.nan, 0.5, 0.0]))
    with pytest.raises(ValueError, match="grouping"):  # even though adopt_ms tolerates lag
        run_stack(
            [good, rec(adopt_ms=15, clips={"a": {"iou": [0.5, 0.5, None]}, "b": {}})], moved, {"b"}
        )

    # A repeat that lost one scored frame is a DIFFERENT run: run_key splits on the scored
    # count, and forcing them together splits on the stack's scored row, even under adopt_ms.
    differing = rec(adopt_ms=15, clips={"a": {"iou": [None, 0.5, 0.5]}, "b": {}})
    assert run_key(good) != run_key(differing), "a differently-scored clip set is not a repeat"
    with pytest.raises(ValueError, match="grouping"):
        run_stack(
            [
                good,
                rec(
                    adopt_ms=15,
                    clips={"a": {"lat": [30.0, 40.0, 30.0], "iou": [None, 0.5, 0.5]}, "b": {}},
                ),
            ],
            mot_ab,
            {"b"},
        )
    rows = table([good, rec(adopt_ms=15, clips={"a": {"lat": [20.0, 40.0, 30.0]}, "b": {}})])
    pool = [30.0] * 9 + [20.0, 40.0, 30.0]  # repeat 1 all 30, repeat 2's clip a varies
    assert rows["all"]["late_pct"] == late_pct(pool) == 8.33  # 1 late of 12, pooled
    assert rows["all"]["p95_ms"] == round(float(np.percentile(pool, 95)), 2)


def test_cross_check_uses_per_record_totals_never_group_means(capsys):
    mot_ab = {s: motion(3) for s in ("a", "b")}
    # Two bounded-wait records with genuinely UNEQUAL per-record totals (4 vs 2 calls): the
    # old code compared each record to the group mean 3.0 and warned on both (the all36
    # 816.5 vs 817 spam). cross_check now compares each record's claimed totals against the
    # pooled stack, never against a per-record mean, so unequal totals stay silent; a record
    # claiming calls the pooled stack never carried still warns.
    r_hi = rec(adopt_ms=15, clips={"a": {"keys": (0, 1)}, "b": {}})  # 2 + 2 = 4 calls
    r_lo = rec(adopt_ms=15)  # 1 + 1 = 2 calls
    with pytest.raises(ValueError, match="cannot place"):  # one keyframe, three claimed calls
        run_stack(
            [rec(adopt_ms=15), rec(adopt_ms=15, clips={"a": {"calls": 3}, "b": {}})], mot_ab, {"b"}
        )
    # cross_check itself never recomputes calls_of (which would crash on an unplottable record
    # before anyone sees a word): it compares each record's CLAIMED totals to the pooled stack,
    # so a record claiming calls the pooled stack never carried gets the warning. r_hi (4 calls)
    # and r_lo (2) are both under the pooled ceiling of 12 with scored matching: silent.
    liar = rec(adopt_ms=15, clips={"a": {"keys": (0,), "calls": 9}, "b": {}})  # claims 10
    cross_check([r_hi, r_lo], run_stack([r_hi, r_lo], mot_ab, {"b"}), 6)  # pooled: 4+2 calls
    assert "warning" not in capsys.readouterr().err  # unequal but self-consistent: silent
    cross_check([liar], run_stack([r_lo], mot_ab, {"b"}), 6)  # claims 10, pooled carries 2
    err = capsys.readouterr().err
    assert "warning" in err and "totals (6, 6, 10)" in err  # its OWN claim the stack denies
    cross_check([rec()], run_stack([rec()], mot_ab, {"b"}), 5)  # frames 5 != the run's own 6
    assert "totals (6," in capsys.readouterr().err


def test_unsupported_modes_are_filtered(tmp_path):
    good, tiny, async_ = rec(), rec(mode="tiny"), rec(mode="async")
    for clip in tiny["clips"].values():  # run_npu_async records no calls for these modes
        del clip["detector_calls"]
    for clip in async_["clips"].values():
        del clip["detector_calls"]
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (good, tiny, async_, good)), encoding="utf-8")
    recs = load_traced([path])  # must not crash, must keep only the countable records
    assert len(recs) == 2 and all("detector_calls" in c for r in recs for c in r["clips"].values())


def test_load_traced_and_row_plumbing(tmp_path):
    good, thin = rec(), rec()
    for clip in thin["clips"].values():
        del clip["trace"]["scheduler_ms"]
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (good, thin, {}, good)), encoding="utf-8")
    recs = load_traced([path])
    assert len(recs) == 2 and all(r["_src"] == str(path) for r in recs)
    stack = run_stack([good, good], {s: mot(3) for s in ("a", "b")}, {"b"})
    assert select(stack, "val").tolist() == [False] * 3 * 2 + [True] * 3 * 2  # clips per repeat
    assert select(stack, "fast").sum() == stack.shape[1] // 3  # frame 2 of every clip, repeat
    assert select(stack, "slow").sum() == stack.shape[1] // 3  # frame 1 of every clip, repeat
    assert np.array_equal(select(stack, "all"), np.ones(stack.shape[1], bool))
    assert calls_of({"keyframes": [0, 3]}, 5, [3], 3).tolist() == [1, 0, 0, 2, 0]  # retry at 3
