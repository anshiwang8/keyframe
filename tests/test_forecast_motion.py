import json
import sys

import numpy as np
import pytest

from scripts import forecast_motion as fm


def track(xs, pid=1, ids=None, w=120):
    """Five-frame GT with a 10x10 object at integer x per frame (None = absent)."""
    ids = np.zeros((len(xs), 30, w), np.uint8) if ids is None else ids
    for i, x in enumerate(xs):
        if x is not None:
            ids[i, 10:20, x : x + 10] = pid
    return ids


CASES = [([5, 3, 8, 8], 1), ([2, 2, 9, 9], 1), ([5, 5, 8, 8], 0), ([3, 3, 7, 8], 0),
         ([10, 10, 10, 10], 0), ([9, 9, 1, 1], 0)]  # fmt: skip


@pytest.mark.parametrize("steps,label", CASES)
def test_label_boundaries(steps, label):
    y = fm.labels(track(list(np.cumsum([2, *steps]))), [1])
    assert y.tolist() == [-1, -1, label, -1, -1]  # only t=2 has a full t-2..t+2 window


def test_missing_frame_and_id_switch_are_ineligible():
    assert fm.labels(track([0, 5, 10, 30, None]), [1])[2] == -1
    # one person leaves, another arrives far away
    switch = track([None, None, None, 80, 100], pid=2, ids=track([0, 0, 0, None, None]))
    assert fm.labels(switch, [1, 2])[2] == -1
    slow = track([50, 51, 52, 53, 54], pid=3, ids=switch.copy())
    assert fm.labels(slow, [1, 2, 3])[2] == 0  # union centroid would jump; per-ID does not
    assert fm.labels(slow, [1, 2])[2] == -1  # non-person IDs are ignored


def clip(n=10, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (60, 100), np.uint8)
    thumbs = [np.roll(base, i, axis=1) for i in range(n)]
    masks = np.zeros((n, 480, 800), bool)
    masks[:, 100:300, 200:500] = True
    return thumbs, masks


def test_features_are_causal_including_masks():
    thumbs, masks = clip()
    for t in range(2, 10):
        full = fm.features(thumbs, masks, t)
        assert np.array_equal(full, fm.features(thumbs[: t + 1], masks[:t], t))
        noisy_t = thumbs[: t + 1] + [np.zeros_like(x) for x in thumbs[t + 1 :]]
        noisy_m = np.concatenate([masks[:t], ~masks[t:]])
        assert np.array_equal(full, fm.features(noisy_t, noisy_m, t))
        assert full[fm.FEATURES.index("age")] == t - 3 * ((t - 1) // 3)
    with pytest.raises(ValueError):
        fm.features(thumbs, masks, 1)


def test_flow_is_in_original_pixels_and_empty_region_falls_back():
    thumbs, masks = clip()
    f = dict(zip(fm.FEATURES, fm.features(thumbs, masks, 4)))
    assert f["r_med_dx"] == pytest.approx(8, abs=0.5) and abs(f["r_med_dy"]) < 0.5
    assert 0 < f["area"] < 1
    e = dict(zip(fm.FEATURES, fm.features(thumbs, np.zeros_like(masks), 4)))
    assert e["area"] == 0 and all(e[f"r_{s}"] == e[f"g_{s}"] for s in fm.STATS)


def synth(clips, n=60, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n * len(clips), len(fm.FEATURES)))
    y = (X[:, 0] + 0.3 * rng.normal(size=len(X)) > 1).astype(int)
    return {"X": X, "y": y, "t": np.tile(np.arange(n), len(clips)), "clip": np.repeat(clips, n)}


def test_folds_and_thresholds_use_training_scores_only():
    train, val = synth([f"c{i}" for i in range(8)]), synth(["v0", "v1"])
    col = fm.FEATURES.index("r_speed_p90")
    train["X"][train["clip"] == "c1", col] += 100  # c1, c5 share fold 1: no fold-mate inflates
    val["X"][:, col] = 1e6  # every val row is above the train threshold
    score, alarm = fm.evaluate(train, val, {})
    a = alarm["train"]["region_p90"]
    assert a[train["clip"] == "c1"].all() and alarm["val"]["region_p90"].all()
    assert 0.05 < a[train["clip"] == "c5"].mean() < 0.2
    with pytest.raises(ValueError):
        fm.evaluate(train, synth(["c3"]), {})


def test_learned_models_and_outputs(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    from sklearn.metrics import average_precision_score as ap

    s, y = np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.1]), np.array([1, 0, 1, 1, 0, 1])
    assert fm.average_precision(y, s) == pytest.approx(ap(y, s))
    data = {"train": synth([f"c{i}" for i in range(8)]), "val": synth(["v0", "v1"], seed=1)}
    monkeypatch.setattr(fm, "clips", lambda: (sorted(set(data["train"]["clip"])), ["v0", "v1"]))
    monkeypatch.setattr(fm, "stack", lambda names: data["val" if names[0] == "v0" else "train"])
    monkeypatch.setattr(fm, "BOOT", 50)
    rng = np.random.default_rng(2)
    y = np.zeros(10, np.int8)
    y[4] = 1
    thumbs = [rng.integers(0, 255, (12, 16), dtype=np.uint8) for _ in range(10)]
    masks = [np.zeros((96, 128), bool)] * 10
    monkeypatch.setattr(fm, "clip_inputs", lambda seq: (y, thumbs, masks))
    opp = tmp_path / "opportunities.csv"
    opp.write_text(
        "clip,t,phase,scheduled_frame,advanced_frame,delta_iou_sum,extra_now_delta\n"
        "v0,4,1,6,5,0.5,0.2\nv0,7,0,9,8,-0.25,0.0\nv1,4,1,6,5,0.1,0.4\nother,4,1,6,5,9,9\n"
    )
    fm.main(["--out", str(tmp_path), "--opportunities", str(opp)])
    out = json.loads((tmp_path / "summary.json").read_text())
    assert out["val"]["eligible"] == 120 and out["skipped"] == []
    assert out["val"]["methods"]["logistic"]["ap"] > 0.8
    assert out["val"]["methods"]["hgb"]["ap"] > 0.7
    assert set(out["val"]["ap_minus_region_p90_ci95"]) == {"region_p90_change", "logistic", "hgb"}
    header = (tmp_path / "scores.csv").read_text().splitlines()[0].split(",")
    assert header[:4] == ["clip", "t", "split", "label"] and "hgb_alarm" in header
    d = out["decision"]  # 2 clips x 10 frames; moving spans 2 passes, extra calls 1 schedule
    move, extra = d["move_earlier"], d["extra_call_now"]
    assert d["opportunities"] == 3
    assert move["always"] == {"selected": 3, "helped": 2, "gain": 0.00875, "p_random": None}
    assert move["hindsight"]["gain"] == move["gt_speedup"]["gain"] == 0.015
    assert extra["always"]["gain"] == extra["hindsight"]["gain"] == 0.03
    gt = extra["gt_speedup"]  # 1 of the 3 random pairs sums to the selected 0.6
    assert (gt["selected"], gt["helped"], gt["gain"]) == (2, 2, 0.03)
    assert 0.1 < gt["p_random"] < 0.6
    header = (tmp_path / "decisions.csv").read_text().splitlines()[0].split(",")
    assert header[4:6] == ["move_earlier", "extra_call_now"] and "hgb" in header


def test_models_skipped_without_sklearn(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.delitem(sys.modules, "sklearn.ensemble", raising=False)
    assert fm.make_models() == {}
