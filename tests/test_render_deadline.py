"""Offline deadline replay: real chains, synthetic detections and policy decisions."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from keyframe_lab import motion_rescue, thumbnail
from keyframe_lab.refiner_lite import RefinerLite
from scripts import render_video as video


def test_deadline_plan_and_panels():
    panels = [video.parse_spec(s) for s in video.DEADLINE_PANELS]
    assert [p[1] for p in panels] == [
        "YOLO11m every frame",
        "Fixed + fast snap",
        "Anticipate + rescue",
    ]
    assert {p[3]["cache"] for p in panels} == {"yolo11m-seg_288x512_int8_npu@npu"}
    fixed, early = (p[0].spec for p in panels[1:])
    assert (fixed["label"], fixed["mode"], fixed["n"]) == ("Keyframe, fast snap", "eff", 3)
    assert early["label"] == "Anticipate sync, fast snap + rescue"
    assert early["mode"] == "refresh" and early["variant"] == "anticipate" and early["rescue"]
    assert fixed["snap_scale"] == early["snap_scale"] == 2
    assert video.parse_spec(video.NPU_PANELS[-1])[1] == "Keyframe"


@pytest.mark.parametrize("inject", [False, True])
def test_synchronous_trace(monkeypatch, inject):
    # Identical frames, distinct cache rows: only Anticipate sees the miss at 2.
    frames = np.zeros((7, 64, 96, 3), np.uint8)
    masks = np.zeros(frames.shape[:3], bool)
    masks[:, 16:48, 24:72] = True
    gt = masks.copy()
    gt[0] = False
    masks[2] = False
    cache = SimpleNamespace(masks=masks)
    monkeypatch.setattr(video.MaskCache, "load", lambda path: cache)
    monkeypatch.setattr(
        thumbnail.TreeEnsemble, "load", lambda path: SimpleNamespace(names=thumbnail.NAMES)
    )
    monkeypatch.setattr(thumbnail.ThumbnailPolicy, "decide", lambda self, im, age: (age == 2, 0))
    rescue = Mock(wraps=motion_rescue.rescue_step)
    monkeypatch.setattr(motion_rescue, "rescue_step", rescue)
    refiner = Mock(spec=[], side_effect=lambda frame, soft: soft)
    load = Mock(return_value=refiner)
    monkeypatch.setattr(RefinerLite, "load", load)
    panels = video.run_panels(
        video.DEADLINE_PANELS,
        frames,
        cache,
        None,
        gt,
        video.CostModel(0),
        {},
        Path("."),
        refiner if inject else None,
        skip_empty_gt=True,
    )
    assert load.call_count == (0 if inject else 2)
    assert refiner.call_count == 4 + 3
    assert rescue.call_count == 3
    for panel, keys in zip(panels, [list(range(7)), [0, 3, 6], [0, 2, 3, 5]], strict=True):
        assert panel.detector_calls == [int(t in keys) for t in range(7)]
        summary = video.panel_summary(panel, deadline=True)
        assert summary["detector_calls"] == len(keys)
        assert summary["trace"]["keyframes"] == keys
        assert summary["retry_frames"] == ([3] if panel is panels[-1] else [])
        expected = [video.iou(m, g) if g.any() else None for m, g in zip(panel.masks, gt)]
        assert summary["trace"]["iou"] == expected
        assert summary["mean_iou"] == np.mean(expected[1:])
        json.dumps(summary, allow_nan=False)
    assert not panels[-1].masks[2].any() and panels[-1].masks[3].any()
    assert "trace" not in video.panel_summary(panels[0])


def test_reject_incomplete_cache(monkeypatch):
    frames = np.zeros((2, 32, 48, 3), np.uint8)
    cache = SimpleNamespace(masks=np.zeros((1, 32, 48), bool))
    monkeypatch.setattr(video.MaskCache, "load", lambda path: cache)
    with pytest.raises(ValueError, match="masks"):
        video.run_panels(
            video.DEADLINE_PANELS, frames, cache, None, None, video.CostModel(0), {}, Path(".")
        )
