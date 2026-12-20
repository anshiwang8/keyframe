"""Deadline-mode contract: causal input, real calls, no propagation across clips."""

import cv2
import numpy as np
import pytest

from keyframe_lab.eff import EffChained, EffPipeline
from keyframe_lab.models import SegResult
from keyframe_lab.thumbnail import Scene, ThumbnailPolicy, should_fire, small_mask, thumbnail


def clip(n=12):
    rng = np.random.default_rng(77)
    frame = rng.integers(0, 255, size=(96, 128, 3), dtype=np.uint8)
    return [np.roll(frame, i, axis=1) for i in range(n)]


def mask():
    m = np.zeros((96, 128), bool)
    m[20:80, 22:92] = True
    return m


def test_static_and_fast_guards():
    image = thumbnail(cv2.cvtColor(clip(1)[0], cv2.COLOR_BGR2GRAY))
    region = small_mask(mask().astype(np.float32), image.shape)
    fx = Scene(image, region)
    for age in range(1, 12):
        x = fx.features(image, image, age)
        assert not should_fire(x, 1, 0, "anticipate")
    changed = np.full_like(image, 255)
    assert should_fire(fx.features(changed, image, 1), -1, 0, "anticipate")
    # Sustained motion (27 grey levels per frame in the mask region): one frame is not
    # enough to refresh, but the drift limit fires at age 2 even when the tree would not.
    fx = Scene(image, region)
    step1, step2 = image + 27, image + 54
    assert not should_fire(fx.features(step1, image, 1), -1, 0, "anticipate")
    assert should_fire(fx.features(step2, step1, 2), -1, 0, "anticipate")
    # Returning to the keyframe's appearance counts as static again.
    assert not should_fire(fx.features(image, step2, 3), -1, 0, "anticipate")


def test_empty_mask_features_finite():
    img = np.full((40, 50), 120, np.uint8)
    x = Scene(img, np.zeros_like(img)).features(img, img, 1)
    assert np.isfinite(x).all()


def fixed():
    return EffChained(3, retry_empty=True, snap=1e-3, snap_r=8, snap_key=True)


def fake_heavy(frame):
    return SegResult(mask(), 0)


def test_synchronous_fixed_equivalence():
    from keyframe_lab.refresh import RefreshPipeline

    frames = clip()
    baseline = EffPipeline(fake_heavy, fixed())
    pipe = RefreshPipeline(fake_heavy, fixed(), None, ThumbnailPolicy(None, 0))
    expected = [baseline.step(frame) for frame in frames]
    for _ in range(2):
        for (got, info), (want, meta) in zip(pipe.run(frames), expected, strict=True):
            np.testing.assert_array_equal(got, want)
            assert info["keyframe"] == meta["keyframe"]
            assert info["retry"] == meta["retry"]
    pipe.close()


def test_deferred_schedule_and_retry():
    from keyframe_lab.refresh import RefreshPipeline

    calls = []

    def detect(frame):
        calls.append(len(calls))
        return SegResult(np.zeros_like(mask()) if len(calls) == 2 else mask(), 0)

    pipe = RefreshPipeline(detect, fixed(), None, ThumbnailPolicy(None, 0), deferred=True)
    try:
        rows = list(pipe.run(clip(10)))
        assert [i for i, (_, st) in enumerate(rows) if st["keyframe"]] == [0, 3, 4, 6, 9]
        assert [i for i, (_, st) in enumerate(rows) if st["retry"]] == [4]
        assert [i for i, (_, st) in enumerate(rows) if st["deferred"]] == [3, 6, 9]
        assert rows[3][0].any()  # output deliberately uses previous detection at submission
        assert len(calls) == 5  # includes terminal submission
    finally:
        pipe.close()


def test_bounded_wait_adopts_late_result_with_catch_up():
    import time

    from keyframe_lab.eff import Dis
    from keyframe_lab.refresh import RefreshPipeline

    def slow(frame):  # never back within the 1 ms wait on the next frame
        time.sleep(0.03)
        return fake_heavy(frame)

    frames = clip(10)
    pipe = RefreshPipeline(slow, fixed(), None, ThumbnailPolicy(None, 0), deferred=True, adopt_ms=1)
    try:
        rows = list(pipe.run(frames))
    finally:
        pipe.close()
    info = [st for _, st in rows]
    assert [t for t, st in enumerate(info) if st["keyframe"]] == [0, 3, 6, 9]
    assert [t for t, st in enumerate(info) if st["deferred"]] == [3, 6, 9]
    assert [t for t, st in enumerate(info) if st["lag"]] == [5, 8]
    assert all(info[t]["lag"] == 2 for t in (5, 8))
    # Frame 5 = detection on frame 3, snapped, warped to frame 4 and then to frame 5.
    cfg = fixed()
    cfg.flow = Dis(cfg.preset, cfg.scale, cfg.vr, cfg.ocl)
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    soft = cfg._snap_full(mask().astype(np.float32), g[3])
    for a, b in ((3, 4), (4, 5)):
        soft = cfg._step(soft, g[b], g[a])[0]
    np.testing.assert_array_equal(rows[5][0], soft > 0.5)


def test_bounded_wait_equals_unbounded_when_results_are_fast():
    from keyframe_lab.refresh import RefreshPipeline

    frames = clip(10)
    outs = []
    for adopt_ms in (None, 1000):
        pipe = RefreshPipeline(
            fake_heavy, fixed(), None, ThumbnailPolicy(None, 0), deferred=True, adopt_ms=adopt_ms
        )
        try:
            outs.append([m for m, _ in pipe.run(frames)])
        finally:
            pipe.close()
    for a, b in zip(*outs, strict=True):
        np.testing.assert_array_equal(a, b)


def test_defer_above_ms_switches_on_detector_time():
    import time

    from keyframe_lab.refresh import RefreshPipeline

    def slow(frame):
        time.sleep(0.02)
        return fake_heavy(frame)

    frames = clip(10)
    for heavy, limit, expect_deferred in ((fake_heavy, 15, []), (slow, 15, [3, 6, 9])):
        pipe = RefreshPipeline(
            heavy, fixed(), None, ThumbnailPolicy(None, 0), deferred=True, defer_above_ms=limit
        )
        try:
            info = [st for _, st in pipe.run(frames)]
        finally:
            pipe.close()
        assert [t for t, st in enumerate(info) if st["keyframe"]] == [0, 3, 6, 9]
        assert [t for t, st in enumerate(info) if st["deferred"]] == expect_deferred
        assert pipe.detect_ema is not None
    # A fast detector keeps every call synchronous: outputs equal the synchronous pipeline.
    sync = RefreshPipeline(fake_heavy, fixed(), None, ThumbnailPolicy(None, 0))
    auto = RefreshPipeline(
        fake_heavy, fixed(), None, ThumbnailPolicy(None, 0), deferred=True, defer_above_ms=15
    )
    try:
        for (a, _), (b, _) in zip(sync.run(frames), auto.run(frames), strict=True):
            np.testing.assert_array_equal(a, b)
    finally:
        sync.close()
        auto.close()


def test_deferred_terminal_error_not_silenced():
    from keyframe_lab.refresh import RefreshPipeline

    calls = []

    def fail_late(frame):
        if calls:
            raise RuntimeError("detector failed")
        calls.append(1)
        return fake_heavy(frame)

    pipe = RefreshPipeline(fail_late, fixed(), None, ThumbnailPolicy(None, 0), deferred=True)
    try:
        with pytest.raises(RuntimeError, match="detector failed"):
            list(pipe.run(clip(4)))
    finally:
        pipe.close()
