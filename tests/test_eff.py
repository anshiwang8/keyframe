import cv2
import numpy as np
import pytest

from keyframe_lab.eff import EffChained, EffPipeline, guided_filter
from keyframe_lab.ego import render
from keyframe_lab.models import SegResult
from keyframe_lab.strategies import Oracle


def _clip(T=6, h=64, w=96):
    rng = np.random.default_rng(0)
    frames = np.zeros((T, h, w, 3), np.uint8)
    masks = np.zeros((T, h, w), bool)
    for t in range(T):
        frames[t] = rng.integers(0, 30, (h, w, 3))
        frames[t, 20:44, 20 + 2 * t : 50 + 2 * t] = 200
        masks[t, 20:44, 20 + 2 * t : 50 + 2 * t] = True
    return frames, masks


def test_guided_filter_keeps_flat_mask():
    g = np.random.default_rng(1).random((40, 40)).astype(np.float32)
    p = np.ones((40, 40), np.float32)
    assert np.allclose(guided_filter(g, p, 4, 1e-3), 1, atol=1e-4)


def test_fast_guided_filter_tracks_the_exact_one():
    rng = np.random.default_rng(3)
    g = cv2.GaussianBlur(rng.random((120, 160)).astype(np.float32), (0, 0), 3)
    g[:, 80:] += 0.5
    g /= g.max()
    p = np.zeros_like(g)
    p[30:90, 40:84] = 1
    exact = guided_filter(g, p, 8, 1e-3)
    fast = guided_filter(g, p, 8, 1e-3, s=2)
    assert fast.shape == exact.shape and fast.dtype == np.float32
    assert np.mean((fast > 0.5) != (exact > 0.5)) < 0.01
    assert np.allclose(guided_filter(g, np.ones_like(g), 8, 1e-3, s=2), 1, atol=1e-4)


def test_guided_filter_snaps_to_edge():
    g = np.zeros((40, 40), np.float32)
    g[:, 20:] = 1
    p = np.zeros((40, 40), np.float32)
    p[:, 17:] = 1  # mask edge 3 px left of the image edge
    q = guided_filter(g, p, 6, 1e-4)
    assert (q[:, 21:] > 0.5).all() and (q[:, :17] < 0.5).all()


def test_n1_is_keyframe_model():
    frames, masks = _clip()
    out = [m for m, _ in EffChained(1).run(Oracle(masks, frames=frames))]
    assert all((a == b).all() for a, b in zip(out, masks))


def test_chain_follows_moving_box():
    frames, masks = _clip()
    s = EffChained(6, snap=1e-3, snap_r=4, snap_key=True)
    o = Oracle(masks, frames=frames)
    out = [m for m, _ in s.run(o)]
    assert o.counts.heavy == 1
    inter = (out[-1] & masks[-1]).sum() / (out[-1] | masks[-1]).sum()
    assert inter > 0.8


def test_ego_render_is_deterministic_and_aligned():
    frames, masks = _clip(T=4, h=120, w=160)
    a = render("x", "mild", frames, masks, blur=False)
    b = render("x", "mild", frames, masks, blur=False)
    assert (a[0] == b[0]).all() and np.allclose(a[2], b[2])
    assert a[1].shape == masks.shape and a[1].any()


@pytest.mark.parametrize(
    "n,enabled,empty,expected_calls,retries",
    [
        (3, True, [3], [0, 3, 4, 6, 9], [4]),
        (3, True, list(range(3, 10)), [0, 3, 4, 6, 9], [4]),
        (3, True, [0], [0, 3, 6, 9], []),
        (3, True, list(range(10)), [0, 3, 6, 9], []),
        (3, True, [3, 6], [0, 3, 4, 6, 7, 9], [4, 7]),
        (3, False, [3], [0, 3, 6, 9], []),
        (2, True, [2], [0, 2, 3, 4, 6, 8], [3]),
        (1, True, [3], list(range(10)), []),
    ],
)
def test_retry_schedule_and_cached_live_parity(n, enabled, empty, expected_calls, retries):
    frames, masks = _clip(T=10)
    masks[empty] = False
    cfg = dict(n=n, retry_empty=enabled, snap=1e-3, snap_r=8, snap_key=True)
    oracle = Oracle(masks, frames=frames)
    cached = list(EffChained(**cfg).run(oracle))
    calls = []

    def detect(frame):
        calls.append(t)
        return SegResult(masks[t], 0)

    p = EffPipeline(detect, EffChained(**cfg))
    last = None
    for t, frame in enumerate(frames):
        out, info = p.step(frame)
        expected, offline = cached[t]
        if t in expected_calls:
            last = t
            np.testing.assert_array_equal(out.any(), t not in empty)
        assert np.array_equal(out, expected)
        for row in (info, offline):
            assert row["keyframe"] is (t in expected_calls)
            assert row["retry"] is (t in retries)
            assert row["since_key"] == t - last
    assert calls == expected_calls
    assert oracle.counts.heavy == len(calls)


def test_retry_cleared_at_clip_boundary():
    frames, masks = _clip(T=4)
    masks[-1] = False
    results = iter([*masks[::3], masks[0]])
    p = EffPipeline(lambda f: SegResult(next(results), 0), EffChained(3, retry_empty=True))
    for frame in frames:
        p.step(frame)
    p.reset()
    out, info = p.step(frames[0])
    assert out.any() and info["keyframe"] and not info["retry"]
    assert not p.step(frames[1])[1]["keyframe"]
