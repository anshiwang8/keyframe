"""trigger="learned": offline strategy == table replay == live pipeline, on a synthetic clip."""

import numpy as np
import pytest

from keyframe_lab.eff import EffChained, EffPipeline
from keyframe_lab.masks import iou
from keyframe_lab.models import SegResult
from keyframe_lab.schedule import FEATURES, TreeEnsemble, build_table, replay
from keyframe_lab.strategies import Oracle

SPEC = dict(snap=1e-3, snap_r=4, snap_key=True)


def _clip(T=16, h=64, w=112):
    """A bright box that drifts slowly, then fast, so a motion stump fires irregularly."""
    rng = np.random.default_rng(0)
    frames = np.zeros((T, h, w, 3), np.uint8)
    masks = np.zeros((T, h, w), bool)
    x = 10
    for t in range(T):
        frames[t] = rng.integers(0, 30, (h, w, 3))
        frames[t, 18:46, x : x + 26] = 200
        masks[t, 18:46, x : x + 26] = True
        x += 1 if t < 7 else 4
    return frames, masks


def _stump(path, feature: str, threshold: float):
    """One-split TreeEnsemble: score 1 if feature > threshold else 0."""
    j = FEATURES.index(feature)
    TreeEnsemble(
        feature=np.array([[j, 0, 0]], np.int32),
        threshold=np.array([[threshold, 0.0, 0.0]]),
        left=np.array([[1, 0, 0]], np.int32),
        right=np.array([[2, 0, 0]], np.int32),
        leaf=np.array([[False, True, True]]),
        value=np.array([[0.0, 0.0, 1.0]]),
        baseline=0.0,
        depth=1,
        names=FEATURES,
    ).save(path)


def _refiner(frame, soft):
    """Deterministic stand-in for RefinerLite: nudges the soft mask up near its edge."""
    return np.clip(soft + 0.2 * ((soft > 0.2) & (soft < 0.8)), 0, 1).astype(np.float32)


@pytest.mark.parametrize("refiner", [None, _refiner])
def test_learned_trigger_matches_table_replay(tmp_path, refiner):
    frames, masks = _clip()
    model = tmp_path / "stump.npz"
    _stump(model, "cum_flow", 5.0)
    cfg = EffChained(
        8, trigger="learned", trigger_model=str(model), tau=0.5, refiner=refiner, **SPEC
    )
    out = list(cfg.run(Oracle(masks, frames=frames)))
    keys = [t for t, (_, info) in enumerate(out) if info["keyframe"]]
    tab = build_table("syn", frames, masks, masks, EffChained(8, **SPEC), refiner, G=8)
    te = TreeEnsemble.load(model)
    r = replay(tab, n=8, trigger=lambda k, d: te.predict(tab.feats[k, d])[0] > 0.5)
    assert keys == r.keys
    ious = [iou(m, masks[t]) for t, (m, _) in enumerate(out) if masks[t].any()]
    np.testing.assert_allclose(ious, r.ious, atol=1e-12)
    gaps = np.diff(keys)
    assert len(set(gaps)) > 1 and gaps.max() < 8  # fired early, at motion-dependent gaps


@pytest.mark.parametrize("refiner", [None, _refiner])
def test_learned_trigger_cached_live_parity(tmp_path, refiner):
    frames, masks = _clip()
    masks[9] = False  # an empty detection exercises the retry path too
    model = tmp_path / "stump.npz"
    _stump(model, "cum_flow", 5.0)
    kw = dict(trigger="learned", trigger_model=str(model), tau=0.5, retry_empty=True, **SPEC)
    oracle = Oracle(masks, frames=frames)
    cached = list(EffChained(8, refiner=refiner, **kw).run(oracle))
    calls = []

    def detect(frame):
        calls.append(t)
        return SegResult(masks[t], 0)

    p = EffPipeline(detect, EffChained(8, **kw), refiner=refiner)
    for t, frame in enumerate(frames):
        out, info = p.step(frame)
        expected, offline = cached[t]
        assert np.array_equal(out, expected)
        assert info["keyframe"] is offline["keyframe"]
        assert info["retry"] is offline["retry"]
    assert calls == [t for t, (_, i) in enumerate(cached) if i["keyframe"]]
    assert oracle.counts.heavy == len(calls)


def test_learned_trigger_rejects_untrained_settings(tmp_path):
    frames, masks = _clip(T=4)
    model = tmp_path / "stump.npz"
    _stump(model, "since_key", 1.5)
    for bad in (dict(gate=1.0), dict(ego="klt"), dict(trigger_model=None)):
        kw = dict(trigger="learned", trigger_model=str(model), **SPEC) | bad
        with pytest.raises(ValueError):
            list(EffChained(4, **kw).run(Oracle(masks, frames=frames)))
