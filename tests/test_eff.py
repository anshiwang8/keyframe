import numpy as np

from keyframe_lab.eff import EffChained, guided_filter
from keyframe_lab.ego import render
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
