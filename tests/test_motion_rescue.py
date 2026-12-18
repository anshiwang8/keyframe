import cv2
import numpy as np

from keyframe_lab.eff import Dis, EffChained
from keyframe_lab.masks import iou
from keyframe_lab.motion_rescue import FAST, estimate_shift, rescue_step


def _smooth(rng, shape, sigma):
    x = cv2.GaussianBlur(rng.integers(0, 255, shape).astype(np.uint8), (0, 0), sigma)
    return cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX)


def _pair(dx, dy, h=240, w=320):
    """Anchor/current frames: a textured 110x70 'person' moved by (dx, dy) on a fixed bg."""
    rng = np.random.default_rng(0)
    bg, tex = _smooth(rng, (h, w), 6), _smooth(rng, (110, 70), 3)
    frames, masks = [], []
    for ox, oy in ((40, 60), (40 + dx, 60 + dy)):
        img, m = bg.copy(), np.zeros((h, w), np.float32)
        img[oy : oy + 110, ox : ox + 70] = tex
        m[oy : oy + 110, ox : ox + 70] = 1
        frames.append(img)
        masks.append(m)
    return frames[0], masks[0], frames[1], masks[1]


def _cfg():
    cfg = EffChained(3, snap=1e-3, snap_r=8)
    cfg.flow = Dis(cfg.preset, cfg.scale, cfg.vr, cfg.ocl)
    return cfg


def test_large_shift_is_rescued():
    a, ma, g, mg = _pair(25, 8)
    shift, info = estimate_shift(ma, g, a)
    assert shift is not None and abs(shift[0] - 25) < 1 and abs(shift[1] - 8) < 1
    cfg = _cfg()
    out, st = rescue_step(cfg, ma, g, a)
    plain, _ = cfg._step(ma, g, a)
    assert st["rescue"] and (st["rescue_dx"], st["rescue_dy"]) == (25, 8)
    assert iou(out > 0.5, mg > 0.5) > iou(plain > 0.5, mg > 0.5) + 0.05
    assert iou(out > 0.5, mg > 0.5) > 0.9


def test_small_motion_is_plain_step():
    a, ma, g, _ = _pair(3, 1)
    cfg = _cfg()
    out, st = rescue_step(cfg, ma, g, a)
    ref, _ = cfg._step(ma, g, a)
    assert not st["rescue"]
    np.testing.assert_array_equal(out, ref)


def test_empty_mask():
    a, _, g, _ = _pair(0, 0)
    out, st = rescue_step(_cfg(), np.zeros(a.shape, np.float32), g, a)
    assert not out.any() and not st["rescue"]


def test_compact_fast_shift_and_static_bypass():
    a, ma, g, mg = _pair(25, 8)
    out, st = rescue_step(_cfg(), ma, g, a, FAST)
    assert st["rescue"]
    assert iou(out > 0.5, mg > 0.5) > 0.9
    assert estimate_shift(ma, a, a, FAST)[0] is None
