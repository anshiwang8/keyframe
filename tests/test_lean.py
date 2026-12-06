import numpy as np

from keyframe_lab.lean import CropFlow, LeanChained, roi_box
from keyframe_lab.strategies import Oracle


def test_roi_box_grows_and_clips():
    m = np.zeros((100, 200), bool)
    m[40:60, 10:30] = True
    y0, y1, x0, x1 = roi_box(m, frac=0.0, px=5)
    assert (y0, y1, x0, x1) == (35, 65, 5, 35)
    assert roi_box(m, frac=0.0, px=50) == (0, 100, 0, 80)
    assert roi_box(np.zeros_like(m)) is None


def _pair(shift=3):
    rng = np.random.default_rng(0)
    a = (rng.random((120, 160)) * 255).astype(np.uint8)
    import cv2

    a = cv2.GaussianBlur(a, (7, 7), 2)
    b = np.roll(a, shift, axis=1)  # b = a moved right by `shift`
    return a, b


def test_crop_flow_scale_keeps_units():
    a, b = _pair(3)
    for s in (1.0, 0.5):
        f = CropFlow("medium", s)(b, a)  # backward field on b into a: x - 3
        assert abs(np.median(f[20:-20, 20:-20, 0]) + 3) < 0.6, s


def test_lean_chained_moves_mask_with_content():
    a, b = _pair(4)
    import cv2

    frames = np.stack([cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) for x in (a, b)])
    heavy = np.zeros((2, 120, 160), bool)
    heavy[:, 40:80, 50:90] = True
    o = Oracle(heavy, frames=frames)
    out = [m for m, _ in LeanChained(n=8, preset="medium", scale=1.0, roi=True).run(o)]
    assert o.counts.heavy == 1 and o.counts.flow == 1
    cols = np.where(out[1].any(0))[0]
    assert abs(cols.min() - 54) <= 1 and abs(cols.max() - 93) <= 1
