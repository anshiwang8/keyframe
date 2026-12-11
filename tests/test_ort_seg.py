import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from keyframe_lab.ort_seg import letterbox, person_mask  # noqa: E402


def _head(box_xywh_in, cls=0, nc=80, nm=32, n=10, score=0.9):
    out0 = np.zeros((1, 4 + nc + nm, n), np.float32)
    cx, cy = box_xywh_in[0] + box_xywh_in[2] / 2, box_xywh_in[1] + box_xywh_in[3] / 2
    out0[0, :4, 0] = [cx, cy, box_xywh_in[2], box_xywh_in[3]]
    out0[0, 4 + cls, 0] = score
    out0[0, 4 + nc :, 0] = 1.0  # coefficients . protos > 0 everywhere: mask = the box
    return out0


def test_letterbox_shape_and_pad():
    frame = np.zeros((480, 854, 3), np.uint8)
    x, r, (left, top) = letterbox(frame, (640, 640))
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
    assert abs(r - 640 / 854) < 1e-6 and left == 0 and top == 140  # 480*r = 360 rows, 140 above


def test_person_mask_maps_box_back_to_frame():
    h0, w0, in_hw = 480, 854, (640, 640)
    _, r, pad = letterbox(np.zeros((h0, w0, 3), np.uint8), in_hw)
    # a person at frame pixels x 100..300, y 50..450
    fx0, fy0, fx1, fy1 = 100, 50, 300, 450
    box_in = (fx0 * r + pad[0], fy0 * r + pad[1], (fx1 - fx0) * r, (fy1 - fy0) * r)
    protos = np.ones((1, 32, 160, 160), np.float32)
    m = person_mask(_head(box_in), protos, (h0, w0), in_hw, r, pad, cls=0)
    want = np.zeros((h0, w0), bool)
    want[fy0:fy1, fx0:fx1] = True
    assert m.shape == (h0, w0)
    assert (m & want).sum() / (m | want).sum() > 0.98


def test_person_mask_ignores_other_class_and_low_score():
    in_hw, (h0, w0) = (640, 640), (480, 854)
    _, r, pad = letterbox(np.zeros((h0, w0, 3), np.uint8), in_hw)
    protos = np.ones((1, 32, 160, 160), np.float32)
    assert not person_mask(
        _head((10, 150, 100, 200), cls=2), protos, (h0, w0), in_hw, r, pad, cls=0
    ).any()
    assert not person_mask(
        _head((10, 150, 100, 200), score=0.1), protos, (h0, w0), in_hw, r, pad, cls=0
    ).any()


def test_playback_order_has_no_cuts():
    from run_accel import playback_order

    o = playback_order(5, 3)
    assert o[:5] == [0, 1, 2, 3, 4] and len(o) == 5 + 4 + 4
    assert all(abs(a - b) == 1 for a, b in zip(o, o[1:]))
