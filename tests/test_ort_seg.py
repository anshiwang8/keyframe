import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from keyframe_lab.ort_seg import (  # noqa: E402
    OrtSegmenter,
    decode_instances,
    letterbox,
    person_mask,
    sparse_head,
)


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


def test_instances_are_separate_and_their_union_is_the_person_mask():
    in_hw, hw = (640, 640), (480, 854)
    _, r, pad = letterbox(np.zeros((*hw, 3), np.uint8), in_hw)
    out0 = _head((60, 200, 80, 160))
    out0[0, :, 1] = _head((400, 220, 60, 120), score=0.6)[0, :, 0]
    protos = np.ones((1, 32, 160, 160), np.float32)
    found = decode_instances(out0, protos, hw, in_hw, r, pad, cls=0)
    assert [round(i.score, 2) for i in found] == [0.9, 0.6]
    union = np.zeros(hw, bool)
    for i in found:
        x, y = i.origin
        assert abs(i.box[0] - x) < 1 and abs(i.box[3] - (y + i.mask.shape[0])) < 1
        i.paint(union)
    assert np.array_equal(union, person_mask(out0, protos, hw, in_hw, r, pad, cls=0))


def _raw_head(in_hw=(288, 512), nc=80, nm=32, seed=0):
    """Raw head tensors, and the output the full graph would compute from them."""
    rng = np.random.default_rng(seed)
    sizes = [(in_hw[0] // s, in_hw[1] // s) for s in (8, 16, 32)]
    n = sum(h * w for h, w in sizes)
    dist = rng.normal(0, 2, (1, 64, n)).astype(np.float32)
    logits = rng.normal(-6, 2, (1, nc, n)).astype(np.float32)
    coef = rng.normal(size=(1, nm, n)).astype(np.float32)
    ax, ay, st = (np.concatenate(v) for v in zip(*(
        ((np.arange(h * w) % w) + 0.5, (np.arange(h * w) // w) + 0.5, np.full(h * w, s))
        for (h, w), s in zip(sizes, (8, 16, 32))
    )))  # fmt: skip
    d = dist[0].reshape(4, 16, n)
    e = np.exp(d - d.max(1, keepdims=True))
    side = (e / e.sum(1, keepdims=True) * np.arange(16)[None, :, None]).sum(1)
    x0, y0, x1, y1 = ax - side[0], ay - side[1], ax + side[2], ay + side[3]
    box = np.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]) * st
    full = np.concatenate([box, 1 / (1 + np.exp(-logits[0])), coef[0]])[None].astype(np.float32)
    return dist, logits, coef, full


def test_sparse_head_matches_decoding_every_anchor():
    dist, logits, coef, full = _raw_head()
    for conf in (0.1, 0.25):
        got = sparse_head(dist, logits, coef, (288, 512), 0, conf)
        want = full[:, :, full[0, 4] > conf]
        assert want.shape[2] > 5 and got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-3)
    logits[:] = -20
    assert sparse_head(dist, logits, coef, (288, 512), 0, 0.25).shape == (1, 116, 0)


class _Session:
    def __init__(self, outputs):
        self.outputs, self.seen = outputs, []

    def run(self, _, feed):
        self.seen.append(next(iter(feed.values())).shape)
        return self.outputs


def _segmenter(outputs):
    seg = OrtSegmenter.__new__(OrtSegmenter)
    seg.sess, seg.input_name, seg.in_hw, seg.cls, seg.conf = (
        _Session(outputs),
        "x",
        (288, 512),
        0,
        0.25,
    )
    return seg


def test_both_export_formats_and_cropped_regions_agree():
    dist, logits, coef, full = _raw_head()
    protos = np.random.default_rng(1).normal(size=(1, 32, 72, 128)).astype(np.float32)
    whole, lean = _segmenter([full, protos]), _segmenter([dist, logits, coef, protos])
    frame = np.zeros((720, 1280, 3), np.uint8)
    a, b = whole.instances(frame), lean.instances(frame)
    assert len(a) == len(b) > 0
    for i, j in zip(a, b):
        np.testing.assert_allclose(i.box, j.box, atol=1e-2)
    assert (whole(frame).mask == lean(frame).mask).mean() > 0.9999
    # The same network output for a crop is shifted into frame coordinates.
    crop = lean.instances(frame, (400, 200, 1040, 560))
    assert lean.sess.seen[-1] == (1, 3, 288, 512)
    for i, j in zip(b, crop):
        want = np.array(i.box) / 2 + np.array([400, 200, 400, 200])
        np.testing.assert_allclose(j.box, want, atol=1e-2)
        assert 400 <= j.origin[0] and j.origin[0] + j.mask.shape[1] <= 1040
