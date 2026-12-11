import numpy as np
import pytest

from keyframe_lab.evaluate import CostModel, evaluate
from keyframe_lab.masks import iou, pack, unpack
from keyframe_lab.strategies import HeavyEveryFrame, HoldLast, Oracle, TinyEveryFrame


def moving_square(T=20, H=32, W=40, step=1):
    m = np.zeros((T, H, W), bool)
    for t in range(T):
        m[t, 8:20, t * step : t * step + 10] = True
    return m


def test_iou_basics():
    a = np.zeros((4, 4), bool)
    assert iou(a, a) == 1.0  # both empty
    b = a.copy()
    b[:2] = True
    c = a.copy()
    c[1:3] = True
    assert iou(b, b) == 1.0
    assert iou(b, c) == pytest.approx(4 / 12)
    assert iou(b, a) == 0.0


def test_pack_roundtrip_odd_width():
    m = np.random.default_rng(0).random((3, 5, 13)) > 0.5
    assert (unpack(pack(m), 13) == m).all()


def test_heavy_is_perfect_and_costs_every_frame():
    gt = moving_square()
    s, pf = evaluate(HeavyEveryFrame(), Oracle(gt), gt, CostModel(heavy_ms=100), fps=10)
    assert s["mean_iou"] == 1.0
    assert s["heavy_calls"] == len(gt)
    assert s["compute_ms_per_s"] == pytest.approx(1000)  # 10 fps * 100 ms


@pytest.mark.parametrize("n", [1, 3, 7])
def test_hold_last_counts_and_degrades(n):
    gt = moving_square()
    s, pf = evaluate(HoldLast(n), Oracle(gt), gt, CostModel(heavy_ms=100), fps=10)
    assert s["heavy_calls"] == -(-len(gt) // n)
    assert pf[pf.keyframe].iou.eq(1.0).all()
    if n == 1:
        assert s["mean_iou"] == 1.0
    else:
        assert s["mean_iou"] < 1.0


def test_hold_last_iou_monotone_in_n_on_steady_motion():
    gt = moving_square(T=40)
    ious = [
        evaluate(HoldLast(n), Oracle(gt), gt, CostModel(1), 10)[0]["mean_iou"] for n in (1, 2, 4, 8)
    ]
    assert ious == sorted(ious, reverse=True)


def test_tiny_uses_only_tiny():
    gt = moving_square()
    tiny = np.roll(gt, 1, axis=2)
    s, _ = evaluate(TinyEveryFrame(), Oracle(gt, tiny), gt, CostModel(100, tiny_ms=10), 10)
    assert s["heavy_calls"] == 0 and s["tiny_calls"] == len(gt)
    assert s["compute_ms_per_s"] == pytest.approx(100)
