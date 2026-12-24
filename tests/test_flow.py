import cv2
import numpy as np
import pytest

from keyframe_lab.eff import Dis
from keyframe_lab.evaluate import CostModel, evaluate
from keyframe_lab.flow import DISFlow, compose, dis_flow, fb_confidence, warp
from keyframe_lab.lean import CropFlow
from keyframe_lab.strategies import FlowStore, HoldLast, Oracle, WarpChained, WarpStraight


def textured_scene(T=12, H=96, W=128, step=2, seed=0):
    """A textured square sliding right over a static textured background, plus its mask.
    Texture matters: flow can't track a flat square."""
    rng = np.random.default_rng(seed)
    bg = (rng.random((H, W)) * 255).astype(np.uint8)
    bg = np.asarray(__import__("cv2").GaussianBlur(bg, (5, 5), 0))
    fg = (rng.random((32, 32)) * 255).astype(np.uint8)
    fg = np.asarray(__import__("cv2").GaussianBlur(fg, (3, 3), 0))
    frames = np.zeros((T, H, W, 3), np.uint8)
    masks = np.zeros((T, H, W), bool)
    for t in range(T):
        f = bg.copy()
        x = 10 + t * step
        f[30:62, x : x + 32] = fg
        frames[t] = f[..., None]
        masks[t, 30:62, x : x + 32] = True
    return frames, masks


def test_warp_with_exact_flow_moves_mask():
    m = np.zeros((20, 30), np.float32)
    m[5:10, 5:10] = 1
    flow = np.zeros((20, 30, 2), np.float32)
    flow[..., 0] = -3  # dst pixel x came from src x-3: content moved right by 3
    out = warp(m, flow)
    assert out[5:10, 8:13].min() == 1 and out[:, :8].max() == 0


def test_compose_of_two_translations():
    f1 = np.full((10, 10, 2), 1.0, np.float32)
    f2 = np.full((10, 10, 2), 2.0, np.float32)
    c = compose(f1, f2)
    assert np.allclose(c[2:7, 2:7], 3.0)


def test_fb_confidence_high_when_consistent_low_when_not():
    f = np.full((10, 10, 2), 2.0, np.float32)
    assert fb_confidence(f, -f)[3:7, 3:7].min() > 0.9
    assert fb_confidence(f, f)[3:7, 3:7].max() < 0.1


@pytest.fixture(scope="module")
def scene():
    frames, masks = textured_scene()
    return frames, masks


def test_dis_tracks_translation(scene):
    frames, _ = scene
    r = DISFlow("medium")(frames[1], frames[0])
    # inside the square, content moved +2 px in x, so backward flow ~ -2
    assert r.flow[38:54, 22:36, 0].mean() == pytest.approx(-2, abs=0.5)
    assert r.ms > 0


@pytest.mark.parametrize("cls", [WarpChained, WarpStraight])
def test_warp_beats_hold_last_and_bills_flow(scene, cls):
    frames, gt = scene
    store = FlowStore(frames, DISFlow("medium"))
    cost = CostModel(heavy_ms=100, flow_ms=5)
    warped, _ = evaluate(cls(6), Oracle(gt, frames=frames, flows=store), gt, cost, fps=10)
    held, _ = evaluate(HoldLast(6), Oracle(gt), gt, cost, fps=10)
    assert warped["mean_iou"] > held["mean_iou"]
    assert warped["heavy_calls"] == held["heavy_calls"] == 2
    assert warped["flow_calls"] == len(gt) - 2  # one per non-key frame


def test_extra_gt_columns(scene):
    _, gt = scene
    s, pf = evaluate(HoldLast(1), Oracle(gt), gt, CostModel(1), 10, extra_gt={"davis": gt})
    assert s["mean_iou_davis"] == 1.0 and "iou_davis" in pf


def test_latency_strategies_ordering(scene):
    from keyframe_lab.latency import CatchUpChained, CatchUpStraight, LateHoldLast

    frames, gt = scene
    store = FlowStore(frames, DISFlow("medium"))
    res = {}
    for s in (LateHoldLast(4, 4), CatchUpChained(4, 4), CatchUpStraight(4, 4)):
        summ, pf = evaluate(s, Oracle(gt, frames=frames, flows=store), gt, CostModel(1), 10)
        assert pf.t.min() == 4  # nothing shown before the first result lands
        res[s.name] = summ
    assert res["catchup_chained"]["mean_iou"] > res["late_hold_last"]["mean_iou"] + 0.1
    # straight needs DIS to match across >= d frames of motion; on this tiny synthetic it can't
    assert res["catchup_straight"]["mean_iou"] > res["late_hold_last"]["mean_iou"] - 0.05
    assert res["late_hold_last"]["heavy_calls"] == res["catchup_chained"]["heavy_calls"] == 3


def test_catchup_with_zero_latency_matches_chained(scene):
    from keyframe_lab.latency import CatchUpChained

    frames, gt = scene
    store = FlowStore(frames, DISFlow("medium"))
    a, _ = evaluate(
        CatchUpChained(4, 0), Oracle(gt, frames=frames, flows=store), gt, CostModel(1), 10
    )
    b, _ = evaluate(WarpChained(4), Oracle(gt, frames=frames, flows=store), gt, CostModel(1), 10)
    assert a["mean_iou"] == pytest.approx(b["mean_iou"])


def test_conf_chained_every_n_matches_chained_masks_and_bills_reverse_flow(scene):
    from keyframe_lab.learned import ConfChained

    frames, gt = scene
    store = FlowStore(frames, DISFlow("medium"))
    a, _ = evaluate(ConfChained(n=4), Oracle(gt, frames=frames, flows=store), gt, CostModel(1), 10)
    b, _ = evaluate(WarpChained(4), Oracle(gt, frames=frames, flows=store), gt, CostModel(1), 10)
    assert a["mean_iou"] == pytest.approx(b["mean_iou"])
    assert a["flow_calls"] == 2 * b["flow_calls"]


def test_trigger_fires_more_with_higher_tau(scene):
    from keyframe_lab.learned import ConfChained, IoUPredictor

    frames, gt = scene
    store = FlowStore(frames, DISFlow("medium"))
    w = np.zeros(10, np.float32)
    w[0], w[-1] = -0.05, 1.0  # predicted IoU = 1 - 0.05 * since_key
    calls = [
        evaluate(
            ConfChained(trigger=IoUPredictor(w), tau=tau),
            Oracle(gt, frames=frames, flows=store),
            gt,
            CostModel(1),
            10,
        )[0]["heavy_calls"]
        for tau in (0.7, 0.9)
    ]
    assert calls[0] < calls[1]


def test_refiner_starts_as_identity():
    from keyframe_lab.refiner import Refiner, TinyUNet

    rng = np.random.default_rng(0)
    frame = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
    soft = np.zeros((96, 128), np.float32)
    soft[20:60, 30:90] = 1
    out = Refiner(TinyUNet(), size=64)(frame, soft, None)
    assert ((out > 0.5) == (soft > 0.5)).all()


@pytest.mark.parametrize("factory", [Dis, CropFlow, DISFlow])
def test_dis_large_frame_is_independent_of_prior_small_crop(factory):
    rng = np.random.default_rng(3)
    a = rng.integers(0, 255, (240, 320), dtype=np.uint8)
    b = np.roll(a, 2, axis=1)
    reused = factory(preset="ultrafast", scale=1.0)
    reused(a[:64, :64].copy(), b[:64, :64].copy())

    actual = reused(a, b)
    expected = factory(preset="ultrafast", scale=1.0)(a, b)
    if factory is DISFlow:
        actual, expected = actual.flow, expected.flow
    np.testing.assert_allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize("factory", [Dis, CropFlow, DISFlow])
@pytest.mark.parametrize("size", [(9, 9), (20, 300), (28, 96), (16, 640), (300, 20)])
def test_dis_accepts_slivers_at_the_edge_of_the_frame(factory, size):
    h, w = size
    rng = np.random.default_rng(5)
    a = cv2.GaussianBlur(rng.integers(0, 255, (320, 700), dtype=np.uint8), (0, 0), 2)
    b = np.roll(a, 1, axis=1)
    flow = factory(preset="ultrafast", scale=1.0)

    def run(y, x):
        f = flow(a[:y, :x], b[:y, :x])
        return f.flow if factory is DISFlow else f

    before = run(200, 300)
    out = run(h, w)
    assert out.shape == (h, w, 2) and np.isfinite(out).all()
    if min(h, w) >= 16:
        assert abs(np.median(out[..., 0]) - 1) < 0.35  # the content moved by one pixel
    np.testing.assert_array_equal(run(200, 300), before)  # and later calls are unaffected


def test_dis_never_sees_a_size_it_cannot_handle():
    """The pyramid OpenCV 5.1 builds for every size, written down from its source: no level may be
    smaller than one patch of 8 x 8 pixels."""

    class Recorder:
        def setFinestScale(self, v):
            self.finest = v

        def calc(self, a, b, flow):
            h, w = a.shape
            assert a.shape == b.shape and min(h, w) >= 8
            scale = min(int(np.log2(max(h, w) / 32) + 0.5), int(np.log2(min(h, w) // 8)))
            assert scale >= 0
            if scale < self.finest:
                scale = max(0, int(np.floor(np.log2(w / 20))))
            assert min(h, w) // 2**scale >= 8, (h, w, self.finest)
            self.seen = a.shape
            return np.zeros((h, w, 2), np.float32)

    dis, kept = Recorder(), 0
    widths = [*range(1, 100), 128, 159, 160, 161, 200, 319, 320, 500, 640, 853, 854, 1920]
    for finest in (1, 2):
        for h in [*range(1, 70), 100, 240, 480]:
            for w in widths:
                a = np.zeros((h, w), np.uint8)
                assert dis_flow(dis, finest, a, a).shape == (h, w, 2)
                kept += dis.seen == (h, w)
                assert dis.seen == (h, w) or min(h, w) < 32  # nothing else is touched
    assert kept > 5000


def test_a_person_leaving_through_the_bottom_edge_does_not_stop_the_chain():
    from keyframe_lab.eff import EffChained

    rng = np.random.default_rng(6)
    g = cv2.GaussianBlur(rng.integers(0, 255, (240, 426), dtype=np.uint8), (0, 0), 2)
    soft = np.zeros(g.shape, np.float32)
    soft[-6:, 100:260] = 1  # 6 rows of a head: a crop 14 rows high with the narrow margin
    cfg = EffChained(3, snap=1e-3, snap_r=8, snap_scale=4, margin=(0.08, 8))
    cfg.flow = cfg.make_flow()
    out, _ = cfg._step(soft, g, g)
    assert out.shape == g.shape and 0 <= out.min() and 0.3 < out.max() <= 1 and not out[:-30].any()
