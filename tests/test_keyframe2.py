"""Keyframe2: what it shares with the older pipeline, and each thing it adds."""

import json
from pathlib import Path
from threading import Event, get_ident

import cv2
import numpy as np
import pytest

from keyframe_lab import scratch
from keyframe_lab.edge_net import EdgeNet, prepare
from keyframe_lab.eff import EffChained, EffPipeline
from keyframe_lab.keyframe2 import Keyframe2, State, is_cut, moved, thumbnail
from keyframe_lab.models import SegResult
from keyframe_lab.zoom import crop_for

ROOT = Path(__file__).resolve().parents[1]
H, W = 180, 320


def texture(h=H, w=W, seed=1):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), (0, 0), 3)


def landscape(seed, h=H, w=W):
    """A picture with large bright and dark areas, like a real scene and unlike `texture`."""
    big = np.random.default_rng(seed).random((h, w)).astype(np.float32)
    big = cv2.normalize(cv2.GaussianBlur(big, (0, 0), 20), None, 20, 200, cv2.NORM_MINMAX)
    return (big[..., None] + texture(h, w, seed) / 5).astype(np.uint8)


def disc(cx, cy, r, h=H, w=W):
    y, x = np.ogrid[:h, :w]
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def scene(n, people, h=H, w=W, seed=1, back=None):
    """`people`: (x, y, radius, dx) of textured discs over a still background. -> frames, masks"""
    back, coat = texture(h, w, seed) if back is None else back, 255 - texture(h, w, seed + 1) // 2
    frames, masks = [], []
    for t in range(n):
        f, one = back.copy(), []
        for x, y, r, dx in people:
            m = disc(x + dx * t, y, r, h, w)
            f[m] = np.roll(coat, int(dx * t), 1)[m]
            one.append(m)
        f[0, 0] = t  # so that a still picture has distinct frames too
        frames.append(f)
        masks.append(one)
    return frames, masks


class Detector:
    """Serves masks by frame content, like a real detector: copies of a frame work too."""

    def __init__(self, frames, masks, hold=None):
        self.by = {f.tobytes(): i for i, f in enumerate(frames)}
        self.masks, self.hold, self.calls, self.regions, self.threads = masks, hold, [], [], []

    def __call__(self, frame, region=None):
        t = self.by[frame.tobytes()]
        self.calls.append(t)
        self.regions.append(region)
        self.threads.append(get_ident())
        if self.hold is not None and len(self.calls) > 1:
            assert self.hold.wait(timeout=5)
        m = self.masks[t].copy()
        if region is not None:
            x0, y0, x1, y1 = region
            inside = np.zeros_like(m)
            inside[y0:y1, x0:x1] = m[y0:y1, x0:x1]
            m = inside
        return SegResult(m, 0)

    def mask(self, frame, region):
        return self(frame, region).mask


def union(masks):
    return [np.logical_or.reduce(m) for m in masks]


def overlap(a, b):
    return np.logical_and(a, b).sum() / np.logical_or(a, b).sum()


def play(pipe, frames):
    out = [(m.copy(), i) for m, i in pipe.run(frames)]
    pipe.close()
    return out


@pytest.mark.parametrize("size", [(180, 320), (181, 323)])
def test_without_its_additions_it_is_the_older_pipeline(size):
    frames, masks = scene(9, [(90, 90, 40, 5), (230, 70, 22, -3)], *size)
    masks = union(masks)
    old = EffPipeline(
        Detector(frames, masks),
        EffChained(4, snap=1e-3, snap_r=8, snap_key=True, snap_scale=4, margin=(0.08, 8)),
    )
    new = Keyframe2(Detector(frames, masks), every=4, looks=0, compact_area=None, snap_r=8)
    for f, (got, info) in zip(frames, play(new, frames), strict=True):
        want, meta = old.step(f)
        np.testing.assert_array_equal(got, want)
        assert info["keyframe"] == meta["keyframe"]


@pytest.mark.parametrize("size", [(240, 426), (241, 427)])
def test_a_large_person_is_carried_at_half_resolution(size):
    frames, masks = scene(6, [(200, 120, 85, 4)], *size)
    masks = union(masks)
    pipe = Keyframe2(Detector(frames, masks), every=6, compact_area=10_000)
    rows = play(pipe, frames)
    assert [i["compact"] for _, i in rows] == [False] + [True] * 5
    for (got, _), want in zip(rows, masks):
        assert got.shape == size and got.dtype == bool
        assert overlap(got, want) > 0.93
    full = Keyframe2(Detector(frames, masks), every=6, compact_area=None)
    assert all(overlap(a, b) > 0.97 for (a, _), (b, _) in zip(rows, play(full, frames)))


@pytest.mark.parametrize("dx, r", [(36, 24), (-48, 40), (3, 30)])
def test_a_jump_beyond_the_reach_of_the_flow_is_followed(dx, r):
    frames, both = scene(4, [(90 if dx > 0 else 230, 90, r, dx)])
    det = Detector(frames, union(both))
    rows = play(Keyframe2(det, every=8), frames)
    assert det.calls == [0]
    assert min(overlap(m, both[t][0]) for t, (m, _) in enumerate(rows)) > 0.85


def test_moving_a_state_keeps_it_inside_the_frame():
    soft = np.arange(12, dtype=np.float32).reshape(3, 4)
    state = State((5, 8, 10, 14), soft, 1, soft.astype(np.uint8))
    same = moved(state, 2, -1, (20, 30))
    assert same.box == (4, 7, 12, 16) and same.soft is not None
    cut = moved(state, 18, 0, (20, 30))
    assert cut.box == (5, 8, 28, 30)
    np.testing.assert_array_equal(cut.soft, soft[:, :2])
    np.testing.assert_array_equal(cut.missed, soft[:, :2])
    assert moved(state, 40, 0, (20, 30)).empty
    half = moved(State((5, 8, 10, 14), soft, 2), -24, 4, (40, 60))
    assert half.box == (7, 10, 0, 2) and half.scale == 2
    np.testing.assert_array_equal(half.soft, soft[:, 2:])


def test_somebody_the_detector_misses_is_remembered_for_two_looks():
    frames, both = scene(16, [(80, 90, 30, 1), (240, 90, 30, 1)])
    masks = union(both)
    left = [m[0] for m in both]
    seen = [masks[t] if t < 3 else left[t] for t in range(16)]  # the right one is never seen again
    rows = play(Keyframe2(Detector(frames, seen), every=3, looks=2), frames)
    right = [overlap(m & (np.arange(W) > 160), both[t][1]) for t, (m, _) in enumerate(rows)]
    assert min(right[:9]) > 0.85  # looks at 3 and 6 miss, the one at 9 gives up
    assert max(right[9:]) == 0
    assert [i["remembered"] for _, i in rows] == [False] * 3 + [True] * 6 + [False] * 7
    assert all(overlap(m & (np.arange(W) <= 160), left[t]) > 0.85 for t, (m, _) in enumerate(rows))


def test_being_found_again_clears_the_count():
    frames, both = scene(19, [(80, 90, 30, 0), (240, 90, 30, 0)])
    masks = union(both)
    seen = [both[t][0] if 3 <= t < 9 or t >= 12 else masks[t] for t in range(19)]
    rows = play(Keyframe2(Detector(frames, seen), every=3, looks=2), frames)
    there = [m[90, 240] for m, _ in rows]
    assert there == [True] * 18 + [False]  # missed at 3 and 6, seen at 9, missed at 12, 15 and 18


def test_everybody_missed_at_once_is_remembered_too():
    frames, both = scene(5, [(160, 90, 35, 0)])
    seen = [m if t != 2 else np.zeros_like(m) for t, m in enumerate(union(both))]
    rows = play(Keyframe2(Detector(frames, seen), every=2, looks=1), frames)
    assert all(overlap(m, both[0][0]) > 0.9 for m, _ in rows)
    rows = play(Keyframe2(Detector(frames, seen), every=2, looks=0), frames)
    assert not rows[2][0].any() and not rows[3][0].any() and rows[4][0].any()


def test_a_mask_that_lags_behind_is_not_a_second_person():
    frames, both = scene(7, [(60, 90, 30, 0)])
    # The detector says the person moved by most of a radius while the picture stood still.
    seen = [disc(60 + 24 * (t >= 3), 90, 30) for t in range(7)]
    rows = play(Keyframe2(Detector(frames, seen), every=3, looks=2), frames)
    assert not any(i["remembered"] for _, i in rows)
    assert overlap(rows[3][0], seen[3]) > 0.9


def test_timed_calls_are_rarer_in_calm_scenes():
    still, masks = scene(20, [(160, 90, 40, 0)])
    timed = dict(budget=64, every=8)
    calls = [
        t
        for t, (_, i) in enumerate(play(Keyframe2(Detector(still, union(masks)), **timed), still))
        if i["keyframe"]
    ]
    assert calls == [0, 8, 16]
    # The person's picture flickers strongly, the background does not: a busy foreground.
    busy = [f.copy() for f in still]
    for t in range(1, 20, 2):
        busy[t][disc(160, 90, 48)] = np.clip(busy[t][disc(160, 90, 48)].astype(int) + 70, 0, 255)
    calls = [
        t
        for t, (_, i) in enumerate(play(Keyframe2(Detector(busy, union(masks)), **timed), busy))
        if i["keyframe"]
    ]
    assert calls[:4] == [0, 2, 4, 6]


def test_a_cut_is_looked_at_at_once():
    still, masks = scene(5, [(160, 90, 40, 0)], back=landscape(1))
    other = scene(6, [], back=landscape(2) // 6)[0]
    for t, f in enumerate(other):
        f[0, 0] = 100 + t
    seen = union(masks) + [np.zeros((H, W), bool)] * 6
    cut = still + other
    rows = play(Keyframe2(Detector(cut, seen), every=8), cut)
    assert rows[5][1]["keyframe"] and rows[5][1]["cut"]
    assert not rows[5][0].any()  # nobody is carried across a cut


@pytest.mark.parametrize("background", [False, True])
def test_nobody_is_remembered_across_a_cut_between_equally_bright_scenes(background):
    before, both = scene(7, [(160, 90, 40, 0)], back=landscape(1))
    after, _ = scene(9, [], back=landscape(3))
    assert abs(np.mean(before[-1]) - np.mean(after[0])) < 20
    for f in after:
        f[0, 1] = 200  # so that all frames differ
    seen = union(both) + [np.zeros((H, W), bool)] * 9
    pipe = Keyframe2(Detector(before + after, seen), every=3, looks=2, background=background)
    rows = play(pipe, before + after)
    assert [t for t, (_, i) in enumerate(rows) if i["cut"]] == [7]
    assert not rows[7][1]["deferred"]  # the first picture of the new scene waits for the detector
    assert rows[6][0].any() and not any(m.any() for m, _ in rows[7:])


def test_what_counts_as_a_cut():
    wide = cv2.cvtColor(texture(H, 3 * W, seed=5), cv2.COLOR_BGR2GRAY)
    wide = cv2.GaussianBlur(wide, (0, 0), 6)
    wide = cv2.normalize(wide, None, 0, 255, cv2.NORM_MINMAX)
    a, b, other = (thumbnail(wide[:, x : x + W]) for x in (0, 48, 2 * W))
    assert np.mean(cv2.absdiff(a, b) > 15) > 0.5  # a pan by 48 pixels changes most of the picture
    for past in ([a], [a, a], [a, a, a]):
        assert not is_cut(b, past) and not is_cut(a, past)
        assert is_cut(other, past) and is_cut(np.zeros_like(a), past) and is_cut(255 - a, past)
        dimmed = (a * 0.6).astype(np.uint8)
        assert not is_cut(dimmed, past)  # the light went down, the scene is the same
    # Where every picture is unlike the one before, one more is not a cut.
    flicker = [thumbnail(cv2.cvtColor(landscape(s), cv2.COLOR_BGR2GRAY)) for s in (0, 2, 3, 5)]
    assert is_cut(flicker[0], flicker[1:2]) and not is_cut(flicker[0], flicker[1:])
    for size in ((2, 2), (2, 11), (6, 8)):  # thumbnails of very small frames
        noise = (np.arange(np.prod(size)).reshape(size) * 9 % 251).astype(np.uint8)
        assert is_cut(np.full(size, 200, np.uint8), [noise] * 3) in (True, False)
        assert not is_cut(noise, [noise] * 3)


def test_with_timed_calls_an_empty_picture_is_checked_every_third_frame():
    frames, _ = scene(8, [])
    none = [np.zeros((H, W), bool)] * 8
    rows = play(Keyframe2(Detector(frames, none), budget=64, every=8), frames)
    assert [t for t, (_, i) in enumerate(rows) if i["keyframe"]] == [0, 3, 6]
    assert not any(m.any() for m, _ in rows)


def test_background_looks_never_delay_their_own_frame():
    frames, both = scene(7, [(120, 90, 35, 3)])
    release = Event()
    det = Detector(frames, union(both), hold=release)
    pipe = Keyframe2(det, every=2, background=True)
    it = pipe.run(frames)
    next(it), next(it)
    mask, info = next(it)  # frame 2 asks for a look that cannot finish yet
    assert info["deferred"] and overlap(mask, both[2][0]) > 0.85
    release.set()
    rest = [(m.copy(), i) for m, i in it]
    pipe.close()
    assert rest[0][1]["lag"] == 1 and [i["keyframe"] for _, i in rest] == [False, True, False, True]
    assert det.calls == [0, 2, 4, 6]  # the last one is drained as well
    assert det.threads[0] == get_ident() and get_ident() not in det.threads[1:]
    # From the frame after a look on, the result is that of a pipeline that waited for it.
    wait = Keyframe2(Detector(frames, union(both)), every=2)
    for t, (m, _) in enumerate(play(wait, frames)):
        if t in (1, 3, 5):
            np.testing.assert_array_equal(m, ([None] * 3 + [r[0] for r in rest])[t] if t > 2 else m)


def test_background_survives_a_caller_that_reuses_its_frame_buffer():
    frames, both = scene(8, [(120, 90, 35, 3)])

    def camera():
        buffer = np.empty_like(frames[0])
        for f in frames:
            buffer[:] = f
            yield buffer

    kwargs = dict(every=2, background=True)
    a = play(Keyframe2(Detector(frames, union(both)), **kwargs), frames)
    b = play(Keyframe2(Detector(frames, union(both)), **kwargs), camera())
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b, strict=True))


def test_a_failing_background_look_is_reported():
    frames, both = scene(4, [(120, 90, 35, 0)])
    det = Detector(frames, union(both))

    def heavy(frame):
        if len(det.calls) == 1:
            raise RuntimeError("device lost")
        return det(frame)

    pipe = Keyframe2(heavy, every=3, background=True)
    with pytest.raises(RuntimeError, match="device lost"):
        list(pipe.run(frames))
    pipe.close()


@pytest.mark.parametrize("background", [False, True])
def test_output_never_depends_on_later_frames(background):
    frames, both = scene(12, [(90, 90, 40, 4), (230, 70, 22, -3)])
    masks = union(both)
    kwargs = dict(budget=40, every=8, background=background)
    whole = play(Keyframe2(Detector(frames, masks), **kwargs), frames)
    part = play(Keyframe2(Detector(frames, masks), **kwargs), frames[:7])
    for (a, i), (b, j) in zip(part, whole):
        np.testing.assert_array_equal(a, b)
        assert i["keyframe"] == j["keyframe"]


def test_zoom_alternates_with_the_whole_frame_and_falls_back():
    frames, both = scene(10, [(150, 90, 18, 0)])
    det = Detector(frames, union(both))
    pipe = Keyframe2(det, every=2, zoom=True, scan=2)
    rows = play(pipe, frames)
    assert [r is not None for r in det.regions] == [False, True, False, True, False]
    x0, y0, x1, y1 = det.regions[1]
    assert x0 < 132 and x1 > 168 and y0 < 72 and y1 > 108 and (x1 - x0) < 0.6 * W
    assert abs((x1 - x0) / (y1 - y0) - 512 / 288) < 0.05
    assert all(overlap(m, both[0][0]) > 0.85 for m, _ in rows)
    # Nobody in the crop: the whole frame is searched for the same look.
    gone = [union(both)[0]] * 2 + [np.zeros((H, W), bool)] * 8
    det = Detector(frames, gone)
    play(Keyframe2(det, every=2, zoom=True, scan=2, looks=0), frames[:4])
    assert det.calls == [0, 2, 2] and [r is None for r in det.regions] == [True, False, True]


def test_how_long_a_newcomer_outside_the_zoomed_part_goes_unseen():
    """The worst case over all moments of entry, with the released settings and a detector that
    never misses: the numbers in the limits of README.md and docs/unseen/README.md."""
    n = 40
    frames, masks = scene(n, [(50, 90, 14, 0), (285, 90, 14, 0)])
    alone, _ = scene(n, [(50, 90, 14, 0)])
    specs = json.loads((ROOT / "docs/unseen/specs.json").read_text(encoding="utf-8"))

    def worst(settings):
        waits = []
        for enters in range(10, 10 + 4 * settings["every"]):
            shown = alone[:enters] + frames[enters:]
            who = [m if t >= enters else m[:1] for t, m in enumerate(masks)]
            out = play(Keyframe2(Detector(shown, union(who)), **settings), shown)
            seen = [overlap(m & masks[0][1], masks[0][1]) > 0.5 for m, _ in out]
            assert not any(seen[:enters])
            waits.append(seen.index(True) - enters)
        return max(waits)

    assert [worst(s["settings"]) for s in specs] == [5, 7, 6]
    assert [worst(s["settings"] | {"zoom": False}) for s in specs] == [2, 3, 3]


def test_crops_have_the_network_shape_or_are_not_used():
    assert crop_for(np.zeros((H, W), bool), (H, W)) is None
    assert crop_for(disc(160, 90, 85), (H, W)) is None  # fills the frame's height
    small = crop_for(disc(5, 5, 10), (H, W))
    assert small[:2] == (0, 0) and small[2] - small[0] == round(0.45 * W)
    half = np.zeros((H // 2, W // 2), np.uint8)
    half[40:50, 70:90] = 1
    full = np.zeros((H, W), np.uint8)
    full[80:100, 140:180] = 1
    assert crop_for(half, (H, W)) == crop_for(full, (H, W))


def test_edge_net_threshold_is_the_logit_correction():
    rng = np.random.default_rng(0)
    soft = cv2.GaussianBlur(disc(32, 32, 18, 64, 64).astype(np.float32), (0, 0), 4)
    bgr = texture(64, 64)
    d = rng.normal(0, 1.5, (1, 1, 64, 64)).astype(np.float32)
    net = EdgeNet(lambda x: d, 64, 3)
    _, edge = prepare(bgr, soft, 64, 3)
    p = np.clip(soft, 1e-6, 1 - 1e-6)
    want = np.where(edge, 1 / (1 + np.exp(-(np.log(p / (1 - p)) + d[0, 0]))) > 0.5, soft > 0.5)
    np.testing.assert_array_equal(soft > net.threshold(bgr, soft), want)
    assert (want != (soft > 0.5)).any()


def test_edge_net_leaves_people_alone_who_are_too_small_for_it():
    n = 64
    soft = np.zeros((n, n), np.float32)
    soft[disc(18, 32, 14, n, n)] = 1  # most of it lies deeper than a band of 3 pixels
    soft[disc(52, 32, 4, n, n)] = 1  # almost nothing does
    calls = []

    def run(x):
        calls.append(x.shape)
        return np.full((1, 1, n, n), 4, np.float32)

    bgr = texture(n, n)
    limit = EdgeNet(run, n, 3).threshold(bgr, soft)
    assert (limit[:, :36] < 0.5).any() and (limit[:, 40:] == 0.5).all()
    assert (EdgeNet(run, n, 3, core=0).threshold(bgr, soft)[:, 40:] < 0.5).any()
    assert calls == [(1, 4, n, n)] * 2
    soft[:, :40] = 0
    assert EdgeNet(run, n, 3).threshold(bgr, soft) is None and len(calls) == 2


def test_a_crowd_is_served_as_carried():
    people = [(20 + 30 * i, 40 + 50 * j, 5, 0) for i in range(10) for j in range(3)]
    frames, both = scene(4, people)
    masks = union(both)
    grow = EdgeNet(lambda x: np.full((1, 1, 48, 48), 4, np.float32), 48, 3)
    a = play(Keyframe2(Detector(frames, masks), grow, every=3), frames)
    b = play(Keyframe2(Detector(frames, masks), every=3), frames)
    assert all(np.array_equal(x, y) for (x, _), (y, _) in zip(a, b, strict=True))


def test_edge_net_changes_what_is_served_not_what_is_carried():
    frames, both = scene(6, [(160, 90, 40, 0)])
    masks = union(both)
    grow = EdgeNet(lambda x: np.full((1, 1, 48, 48), 4, np.float32), 48, 3)
    kwargs = dict(every=3, compact_area=None)
    plain = play(Keyframe2(Detector(frames, masks), **kwargs), frames)
    grown = play(Keyframe2(Detector(frames, masks), grow, **kwargs), frames)
    for (a, i), (b, _) in zip(plain, grown):
        assert np.array_equal(a, b) if i["keyframe"] else b.sum() > a.sum()  # carried ones only
        assert not (a & ~b).any()
        assert b.sum() < 1.5 * a.sum()  # it would run away if it fed back into the chain
    same = EdgeNet(lambda x: np.zeros((1, 1, 48, 48), np.float32), 48, 3)
    zero = play(Keyframe2(Detector(frames, masks), same, **kwargs), frames)
    assert all(np.array_equal(a, b) for (a, _), (b, _) in zip(plain, zero))


def test_settings_are_checked():
    for bad in (
        dict(every=0),
        dict(looks=-1),
        dict(scan=0),
        dict(budget=0),
        dict(budget=np.nan),
        dict(compact_area=0),
    ):
        with pytest.raises(ValueError):
            Keyframe2(None, **bad)


@pytest.mark.parametrize("size", [(16, 16), (16, 90), (90, 17), (33, 47)])
def test_tiny_frames(size):
    frames, both = scene(5, [(size[1] // 2, size[0] // 2, 6, 1)], *size)
    for masks in (union(both), [np.ones(size, bool)] * 5):
        rows = play(Keyframe2(Detector(frames, masks), every=2), frames)
        assert [m.shape for m, _ in rows] == [size] * 5
    small = [f[:15] for f in frames]
    with pytest.raises(ValueError, match="16 rows"):
        list(Keyframe2(Detector(small, [m[:15] for m in union(both)])).run(small))


def test_empty_state_paints_nothing():
    pipe = Keyframe2(None)
    g = np.zeros((H, W), np.uint8)
    assert pipe.step(State(), g, g).empty
    assert not pipe.painted(State(), (H, W)).any()


def test_scratch_never_hands_out_an_array_that_is_in_use():
    a = scratch.take((700, 700))
    a[:] = 1
    view = a[10:20, 5:9]
    del a
    b = scratch.take((700, 700))  # the view still refers to the first buffer
    b[:] = 2
    assert (view == 1).all()
    first = b.ctypes.data
    del b
    c = scratch.zeros((650, 700))
    assert c.ctypes.data == first and not c.any()  # free again: reused, and cleared
    many = [scratch.take((300, 300)) for _ in range(3 * scratch.KEEP)]
    for i, x in enumerate(many):
        x[:] = i
    assert all((x == i).all() for i, x in enumerate(many))
    d = scratch.copy(np.arange(6, dtype=np.uint8).reshape(2, 3))
    assert d.dtype == np.uint8 and d.tolist() == [[0, 1, 2], [3, 4, 5]]
