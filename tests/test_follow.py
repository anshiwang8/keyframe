"""keyframe_lab.follow on synthetic scenes: no model, dataset or NPU."""

import cv2
import numpy as np
import pytest

from keyframe_lab.follow import (
    COASTING,
    LOCKED,
    LOST,
    FollowConfig,
    Follower,
    apply_h,
    camera_motion,
    similarity,
)
from keyframe_lab.ort_seg import Instance

W, H = 640, 360
RED, BLUE = (40, 40, 220), (220, 60, 30)


def background(seed=0, w=1400, h=900):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(60, 190, (h // 12, w // 12, 3), np.uint8), (w, h))
    return cv2.GaussianBlur(img, (5, 5), 0)


BG = background()


def scene(people, cam=(300, 200)):
    """People are (cx, cy, height, color) in frame pixels; the camera pans over BG."""
    f = BG[cam[1] : cam[1] + H, cam[0] : cam[0] + W].copy()
    for cx, cy, h, color in people:
        w = max(h // 3, 4)
        x0, y0 = int(cx - w / 2), int(cy - h / 2)
        cv2.rectangle(f, (x0, y0), (x0 + w - 1, y0 + h // 2 - 1), color, -1)
        cv2.rectangle(f, (x0, y0 + h // 2), (x0 + w - 1, y0 + h - 1), (60, 50, 45), -1)
    return f


class Detector:
    """Finds the drawn people exactly, only if they are inside the region it is shown and tall
    enough after the crop is shrunk to the model input."""

    in_hw = (288, 512)

    def __init__(self, min_input_px=0):
        self.people, self.regions, self.min_px = [], [], min_input_px

    def instances(self, frame, region=None, conf=None):
        self.regions.append(region)
        x0, y0, x1, y1 = region or (0, 0, W, H)
        scale = min(288 / (y1 - y0), 512 / (x1 - x0))
        out = []
        for cx, cy, h, _ in self.people:
            w = max(h // 3, 4)
            bx, by = int(cx - w / 2), int(cy - h / 2)
            inside = bx >= x0 and by >= y0 and bx + w <= x1 and by + h <= y1
            if inside and h * scale >= self.min_px:
                box = (float(bx), float(by), float(bx + w), float(by + h))
                out.append(Instance(box, 0.9, np.ones((h, w), bool), (bx, by)))
        return out


def box_of(p):
    w = max(p[2] // 3, 4)
    x0, y0 = int(p[0] - w / 2), int(p[1] - p[2] / 2)
    return x0, y0, x0 + w, y0 + p[2]


def off(out, p):
    return np.hypot(out.center[0] - p[0], out.center[1] - p[1])


def run(track, cfg=None, others=lambda t: [], cam=lambda t: (300, 200), det=None, visible=None):
    det = det or Detector()
    f = Follower(det, cfg)
    outs = []
    for t, p in enumerate(track):
        shown = visible is None or visible(t)
        det.people = others(t) + ([p] if shown else [])
        frame = scene(others(t) + ([p] if shown else []), cam(t))
        outs.append(f.start(frame, box_of(p)) if t == 0 else f.step(frame))
    return outs, det


def test_follows_with_a_call_every_third_frame():
    track = [(150 + 4 * t, 180 + t, 60, RED) for t in range(30)]
    outs, det = run(track)
    assert max(off(o, p) for o, p in zip(outs, track)) < 4
    assert [o.called for o in outs] == [t % 3 == 0 for t in range(30)]
    assert all(o.state == LOCKED for o in outs) and len(det.regions) == 10
    m = outs[4].mask()  # an in-between frame still has a mask on the person
    assert m.shape == (H, W) and m[int(track[4][1]), int(track[4][0])]


def test_zoom_shows_a_crop_and_finds_a_person_the_full_frame_cannot():
    track = [(200 + 2 * t, 150, 24, RED) for t in range(20)]
    zoomed, det = run(track, det=Detector(min_input_px=30))
    assert zoomed[-1].state == LOCKED and off(zoomed[-1], track[-1]) < 4
    x0, y0, x1, y1 = det.regions[-1]
    assert y1 - y0 < H / 2 and abs((x1 - x0) / (y1 - y0) - 512 / 288) < 0.02
    full, det = run(track, FollowConfig(zoom=False), det=Detector(min_input_px=30))
    assert set(det.regions) == {None} and full[-1].state != LOCKED


def test_does_not_switch_to_another_person_crossing():
    track = [(200 + 5 * t, 180, 60, RED) for t in range(40)]
    others = lambda t: [(400 - 5 * t, 182, 60, BLUE)]  # noqa: E731  meets the target at t = 20
    outs, _ = run(track, others=others)
    assert max(off(o, p) for o, p in zip(outs, track)) < 12
    assert off(outs[-1], track[-1]) < 4


class Merging(Detector):
    """Reports two people whose boxes overlap by a third of a body as one box around both."""

    def instances(self, frame, region=None, conf=None):
        found = super().instances(frame, region, conf)
        if len(found) == 2:
            a, b = found
            overlap = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
            if overlap > (a.box[2] - a.box[0]) / 3:
                box = (*np.minimum(a.box[:2], b.box[:2]), *np.maximum(a.box[2:], b.box[2:]))
                x0, y0, x1, y1 = map(int, box)
                return [Instance(box, 0.9, np.ones((y1 - y0, x1 - x0), bool), (x0, y0))]
        return found


def test_two_people_detected_as_one_do_not_swap():
    track = [(200 + 3 * t, 170, 60, RED) for t in range(60)]
    others = lambda t: [(380 - 3 * t, 196, 60, BLUE)]  # noqa: E731  they overlap around t = 30
    outs, _ = run(track, others=others, det=Merging())
    assert any(o.contact for o in outs)
    near = [o.called for o in outs if o.contact]
    assert sum(near) >= len(near) - 1  # the detector runs on every frame during contact
    assert off(outs[-1], track[-1]) < 4 and outs[-1].state == LOCKED
    heights = [o.box[3] - o.box[1] for o in outs]
    assert max(heights) < 75  # never took over the box around both people


def test_coasts_past_an_occluder_at_walking_pace():
    track = [(150 + 3 * t, 180, 60, RED) for t in range(70)]
    outs, _ = run(track, visible=lambda t: not 24 <= t < 30)
    assert outs[29].state == COASTING and off(outs[29], track[29]) < 6
    assert outs[31].state == LOCKED and off(outs[-1], track[-1]) < 4


def test_camera_motion_is_recovered_and_removed_from_the_velocity():
    a, b = scene([], (300, 200)), scene([], (312, 193))  # the camera pans right and up
    small = [
        cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=3)
        for i in (a, b)
    ]
    M = camera_motion(*small)
    assert np.allclose(apply_h(M, 100, 100), (88, 107), atol=0.6)
    flat = np.full((90, 160), 128, np.uint8)
    assert camera_motion(flat, flat) is None  # nothing to track: say so, do not guess

    # a person standing still in the world while the camera pans 6 px per frame
    track = [(400 - 6 * t, 180, 60, RED) for t in range(25)]
    outs, _ = run(track, cam=lambda t: (300 + 6 * t, 200))
    assert np.hypot(*outs[-1].velocity) < 0.7
    assert max(off(o, p) for o, p in zip(outs, track)) < 4


def test_given_homography_replaces_the_estimate():
    jump = [0, 0, 0, 0, 45, 45]  # one 45 px camera jump between two detector calls
    track = [(300 - j, 180, 60, RED) for j in jump]
    det = Detector()
    f = Follower(det, FollowConfig(every=10, camera=None))
    for t, p in enumerate(track):
        det.people = [p]
        frame = scene([p], (300 + jump[t], 200))
        H3 = np.eye(3)
        if t:
            H3[0, 2] = jump[t - 1] - jump[t]
        out = f.start(frame, box_of(p)) if t == 0 else f.step(frame, H3)
    assert not out.called and off(out, track[-1]) < 3


def test_missed_detections_widen_the_crop_then_report_lost_then_find_again():
    track = [(200, 180, 50, RED)] * 10 + [(260, 150, 50, RED)] * 40
    hidden = range(10, 30)
    outs, det = run(track, FollowConfig(max_miss=5), visible=lambda t: t not in hidden)
    assert outs[9].state == LOCKED
    assert outs[13].state == COASTING and all(o.called for o in outs[13:30])
    heights = [r[3] - r[1] for r in det.regions[4:9] if r]
    assert heights == sorted(heights) and heights[-1] > heights[0]
    assert outs[29].state == LOST and outs[29].confidence == 0 and not outs[29].mask().any()
    assert outs[-1].state == LOCKED and off(outs[-1], track[-1]) < 3


def test_a_biased_zoom_estimate_does_not_change_the_expected_size():
    track = [(200, 180, 50, RED)] * 200
    det, zoom = Detector(), np.diag([1.004, 1.004, 1.0])
    f = Follower(det, FollowConfig(max_miss=3))
    for t, p in enumerate(track):
        det.people = [] if 10 <= t < 180 else [p]
        frame = scene(det.people)
        out = f.start(frame, box_of(p)) if t == 0 else f.step(frame, zoom)
    assert abs(f.size[1] - 50) < 3 and out.state == LOCKED and off(out, track[-1]) < 3


def test_lost_target_is_not_replaced_by_someone_else():
    track = [(200, 180, 50, RED)] * 60
    others = lambda t: [(420, 200, 50, BLUE)]  # noqa: E731
    outs, _ = run(track, FollowConfig(max_miss=3), others=others, visible=lambda t: t < 10)
    assert outs[-1].state == LOST


def test_target_at_the_frame_edge_and_tiny_boxes_do_not_crash():
    track = [(10 - t, 8, 12, RED) for t in range(12)]
    outs, _ = run(track)
    assert len(outs) == 12 and all(np.isfinite(o.box).all() for o in outs)
    with pytest.raises(RuntimeError):
        Follower(Detector()).step(scene([]))


def test_similarity_is_neutral_without_a_signature():
    v = np.ones(4) / 2
    assert 0.8 < similarity(None, v) < 0.84 and similarity(v, v) == 1.0
