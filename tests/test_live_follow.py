"""LiveFollower and the simulated onboard computer, on the synthetic scenes of test_follow.py."""

import sys
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from keyframe_lab.follow import (
    COASTING,
    LOCKED,
    LOST,
    Follow,
    FollowConfig,
    Follower,
    LiveFollower,
)
from keyframe_lab.onboard import Cost, Onboard

sys.path.insert(0, str(Path(__file__).parent))
from test_follow import BG, BLUE, RED, Detector, H, W, box_of, off  # noqa: E402

CLOTHES = {}


def clothes(h, color):
    """A person with a pattern. Optical flow has nothing to hold on to inside a flat color."""
    if (h, color) not in CLOTHES:
        w = max(h // 3, 4)
        noise = np.random.default_rng(sum(color)).normal(0, 90, (h, w, 3)).astype(np.float32)
        cloth = cv2.GaussianBlur(noise, (0, 0), 1.5) + np.array(color, np.float32)
        CLOTHES[h, color] = np.clip(cloth, 0, 255).astype(np.uint8)
    return CLOTHES[h, color]


def scene(people, cam=(300, 200)):
    f = BG[cam[1] : cam[1] + H, cam[0] : cam[0] + W].copy()
    for p in people:
        x0, y0, x1, y1 = box_of(p)
        a, b, c, d = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if a < c and b < d:
            f[b:d, a:c] = clothes(p[2], p[3])[b - y0 : d - y0, a - x0 : c - x0]
    return f


class Late:
    """A worker whose results arrive a fixed number of steps after they were asked for."""

    def __init__(self, steps):
        self.steps, self.job = steps, None

    def submit(self, f, *args):
        self.job = [self.steps, f(*args)]

    def poll(self):
        if self.job is None:
            return None
        self.job[0] -= 1
        if self.job[0] > 0:
            return None
        (_, result), self.job = self.job, None
        return result

    def drop(self):
        self.job = None

    def close(self):
        pass


def fly(track, late=1, cfg=None, others=lambda t: [], cam=lambda t: (300, 200), visible=None):
    det = Detector()
    f = LiveFollower(det, cfg, worker=Late(late))
    outs = []
    for t, p in enumerate(track):
        people = others(t) + ([p] if visible is None or visible(t) else [])
        det.people = people
        frame = scene(people, cam(t))
        outs.append(f.start(frame, box_of(p)) if t == 0 else f.step(frame))
    return outs, det


@pytest.mark.parametrize("late", [1, 2, 5])
def test_late_detections_keep_it_on_a_moving_person(late):
    track = [(150 + 5 * t, 180 + t, 60, RED) for t in range(60)]
    outs, det = fly(track, late)
    assert max(off(o, p) for o, p in zip(outs, track)) < 5
    assert all(o.state == LOCKED for o in outs)
    asked = [t for t, o in enumerate(outs) if o.called]
    assert np.diff(asked[1:]).min() >= max(3, late)  # one at a time, and only when due
    m = outs[40].mask()
    assert m[int(track[40][1]), int(track[40][0])]


def test_a_fast_person_and_a_panning_camera_with_detections_five_frames_late():
    pan = lambda t: (300 + 9 * t, 200)  # noqa: E731
    track = [(320 + 4 * t, 180, 60, RED) for t in range(50)]  # in the picture; 13 px in the world
    outs, _ = fly(track, 5, cam=pan)
    assert max(off(o, p) for o, p in zip(outs, track)) < 8


def test_somebody_else_crossing_is_not_taken_for_the_target():
    track = [(200 + 5 * t, 180, 60, RED) for t in range(40)]
    others = lambda t: [(400 - 5 * t, 182, 60, BLUE)]  # noqa: E731
    outs, _ = fly(track, 2, others=others)
    assert off(outs[-1], track[-1]) < 5 and outs[-1].state == LOCKED


def test_lost_and_found_again():
    track = [(200, 180, 50, RED)] * 10 + [(250, 160, 50, RED)] * 60
    outs, _ = fly(track, 2, FollowConfig(max_miss=4), visible=lambda t: not 10 <= t < 45)
    assert outs[44].state == LOST and outs[44].confidence == 0
    assert outs[-1].state == LOCKED and off(outs[-1], track[-1]) < 4


def test_nobody_jumps_a_body_length_between_two_pictures():
    """The target disappears, and somebody dressed alike stands two body widths further on."""
    track = [(200 + 2 * t, 180, 60, RED) for t in range(24)]
    det = Detector()
    f = Follower(det, FollowConfig(every=1))
    for t, p in enumerate(track):
        other = (p[0] + 90, 180, 60, RED)
        det.people = [other] if t >= 20 else [p, other]
        out = f.step(scene(det.people)) if t else f.start(scene(det.people), box_of(p))
    assert out.state == COASTING and off(out, track[-1]) < 6


def test_a_box_around_two_people_is_not_taken_for_one():
    """The companion was never detected separately before both become one box."""
    track = [(200 + 2 * t, 180, 60, RED) for t in range(40)]
    det = Detector()
    f = Follower(det, FollowConfig(every=1))
    for t, p in enumerate(track):
        friend = (p[0] + 22, 184, 60, RED)
        det.people = [p] if t < 15 else [(p[0] + 11, 182, 100, RED)]  # five thirds of the size
        out = f.step(scene([friend, p])) if t else f.start(scene([friend, p]), box_of(p))
        assert off(out, p) < 6 and out.box[3] - out.box[1] < 70
    assert out.state == LOCKED


@pytest.mark.parametrize("cls", [Follower, LiveFollower])
def test_a_failing_detector_does_not_lose_somebody_who_is_still_followed(cls):
    track = [(150 + 2 * t, 180, 60, RED) for t in range(130)]
    det, outs = Detector(), []
    f = cls(det) if cls is Follower else cls(det, worker=Late(2))
    for t, p in enumerate(track):
        det.people = [] if t >= 10 else [p]
        outs.append(f.step(scene([p])) if t else f.start(scene([p]), box_of(p)))
    assert all(o.state == COASTING and off(o, p) < 4 for o, p in zip(outs[16:66], track[16:66]))
    assert outs[60].age > 1.5  # the guide knows how old the last detection is
    assert sum(o.called for o in outs[30:60]) <= 11  # no need to try on every frame
    assert outs[-1].state == LOST  # but pixels alone are not believed for ever


def test_no_step_waits_for_a_detector_that_hangs():
    release, det = Event(), Detector()
    track = [(150 + 3 * t, 180, 60, RED) for t in range(30)]
    det.people = [track[0]]
    f = LiveFollower(det)
    f.start(scene([track[0]]), box_of(track[0]))
    det.instances = lambda *a: release.wait(timeout=10) and []
    for p in track[1:]:
        out = f.step(scene([p]))
    assert off(out, track[-1]) < 4  # 29 frames on optical flow alone
    assert f.worker.job is not None and not f.worker.job.done()
    release.set()
    f.close()


def test_errors_of_the_detector_are_not_swallowed():
    det = Detector()
    f = LiveFollower(det)
    p = (200, 180, 60, RED)
    det.people = [p]
    f.start(scene([p]), box_of(p))

    def broken(*_):
        raise RuntimeError("device lost")

    det.instances = broken
    with pytest.raises(RuntimeError, match="device lost"):
        for _ in range(200):
            f.step(scene([p]))
            if f.worker.job is not None:
                f.worker.job.exception()
    f.close()


def test_the_caller_may_reuse_its_frame_buffer():
    track = [(150 + 5 * t, 180, 60, RED) for t in range(30)]
    det, f = Detector(), None
    buffer = np.empty_like(scene([]))
    f = LiveFollower(det, worker=Late(3))
    for t, p in enumerate(track):
        det.people = [p]
        buffer[:] = scene([p])
        out = f.start(buffer, box_of(p)) if t == 0 else f.step(buffer)
    want, _ = fly(track, 3)
    assert out.box == want[-1].box


def computer(cls, slow, **cfg):
    det = Detector()
    return Onboard(cls(det, FollowConfig(**cfg)), Cost(carry=5, call=30), slow), det


def test_a_waiting_follower_skips_the_frames_that_arrive_while_it_works():
    c, det = computer(Follower, 4, every=1)  # 120 ms per step: every fourth frame at 30 fps
    p = (200, 180, 60, RED)
    det.people = [p]
    c.start(scene([p]), box_of(p))
    taken = [t for t in range(1, 25) if c.offer(scene([p]), t / 30)]
    assert taken == [1, 5, 9, 13, 17, 21]
    out, known = c.offer(scene([p]), 25 / 30)
    assert out.called and known == pytest.approx(25 / 30 + 0.12)


def test_a_live_follower_uses_every_frame_and_gets_its_detections_late():
    c, det = computer(LiveFollower, 4)  # 20 ms per step, a detection takes 120 ms more
    track = [(150 + 4 * t, 180, 60, RED) for t in range(40)]
    det.people = [track[0]]
    c.start(scene([track[0]]), box_of(track[0]))
    asked = []
    for t, p in enumerate(track[1:], 1):
        det.people = [p]
        out, known = c.offer(scene([p]), t / 30)
        assert known == pytest.approx(t / 30 + 0.02) and off(out, p) < 6
        asked += [t] * out.called
    # Asked on frame 3, done 140 ms later: handed over on frame 8, when the next one is due.
    assert asked[:4] == [3, 8, 13, 18]


def test_catching_up_takes_the_time_it_takes():
    det = Detector()
    c = Onboard(LiveFollower(det, FollowConfig()), Cost(carry=5, call=30, again=2), 4)
    p = (200, 180, 60, RED)
    det.people = [p]
    c.start(scene([p]), box_of(p))
    c.follower.step = lambda *a, **k: Follow(LOCKED, box_of(p), 1.0, False)
    c.follower.caught_up = 6
    assert c.offer(scene([p]), 1.0)[1] == pytest.approx(1.0 + 0.004 * (5 + 6 * 2))
