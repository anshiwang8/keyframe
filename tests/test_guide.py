"""The guide on known geometry, and the closed loop on a drawn world."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from keyframe_lab.follow import COASTING, LOCKED, LOST, Follow, FollowConfig, Follower, LiveFollower
from keyframe_lab.guide import (
    FOLLOW,
    HOLD,
    RAD,
    SEARCH,
    STOP,
    Command,
    Guide,
    GuideConfig,
    Pose,
    Rates,
    Turning,
    turn,
)
from keyframe_lab.onboard import Cost, Onboard
from keyframe_lab.virtual_camera import Flight, VirtualCamera

sys.path.insert(0, str(Path(__file__).parent))
from test_follow import RED, Detector, background  # noqa: E402

SIZE = (1280, 720)


def project(guide, pose, person, tall=1.7):
    """Box in the picture of somebody standing at (north, east), for a drone at `pose`."""
    pixels = []
    for up in (0.0, tall):
        n, e, z = person[0] - pose.north, person[1] - pose.east, up - pose.height
        ahead = n * math.cos(pose.pan) + e * math.sin(pose.pan)
        right = e * math.cos(pose.pan) - n * math.sin(pose.pan)
        depth = ahead * math.cos(pose.tilt) + z * math.sin(pose.tilt)
        lift = z * math.cos(pose.tilt) - ahead * math.sin(pose.tilt)
        pixels.append((guide.w / 2 + guide.f * right / depth, guide.h / 2 - guide.f * lift / depth))
    (x, feet), (_, head) = pixels
    half = (feet - head) / 6
    return x - half, head, x + half, feet


def seen(box, unseen=0, state=LOCKED):
    return Follow(state, box, 1.0, True, age=unseen / 30)


def test_directions_and_distance_match_the_geometry():
    g = Guide(SIZE)
    for pan, tilt, height in ((0.3, -0.5, 10.0), (-2.9, -0.2, 6.0), (1.0, -1.1, 20.0)):
        pose = Pose(pan, tilt, 5.0, -3.0, height)
        for ahead, side in ((height / math.tan(-tilt), 0.0), (height / math.tan(-tilt) * 1.1, 1.5)):
            spot = (
                pose.north + ahead * math.cos(pan) - side * math.sin(pan),
                pose.east + ahead * math.sin(pan) + side * math.cos(pan),
            )
            box = project(g, pose, spot)
            got = g.direction((box[0] + box[2]) / 2, box[3], pose)
            assert turn(got[0] - pan) == pytest.approx(math.atan2(side, ahead), abs=2e-3)
            assert -got[1] == pytest.approx(math.atan2(height, math.hypot(ahead, side)), abs=2e-3)
            best, least = g._distance(box, pose)
            assert best == pytest.approx(math.hypot(ahead, side), rel=0.02)
            assert best * 0.95 < least <= best  # by size, for somebody as tall as expected
    # Close to the ground, or to the horizon, the size of a person has to do.
    pose = Pose(0, 0, 0, 0, 1.7)
    assert g._distance(project(g, pose, (30, 0)), pose)[0] == pytest.approx(30, rel=0.03)


@pytest.mark.parametrize("height", [-3.0, -0.5, 0.0, 0.5, 1.9, None])
def test_never_moves_over_the_ground_close_to_it(height):
    """The height above the take-off is negative downhill, whatever the ground does there."""
    g = Guide(SIZE)
    for k in range(60):
        out = g.update(seen((600, 200, 640, 320)), k / 30, Pose(0, -0.3, 0, 0, height))
        assert (out.north, out.east) == (0, 0) and g.seen.distance > 0


def test_the_shorter_of_two_distances_decides_what_is_too_close():
    """Uphill the angle says 9 m, but the person fills the picture: do not come closer."""
    g = Guide(SIZE, GuideConfig(distance=4.0, nearest=4.0))
    pose = Pose(0, -0.6, 0, 0, 8.0)
    box = (500, 60, 780, 480)
    assert g._distance(box, pose)[0] > 7 and g._distance(box, pose)[1] < 4
    for k in range(60):
        out = g.update(seen(box), k / 30, pose)
    assert out.north <= 1e-6


def test_after_giving_up_it_waits_for_a_new_choice():
    g = Guide(SIZE)
    pose, box = Pose(0, -0.5, 0, 0, 8.0), (600, 300, 640, 420)
    for k in range(30):
        g.update(seen(box), k / 30, pose)
    for t in (2.0, 23.0):
        out = g.update(seen(box, state=LOST), t, pose)
    assert out.state == STOP
    for k in range(60):
        out = g.update(seen(box), 24 + k / 30, pose)  # somebody comes along
        assert out == Command(STOP)


def fly(person, seconds=20.0, cfg=None, late=0.1, start=(0.0, 0.0), height=8.0, sees=None):
    """A drone with first-order dynamics follows somebody; pictures arrive `late`. -> log"""
    g = Guide(SIZE, cfg)
    pan, tilt = Turning(Rates(0.3, 90 * RAD, 360 * RAD)), Turning(Rates(0.15, 60 * RAD, 600 * RAD))
    n0, e0 = person(0.0)
    pan.angle = math.atan2(e0 - start[1], n0 - start[0])
    tilt.angle = -math.atan2(height - 0.85, math.hypot(n0 - start[0], e0 - start[1]))
    spot, speed, queue, log = np.array(start, float), np.zeros(2), [], []
    command, unseen = None, 0
    for k in range(int(seconds * 30)):
        t = k / 30
        pose = Pose(pan.angle, tilt.angle, *spot, height)
        visible = sees is None or sees(t)
        unseen = 0 if visible else unseen + 1
        state = LOCKED if visible else LOST if unseen > 20 else COASTING
        queue.append((t, pose, seen(project(g, pose, person(t)), unseen, state)))
        while queue and queue[0][0] + late <= t + 1e-9:
            taken, then, what = queue.pop(0)
            command = g.update(what, taken, then, t, pose)
        if command is not None:
            speed += (np.array([command.north, command.east]) - speed) * (1 / 30) / 0.4
            pan.advance(command.pan_rate, 1 / 30)
            tilt.advance(command.tilt_rate, 1 / 30)
        spot = spot + speed / 30
        away = np.array(person(t)) - spot
        off = turn(math.atan2(away[1], away[0]) - pan.angle)
        log.append(
            (t, float(np.hypot(*away)), off, float(np.hypot(*speed)), command and command.state)
        )
    return log


def test_keeps_the_distance_to_somebody_walking():
    log = fly(lambda t: (12 + 1.5 * t, 0.8 * t), 25)
    late = [r for r in log if r[0] > 12]
    assert all(abs(r[1] - 8) < 0.8 for r in late)  # wanted: 8 m
    assert max(abs(r[2]) for r in late) < 2 * RAD
    assert max(r[3] for r in log) <= 5.01


def test_turning_corners_with_half_a_second_of_delay_stays_stable():
    def square(t):  # 8 m sides at 1.4 m/s
        s, k = divmod(1.4 * t, 32)[1], None
        k, d = divmod(s, 8)
        return [(12 + d, 0), (20, d), (20 - d, 8), (12, 8 - d)][int(k)]

    log = fly(square, 60, late=0.5)
    late = [r for r in log if r[0] > 5]
    assert max(abs(r[2]) for r in late) < 15 * RAD  # never close to leaving a 70 degree view
    assert all(4 < r[1] < 13 for r in late)


def test_never_flies_towards_somebody_who_is_too_close():
    log = fly(lambda t: (3.0, 0.0), 8, height=3.0)
    assert min(r[1] for r in log) > 2.9 and log[-1][1] > 6


@pytest.mark.parametrize("late", [0.1, 0.3, 0.5])
@pytest.mark.parametrize("speed", [2.0, 3.0, 4.0, 5.0])
@pytest.mark.parametrize("back", [0.0, 1.4])
def test_a_runner_can_stop_dead_or_turn_round_and_the_drone_stops_in_time(speed, late, back):
    def runner(t):
        return 8 + speed * min(max(t - 2, 0), 13) - back * max(t - 15, 0), 0.0

    log = fly(runner, 24, late=late)
    running = [r for r in log if 12 < r[0] < 15]
    assert all(r[3] > speed - 0.3 for r in running)  # it keeps up with them,
    assert 7.5 < running[-1][1] < 23 and (speed <= 2 or running[-1][1] > 6.5 + speed)  # far back
    assert min(r[1] for r in log if r[0] > 15) > 3.9
    assert log[-1][1] == pytest.approx(8, abs=0.4)


def test_the_speed_from_which_it_can_still_stop():
    g = Guide(SIZE)
    for room, age in ((2.0, 0.0), (4.0, 0.0), (4.0, 0.4), (30.0, 1.0)):
        v = g._stoppable(room, age) + g.cfg.returns  # the gap closes at this speed
        assert v * (g.cfg.react + age) + v**2 / (2 * g.cfg.brake) == pytest.approx(room)
    assert g._stoppable(1) == g._stoppable(0) == g._stoppable(-3) == g._stoppable(2, 9) == 0


def test_brakes_when_the_person_is_out_of_sight_and_never_moves_blindly():
    log = fly(lambda t: (12 + 2 * t, 0), 40, sees=lambda t: t < 10)
    states = {s: [r[0] for r in log if r[4] == s] for s in (FOLLOW, HOLD, SEARCH, STOP)}
    assert states[HOLD] == [] or min(states[HOLD]) > 10  # coasting for up to 0.8 s is following
    assert 10.5 < min(states[SEARCH]) < 11.5
    assert min(states[STOP]) == pytest.approx(min(states[SEARCH]) + 20, abs=0.1)
    assert all(r[3] < 0.05 for r in log if r[0] > 14)
    g = Guide(SIZE)
    for t in (0.0, 0.1):
        g.update(seen((600, 300, 640, 420)), t, Pose(0, -0.5, 0, 0, 8.0))
    out = g.update(seen((0, 0, 1, 1), state=LOST), 99.0, Pose(0, -0.5, 0, 0, 8.0))
    out = g.update(seen((0, 0, 1, 1), state=LOST), 120.0, Pose(0, -0.5, 0, 0, 8.0))
    assert out.state == STOP and out.pan_rate == out.tilt_rate == 0


def test_searches_where_they_went_first_then_swings_wider_to_both_sides():
    g = Guide(SIZE)
    for side in (1, -1):
        g.angle, g.side = SimpleNamespace(rate=np.array([side * 0.01, 0.0])), side
        look = np.array([g._swing(s / 10)[0] for s in range(200)]) / RAD * side
        assert (look[:20] == 0).all() and np.abs(np.diff(look)).max() < 3.01
        ends = [
            look[k] for k in range(1, 199) if (look[k] - look[k - 1]) * (look[k + 1] - look[k]) < 0
        ]
        assert np.round(ends[:4], -1).tolist() == [50, -50, 100, -100]
    g.angle.rate = np.array([-0.5, 0.0])  # leaving to the left: after them at once
    assert g._swing(0.5) == pytest.approx((-15 * RAD, -30 * RAD))


def test_a_late_picture_is_judged_with_the_attitude_it_was_taken_with():
    """The person stands still, the camera has turned by 20 degrees since the picture."""
    g = Guide(SIZE, GuideConfig(distance=None))
    then = Pose(0.0, 0.0)
    box = (620, 300, 660, 420)  # straight ahead
    for k in range(10):
        g.update(seen(box), k / 30, then)
    out = g.update(seen(box), 10 / 30, then, 10 / 30 + 0.3, Pose(20 * RAD, 0.0))
    assert out.pan_rate == pytest.approx(-2.5 * 20 * RAD, rel=0.02)  # turn back


def test_directions_are_followed_across_north():
    g = Guide(SIZE, GuideConfig(distance=None))
    box = (620, 300, 660, 420)
    for k in range(60):
        out = g.update(seen(box), k / 30, Pose(turn(math.pi - 0.1 + 0.2 * k / 30), 0.0))
    assert out.pan_rate == pytest.approx(0.2, abs=0.02)


# ------------------------------------------------------------------ the loop on a drawn world
WORLD = background(3, 2400, 1400)


def person_patch(h=90, w=30, seed=4):
    rng = np.random.default_rng(seed)
    cloth = cv2.GaussianBlur(rng.normal(0, 90, (h, w, 3)).astype(np.float32), (0, 0), 1.5)
    return np.clip(cloth + np.array(RED, np.float32), 0, 255).astype(np.uint8)


PATCH = person_patch()


def world_with(x, y):
    f = WORLD.copy()
    h, w = PATCH.shape[:2]
    x0, y0 = int(x - w / 2), int(y - h / 2)
    f[y0 : y0 + h, x0 : x0 + w] = PATCH
    return f


class WindowDetector(Detector):
    """Finds the drawn person in the window it is shown, by content like a real detector."""

    def instances(self, frame, region=None, conf=None):
        from keyframe_lab.ort_seg import Instance

        x0, y0, x1, y1 = region or (0, 0, frame.shape[1], frame.shape[0])
        part = frame[y0:y1, x0:x1]
        h, w = PATCH.shape[:2]
        if part.shape[0] < h or part.shape[1] < w:
            return []
        fit = cv2.matchTemplate(part, PATCH, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(fit)
        if best < 0.8:
            return []
        x, y = x + x0, y + y0
        box = tuple(float(v) for v in (x, y, x + w, y + h))
        return [Instance(box, 0.9, np.ones((h, w), bool), (x, y))]


@pytest.mark.parametrize("cls, slow", [(Follower, 1), (LiveFollower, 1), (LiveFollower, 4)])
def test_steering_keeps_somebody_in_view_who_would_have_left_it(cls, slow):
    path = lambda t: (700 + 220 * t, 700 + 60 * math.sin(t))  # noqa: E731  px, 220 px/s
    x, y = path(0)
    box = (x - 15, y - 45, x + 15, y + 45)
    c = Onboard(cls(WindowDetector(), FollowConfig(every=3)), Cost(carry=4, call=27), slow)
    flight = Flight.begin(c, world_with(x, y), box, view=(640, 360))
    start, offs = flight.camera.corner, []
    for k in range(1, 150):
        t = k / 30
        x, y = path(t)
        flight.see(world_with(x, y), t)
        cx, cy = flight.camera.corner
        offs.append((x - cx - 320, y - cy - 180))
    assert path(149 / 30)[0] - start[0] > 640 + 300  # far outside of the first view
    settled = np.abs(offs[30:])
    assert settled[:, 0].max() < 60 and settled[:, 1].max() < 40


def test_the_camera_answers_late_and_within_its_limits():
    cam = VirtualCamera((1920, 1080))
    assert cam.corner == (1280, 720) and 25 * RAD < cam.hfov < 35 * RAD
    cam.advance(Command(FOLLOW, pan_rate=10.0), 1 / 30)
    assert 0 < cam.pan.rate < 0.3
    for _ in range(60):
        cam.advance(Command(FOLLOW, pan_rate=10.0), 1 / 30)
    assert cam.corner[0] == 3840 - 1280  # stops at the border of the recording
    assert cam.pan.rate <= 90 * RAD + 1e-9
    corner = VirtualCamera((10, 10)).corner
    assert corner == (0, 0)
