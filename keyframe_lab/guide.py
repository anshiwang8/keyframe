"""From where a person is in the picture to how the drone should turn and move.

`Guide.update` takes what `follow.py` knows about one frame and the attitude of the camera when that
frame was taken, and returns a `Command`: turn rates for camera and drone, and a velocity over the
ground. It knows nothing about any particular drone; autopilot.py translates.

- **Late pictures.** What the camera sees is already old when a command goes out. The person's
  direction is therefore kept as an angle in the world, not in the picture: picture position plus
  camera attitude *at that time*. Turning the camera meanwhile does not change it, and its rate
  extrapolates it to the present.
- **Distance** comes from the height of the drone and the angle down to the feet. Near the horizon
  that is useless, and the size of an average person in the picture replaces it. One of the two is
  too long on a slope, or with a child: the shorter one decides how close is too close.
- **Safe distance**, as in traffic: somebody who runs can stop dead, or turn round. The drone flies
  towards them only as fast as it should then still be able to stop `nearest` meters away. So the
  faster they run and the older the pictures are, the further back it stays.
- **Doubt.** The drone moves over the ground only while the person is really seen:

      follow   seen a moment ago: keep them centered and at the wanted distance
      hold     not detected for `hold_after` seconds: brake to a hover, keep facing them
      search   the follower reports them lost: hover and look around, first where they went,
               then to both sides, wider every time
      stop     not found for `give_up` seconds: hover, turn no more, whoever comes along. Only a
               new Guide follows again: the pilot has to choose somebody.

  A guide never takes off, lands, arms or changes a flight mode. Those stay with the pilot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .follow import LOST

FOLLOW, HOLD, SEARCH, STOP = "follow", "hold", "search", "stop"
RAD = math.pi / 180


@dataclass
class Pose:
    """Where the drone is and where its camera points. Angles in radians."""

    pan: float = 0.0  # heading of the camera, clockwise from north
    tilt: float = 0.0  # of its axis above the horizon; negative looks down
    north: float = 0.0
    east: float = 0.0
    height: float | None = None  # above the ground at the person, m


@dataclass
class Command:
    state: str
    pan_rate: float = 0.0  # rad/s, clockwise
    tilt_rate: float = 0.0  # rad/s, up
    north: float = 0.0  # m/s over the ground
    east: float = 0.0
    up: float = 0.0


@dataclass
class GuideConfig:
    hfov: float = 70 * RAD  # horizontal field of view of the camera
    aim: float = 0.0  # where to keep the person: 0 center, 0.5 halfway down the lower half
    gain: float = 2.5  # 1/s: share of a pointing error removed per second
    max_pan: float = 90 * RAD  # rad/s
    max_tilt: float = 60 * RAD
    # the alpha-beta filter of the person's direction and position
    alpha: float = 0.5
    beta: float = 0.3
    # over the ground
    distance: float = 8.0  # m between drone and person over the ground, or None: do not move
    nearest: float = 4.0  # m: approach only as fast as it should still stop this far away, if
    react: float = 0.6  # s: its speed answers this late, besides the age of the picture,
    brake: float = 2.4  # m/s2: it brakes this hard (both roughly as in ArduPilot's simulator),
    returns: float = 1.4  # m/s: and the person comes walking towards it meanwhile
    lowest: float = 2.0  # m: never move over the ground below this height
    approach: float = 0.6  # 1/s: share of a distance error removed per second
    max_speed: float = 5.0  # m/s
    max_accel: float = 2.5  # m/s2
    person: float = 1.7  # m
    # doubt
    hold_after: float = 0.8  # s since the picture on which they were last detected
    give_up: float = 20.0  # s of searching
    stay: float = 2.0  # s to look where they were, unless they were moving out of the picture
    search_rate: float = 30 * RAD  # rad/s
    swing: float = 50 * RAD  # how much wider every swing is


class _Track:
    """Alpha-beta filter of a vector that moves at a nearly constant rate."""

    def __init__(self, value, alpha, beta):
        self.value, self.rate = np.array(value, float), np.zeros(len(value))
        self.alpha, self.beta = alpha, beta

    def update(self, value, dt):
        """dt: seconds since the last update, during which `value` was measured once. Two pictures
        taken almost at the same time say nothing about the rate."""
        if dt <= 0:
            return
        n = max(dt * 30, 1.0)  # tuned for 30 measurements per second; a gap counts for more
        a, b = 1 - (1 - self.alpha) ** n, 1 - (1 - self.beta) ** n
        self.value = self.value + self.rate * dt
        miss = np.asarray(value, float) - self.value
        self.value = self.value + a * miss
        self.rate = self.rate + b * miss / max(dt, 1 / 60)

    def at(self, dt):
        return self.value + self.rate * dt


def turn(a):
    """An angle brought into -pi .. pi."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def lens(pose, f, size):
    """3x3 matrix from a direction (north, east, up) to the picture: (x, y, 1) times the distance
    ahead. f: focal length in pixels. The camera has no roll, as on a gimbal."""
    cp, sp, ct, st = (
        math.cos(pose.pan),
        math.sin(pose.pan),
        math.cos(pose.tilt),
        math.sin(pose.tilt),
    )
    ahead = np.array([ct * cp, ct * sp, st])
    right = np.array([-sp, cp, 0.0])
    up = np.array([-st * cp, -st * sp, ct])
    return np.stack([f * right + size[0] / 2 * ahead, -f * up + size[1] / 2 * ahead, ahead])


def turned(before, after, f, size):
    """How the picture changes when the camera turns on the spot: homography in pixels."""
    H = lens(after, f, size) @ np.linalg.inv(lens(before, f, size))
    return H / H[2, 2]


@dataclass
class Seen:
    """What the guide worked out from the last frame, for displays and logs."""

    pan: float = 0.0  # world angles of the person
    tilt: float = 0.0
    distance: float | None = None  # over the ground, m
    age: float = 0.0  # seconds since the picture on which the person was last detected


class Guide:
    def __init__(self, frame_size, cfg: GuideConfig | None = None):
        """frame_size: (width, height) of the pictures."""
        self.cfg = cfg or GuideConfig()
        self.w, self.h = frame_size
        self.f = self.w / 2 / math.tan(self.cfg.hfov / 2)  # focal length in pixels
        self.seen = Seen()
        self.angle = self.place = None  # filters: direction, position over the ground
        self.near = None  # the nearest place where the person may be, from the last picture
        self.gave_up = False
        self.taken = self.lost_at = None
        self.side = 1.0  # to which side the person was last moving
        self.speed = np.zeros(2)  # last commanded velocity over the ground
        self.sent = None

    # ------------------------------------------------------------------ geometry
    def direction(self, x, y, pose):
        """World angles (pan, tilt) of a picture position."""
        n, e, up = np.linalg.solve(lens(pose, self.f, (self.w, self.h)), (x, y, 1.0))
        return math.atan2(e, n), math.atan2(up, math.hypot(n, e))

    def _distance(self, box, pose):
        """Over the ground to the person's feet, m: best estimate, and how near they may be."""
        x, tall = (box[0] + box[2]) / 2, max(box[3] - box[1], 1.0)
        waist = self.direction(x, (box[1] + box[3]) / 2, pose)[1]
        by_size = self.f * self.cfg.person * math.cos(waist) ** 2 / tall
        down = -self.direction(x, box[3], pose)[1]
        if not self._high(pose) or down <= 12 * RAD:
            return by_size, by_size
        by_angle = pose.height / math.tan(min(down, 89 * RAD))
        return by_angle, min(by_angle, by_size)

    def _high(self, pose):
        return pose.height is not None and pose.height >= self.cfg.lowest

    # ------------------------------------------------------------------ one frame
    def update(self, follow, taken, pose, now=None, pose_now=None) -> Command:
        """follow: follow.Follow of a frame. taken, pose: when it was taken (s) and the drone's
        pose then. now, pose_now: the same for the present, if time has passed since."""
        c = self.cfg
        now, pose_now = taken if now is None else now, pose_now or pose
        lost = follow.state == LOST
        if not lost:
            self._see(follow, taken, pose)
            self.lost_at = None
        elif self.lost_at is None:
            self.lost_at = now
        self.seen.age = now - taken + follow.age
        self.gave_up |= lost and now - self.lost_at > c.give_up
        if self.gave_up:
            state = STOP
        elif lost:
            state = SEARCH
        else:
            state = HOLD if self.seen.age > c.hold_after else FOLLOW
        dt = 1 / 30 if self.sent is None else min(max(now - self.sent, 1e-3), 0.5)
        self.sent = now
        out = Command(state)
        self._point(out, now, pose_now)
        self._move(out, now, pose_now, dt)
        return out

    def _see(self, follow, taken, pose):
        x0, y0, x1, y1 = follow.box
        pan, tilt = self.direction((x0 + x1) / 2, (y0 + y1) / 2, pose)
        if self.angle is None:
            self.angle = _Track((pan, tilt), self.cfg.alpha, self.cfg.beta)
        else:
            pan = self.angle.value[0] + turn(pan - self.angle.value[0])  # across north
            self.angle.update((pan, tilt), taken - self.taken)
        self.side = math.copysign(1.0, self.angle.rate[0])
        self.seen.pan, self.seen.tilt = turn(self.angle.value[0]), float(self.angle.value[1])
        r, near = self._distance(follow.box, pose)
        self.near = pose.north + near * math.cos(pan), pose.east + near * math.sin(pan)
        self.seen.distance = r
        if self.cfg.distance is not None and self._high(pose):
            spot = pose.north + r * math.cos(pan), pose.east + r * math.sin(pan)
            if self.place is None:
                self.place = _Track(spot, 0.35, 0.06)  # noisier than the direction
            else:
                self.place.update(spot, taken - self.taken)
        self.taken = taken

    def _point(self, out, now, pose):
        c = self.cfg
        if self.angle is None or out.state == STOP:
            return
        (pan, tilt), rate = self.angle.at(min(now - self.taken, 0.5)), self.angle.rate
        tilt += math.atan(c.aim * self.h / 2 / self.f)
        if out.state == SEARCH:
            swing, turning = self._swing(now - self.lost_at)
            pan, rate = pan + swing, np.array([turning, 0.0])
            if pose.height is not None:  # the horizon at the upper edge: any distance is in view
                tilt = -math.atan(0.9 * self.h / 2 / self.f)
        out.pan_rate = float(
            np.clip(rate[0] + c.gain * turn(pan - pose.pan), -c.max_pan, c.max_pan)
        )
        out.tilt_rate = float(
            np.clip(rate[1] + c.gain * (tilt - pose.tilt), -c.max_tilt, c.max_tilt)
        )

    def _swing(self, s):
        """Where to look s seconds into a search: angle from where they were last, and its rate."""
        c = self.cfg
        leaving = abs(self.angle.rate[0]) > 10 * RAD
        way, here, k = c.search_rate * max(s - (0.0 if leaving else c.stay), 0.0), 0.0, 0
        if way == 0:
            return 0.0, 0.0
        while True:
            k += 1
            there = min(c.swing * ((k + 1) // 2), math.pi) * (self.side if k % 2 else -self.side)
            leg = there - here
            if way <= abs(leg):
                to = math.copysign(1.0, leg)
                return here + to * way, to * c.search_rate
            way, here = way - abs(leg), there

    def _move(self, out, now, pose, dt):
        c = self.cfg
        want = np.zeros(2)
        if out.state == FOLLOW and self.place is not None and self._high(pose):
            away = self.place.at(min(now - self.taken, 0.5)) - (pose.north, pose.east)
            far = float(np.hypot(*away))
            if far > 1e-3:
                towards = away / far
                want = c.approach * (far - c.distance) * towards + self.place.rate
                near = math.hypot(self.near[0] - pose.north, self.near[1] - pose.east)
                most = self._stoppable(min(far, near) - c.nearest, now - self.taken)
                too_fast = float(want @ towards) - most
                if too_fast > 0:
                    want = want - too_fast * towards
            fast = float(np.hypot(*want))
            if fast > c.max_speed:
                want *= c.max_speed / fast
        change = want - self.speed
        size, most = float(np.hypot(*change)), c.max_accel * dt
        if size > most:
            change *= most / size
        self.speed = self.speed + change
        out.north, out.east = (float(v) for v in self.speed)

    def _stoppable(self, room, age=0.0):
        """The highest speed (m/s) towards the person at which the gap should not shrink by more
        than `room` meters, whatever they do. A gap that closes at speed v goes on doing so for
        react + age seconds, and then for v^2 / (2 brake) meters."""
        c = self.cfg
        late = c.brake * (c.react + age)
        closing = math.sqrt(late**2 + 2 * c.brake * max(room, 0.0)) - late
        return max(closing - c.returns, 0.0)


@dataclass
class Rates:
    """How a camera or drone answers to a commanded turn rate."""

    lag: float  # s, first order
    fastest: float  # rad/s
    accel: float  # rad/s2


@dataclass
class Turning:
    """An axis that follows rate commands like a real one: late and within limits."""

    limits: Rates
    angle: float = 0.0
    rate: float = 0.0
    range: tuple = field(default=(-math.inf, math.inf))

    def advance(self, command, dt, step=1 / 240):
        m = self.limits
        command = min(max(command, -m.fastest), m.fastest)
        while dt > 1e-9:
            h = min(step, dt)
            accel = min(max((command - self.rate) / m.lag, -m.accel), m.accel)
            self.rate += accel * h
            self.angle += self.rate * h
            if not self.range[0] <= self.angle <= self.range[1]:
                self.angle, self.rate = min(max(self.angle, self.range[0]), self.range[1]), 0.0
            dt -= h
