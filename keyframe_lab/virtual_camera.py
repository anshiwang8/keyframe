"""A camera that can be steered inside a recorded 4K drone video.

A recording does not react: whatever a tracker decides, the next picture is the same. Here the
onboard camera sees only a window of the 4K picture, and that window moves as the guide commands,
late and within the limits of a real gimbal. What is seen next therefore depends on what was
decided before, with real pictures of real people. A mistake can make the person leave the view.

What it cannot show: the window turns, but it does not fly. The distance to the person and the
perspective stay those of the recording, and the recording drone's own movements act on the window
like gusts.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .guide import RAD, Command, Guide, GuideConfig, Pose, Rates, Turning

# A quadcopter turns its whole body to pan, a gimbal tilts the camera.
PAN = Rates(lag=0.3, fastest=90 * RAD, accel=360 * RAD)
TILT = Rates(lag=0.15, fastest=60 * RAD, accel=600 * RAD)


class VirtualCamera:
    def __init__(self, center, world=(3840, 2160), view=(1280, 720), hfov=80 * RAD):
        """center: where the window starts, in pixels of the recording. hfov: horizontal field of
        view of the whole recording (a guess for the drones of Okutama-Action; it only sets how
        many pixels a degree is)."""
        self.world, self.view = world, view
        self.f = world[0] / 2 / math.tan(hfov / 2)
        self.hfov = 2 * math.atan(view[0] / 2 / self.f)  # of the window, at the center
        half = [(w - v) / 2 for w, v in zip(world, view)]
        limit = [math.atan(h / self.f) for h in half]
        x, y = (c - w / 2 for c, w in zip(center, world))
        self.pan = Turning(PAN, math.atan(x / self.f), range=(-limit[0], limit[0]))
        self.tilt = Turning(TILT, -math.atan(y / self.f), range=(-limit[1], limit[1]))
        self.pan.advance(0, 1e-6)  # brings a start too close to the border inside
        self.tilt.advance(0, 1e-6)

    @property
    def corner(self):
        """Top left pixel of the window in the recording."""
        x = self.world[0] / 2 + self.f * math.tan(self.pan.angle) - self.view[0] / 2
        y = self.world[1] / 2 - self.f * math.tan(self.tilt.angle) - self.view[1] / 2
        return (
            int(np.clip(round(x), 0, self.world[0] - self.view[0])),
            int(np.clip(round(y), 0, self.world[1] - self.view[1])),
        )

    def look(self, frame):
        x, y = self.corner
        return frame[y : y + self.view[1], x : x + self.view[0]]

    def pose(self):
        return Pose(self.pan.angle, self.tilt.angle)

    def advance(self, command: Command, dt):
        self.pan.advance(command.pan_rate, dt)
        self.tilt.advance(command.tilt_rate, dt)


@dataclass
class Flight:
    """One follower steering one virtual camera, in simulated time."""

    camera: VirtualCamera
    computer: object  # onboard.Onboard
    guide: Guide
    link: float = 0.0  # s between a picture and the computer, and back, together
    command: Command = field(default_factory=lambda: Command("follow"))
    time: float = 0.0
    waiting: deque = field(default_factory=deque)  # (known at, follow, taken at, pose then)
    corner: tuple | None = None  # of the last frame the computer took

    @classmethod
    def begin(cls, computer, frame, box, view=(1280, 720), cfg=None, link=0.0):
        """Center the camera on `box` (pixels of the recording) and select the person in it."""
        center = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        camera = VirtualCamera(center, (frame.shape[1], frame.shape[0]), view)
        cfg = cfg or GuideConfig(distance=None)
        cfg.hfov = camera.hfov
        me = cls(camera, computer, Guide(view, cfg), link)
        x, y = me.corner = camera.corner
        out = computer.start(camera.look(frame), (box[0] - x, box[1] - y, box[2] - x, box[3] - y))
        me.command = me.guide.update(out, 0.0, camera.pose())
        return me

    def _until(self, t):
        """Let the camera move until time t. A new command counts from when it is known."""
        while self.waiting and self.waiting[0][0] <= t:
            known, follow, taken, pose = self.waiting.popleft()
            self.camera.advance(self.command, known - self.time)
            self.time = known
            self.command = self.guide.update(follow, taken, pose, known, self.camera.pose())
        self.camera.advance(self.command, t - self.time)
        self.time = t

    def see(self, frame, t):
        """The recording's frame at time t. Returns the follower's estimate and when it is known,
        or None if the computer was busy and did not take this frame."""
        self._until(t)
        x, y = corner = self.camera.corner
        turned = np.eye(3)  # what the gimbal's own angles say about the motion of the picture
        turned[:2, 2] = self.corner[0] - x, self.corner[1] - y
        known = self.computer.offer(self.camera.look(frame), t, turned)
        if known is None:
            return None
        self.corner = corner
        self.waiting.append((known[1] + self.link, known[0], t, self.camera.pose()))
        return known[0], known[1] + self.link
