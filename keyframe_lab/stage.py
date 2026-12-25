"""What the camera of a simulated drone sees: level ground, walking people, things to hide behind.

ArduPilot's simulator computes how a drone flies but has no pictures. `Stage` renders them for any
pose, with people cut out of real drone footage (`cut_out`), so that a real detector finds them.
People and obstacles are flat pictures that always face the camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .guide import lens

TALL = 1.7  # m


@dataclass
class Thing:
    """Something upright on the ground. pictures: BGRA uint8, its lower edge on the ground."""

    north: float
    east: float
    pictures: list
    height: float = TALL
    beat: float = 0.0  # which of the pictures: advances by one per picture

    def picture(self):
        n = len(self.pictures)
        k = int(self.beat) % max(2 * n - 2, 1)  # there and back again: a loop without a jump
        return self.pictures[k if k < n else 2 * n - 2 - k]


class Stage:
    def __init__(self, ground, metres, hfov, view=(1280, 720)):
        """ground: BGR picture of the ground from above, north up, `metres` wide, centered on the
        place of take-off. hfov: horizontal field of view of the camera (rad)."""
        self.ground, self.view = ground, view
        self.f = view[0] / 2 / math.tan(hfov / 2)
        s, (h, w) = metres / ground.shape[1], ground.shape[:2]
        # texture pixel -> (north, east) in metres
        self.texture = np.array([[0, -s, h * s / 2], [s, 0, -w * s / 2], [0, 0, 1]])

    def project(self, pose, north, east, up=0.0):
        """(x, y, distance along the axis of the camera) of a point; behind it if that is < 0."""
        there = north - pose.north, east - pose.east, up - pose.height
        x, y, z = lens(pose, self.f, self.view) @ there
        return x / z, y / z, z

    def look(self, pose, things=()):
        """The picture of the camera at `pose`."""
        P = lens(pose, self.f, self.view)
        # (north, east, 1) on the ground -> pixels
        ground = np.c_[P[:, 0], P[:, 1], -P @ (pose.north, pose.east, pose.height)]
        out = cv2.warpPerspective(
            self.ground,
            ground @ self.texture,
            self.view,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        sky = self._sky(pose)
        if sky > 0:
            out[:sky] = (225, 205, 185)
        placed = []
        for t in things:
            x, y0, z = self.project(pose, t.north, t.east)
            if z > 0.5:
                placed.append((z, x, y0, self.project(pose, t.north, t.east, t.height)[1], t))
        for _, x, y0, y1, t in sorted(placed, key=lambda p: -p[0]):
            _paste(out, t.picture(), x, y0, y0 - y1)
        return out

    def _sky(self, pose):
        """Rows above the horizon."""
        return int(np.clip(self.view[1] / 2 + self.f * math.tan(pose.tilt), 0, self.view[1]))


def _paste(frame, bgra, x, feet, tall):
    """Blend a cut-out into the frame, standing at (x, feet), `tall` pixels high."""
    h, w = bgra.shape[:2]
    s = tall / h
    if not 4 <= tall <= 4000:
        return
    x0, y0 = x - w * s / 2, feet - tall
    X0, Y0 = max(int(math.floor(x0)), 0), max(int(math.floor(y0)), 0)
    X1, Y1 = (
        min(int(math.ceil(x0 + w * s)), frame.shape[1]),
        min(int(math.ceil(feet)), frame.shape[0]),
    )
    if X1 <= X0 or Y1 <= Y0:
        return
    M = np.float32([[s, 0, x0 - X0], [0, s, y0 - Y0]])
    part = cv2.warpAffine(bgra, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR)
    a = part[..., 3:].astype(np.float32) / 255
    here = frame[Y0:Y1, X0:X1]
    here[:] = (here * (1 - a) + part[..., :3] * a).astype(np.uint8)


def cut_out(frame, inst, pad=2):
    """A detected person as BGRA, with a soft edge."""
    (x, y), (h, w) = inst.origin, inst.mask.shape
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, frame.shape[1]), min(y + h, frame.shape[0])
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    mask[y - y0 : y - y0 + h, x - x0 : x - x0 + w][inst.mask[: y1 - y, : x1 - x]] = 255
    mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (0, 0), 0.8)
    return np.dstack([frame[y0:y1, x0:x1], mask])


def meadow(metres=140, per_metre=20, seed=0):
    """Grass with worn paths, from above. Drawn, not photographed."""
    n = int(metres * per_metre)
    rng = np.random.default_rng(seed)

    def noise(cells):
        small = rng.random((cells, cells), dtype=np.float32)
        return cv2.resize(small, (n, n), interpolation=cv2.INTER_CUBIC)

    tone = 0.45 * noise(12) + 0.3 * noise(60) + 0.25 * noise(400)
    fine = rng.normal(0, 1, (n, n)).astype(np.float32)
    fine = 14 * fine + 22 * cv2.GaussianBlur(fine, (0, 0), 1.5) * 2
    out = np.array([58, 112, 104], np.float32) * (0.65 + 0.7 * tone[..., None]) + fine[..., None]
    path = np.zeros((n, n), np.uint8)
    for a, b in (((0, 0.55), (1, 0.4)), ((0.42, 0), (0.6, 1)), ((0, 0.1), (0.9, 1))):
        p, q = (tuple(int(v * n) for v in c) for c in (a, b))
        cv2.line(path, p, q, 255, int(2.2 * per_metre))
    path = cv2.GaussianBlur(path, (0, 0), 0.25 * per_metre).astype(np.float32)[..., None] / 255
    dirt = np.array([112, 138, 158], np.float32) * (0.75 + 0.5 * tone[..., None]) + fine[..., None]
    out = np.clip(out * (1 - path) + dirt * path, 0, 255).astype(np.uint8)
    for x, y, r in zip(*(rng.random((3, 260)) * [[n], [n], [0.25 * per_metre]])):  # stones
        cv2.circle(out, (int(x), int(y)), int(r) + 2, (150, 152, 156), -1, cv2.LINE_AA)
    return out


def hedge(width, height, seed=1, per_metre=60):
    """BGRA picture of a hedge to hide behind, `width` x `height` metres."""
    w, h = int(width * per_metre), int(height * per_metre)
    rng = np.random.default_rng(seed)
    leaves = cv2.GaussianBlur(rng.normal(0, 60, (h, w)).astype(np.float32), (0, 0), 2) * 5
    shade = np.linspace(1.15, 0.6, h, dtype=np.float32)[:, None]
    out = np.array([30, 74, 44], np.float32) * shade[..., None] + leaves[..., None] * 0.35
    edge = np.full((h, w), 255, np.uint8)
    return np.dstack([np.clip(out, 0, 255).astype(np.uint8), edge])


class Walker:
    """Somebody who walks from point to point. legs: [(seconds to wait, north, east, m/s)]"""

    def __init__(self, north, east, legs):
        self.legs = []  # (from time, from point, to time, to point)
        t, here = 0.0, np.array([north, east], float)
        for wait, n, e, speed in legs:
            t += wait
            there = np.array([n, e], float)
            took = float(np.hypot(*(there - here))) / speed
            self.legs.append((t, here, t + took, there))
            t, here = t + took, there
        self.ends = t

    def at(self, t):
        """(north, east, metres walked so far)"""
        walked = 0.0
        here = self.legs[0][1]
        for t0, a, t1, b in self.legs:
            if t <= t0:
                break
            k = min((t - t0) / max(t1 - t0, 1e-6), 1.0)
            here = a + k * (b - a)
            walked += k * float(np.hypot(*(b - a)))
        return float(here[0]), float(here[1]), walked
