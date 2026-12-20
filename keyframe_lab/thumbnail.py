"""Cheap causal keyframe decisions *before* DIS or refinement.

At decision time the only mask input is the last detection. Features use
1/8-resolution luminance; no dense flow, refiner output or future frame.
"""

import cv2
import numpy as np

from .schedule import TreeEnsemble

NAMES = [
    "age",
    "area",
    "perimeter_ratio",
    "border",
    "box_fraction",
    "frame_step",
    "roi_step",
    "roi_step_fraction",
    "frame_change",
    "roi_change",
    "roi_change_fraction",
    "accumulated_step",
    "peak_step",
]


def thumbnail(g):
    return cv2.resize(g, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)


def small_mask(raw, shape):
    return cv2.resize(raw, shape[::-1], interpolation=cv2.INTER_NEAREST).astype(np.uint8)


class Scene:
    """One segment of thumbnail state, shared by training and live inference."""

    def __init__(self, key, mask):
        self.key = key
        self.total = self.peak = 0.0
        size = cv2.countNonZero(mask)
        self.empty = size == 0
        self.roi = cv2.dilate(mask, None, iterations=2) if size else None
        border = int(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        edge = cv2.countNonZero(cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, None))
        self.shape = (
            size / mask.size,
            edge / max(size, 1),
            border,
            cv2.countNonZero(self.roi) / mask.size if size else 0.0,
        )

    def diff(self, current, other):
        diff = cv2.absdiff(current, other)
        return (
            cv2.mean(diff)[0],
            cv2.mean(diff, mask=self.roi)[0],
            cv2.mean(cv2.compare(diff, 15, cv2.CMP_GT), mask=self.roi)[0] / 255,
        )

    def features(self, current, previous, age):
        step = self.diff(current, previous)
        change = step if age == 1 else self.diff(current, self.key)
        self.total += step[1]
        self.peak = max(self.peak, step[1])
        return np.array((age, *self.shape, *step, *change, self.total, self.peak), np.float32)


def motion(x):
    return max(float(x[5]), float(x[6]))


def should_fire(x, score, tau, variant):
    """A static scene can wait for the forced refresh. Cuts bypass the cooldown."""
    if variant == "tree":
        return score > tau
    if variant not in ("guarded", "anticipate"):
        raise ValueError(f"unknown policy {variant!r}")
    age, area = x[:2]
    if motion(x) >= 55 and x[7] > 0.65:
        return True
    if age < 2:
        return False
    if max(x[8], x[9]) < 3 and x[10] < 0.025:
        return False
    if not area:
        return age >= 3
    if variant == "anticipate":
        # A deferred refresh must be launched one frame *before* the old
        # chain becomes unreliable. Bound exposure on moving foreground.
        drift = x[11] / age
        limit = 2 if drift >= 24 else 3 if drift >= 16 else 4 if drift >= 8 else 7
        return bool(age >= limit or score > tau)
    # Limit the age of masks under sustained movement, even if the model
    # is overconfident in continued propagation.
    return bool((age >= 3 and x[11] / age >= 18) or score > tau)


class ThumbnailPolicy:
    def __init__(self, model, tau, variant="guarded", risk_model=None):
        self.model = TreeEnsemble.load(model) if model else None
        self.risk = (
            self.model
            if model == risk_model
            else (TreeEnsemble.load(risk_model) if risk_model else None)
        )
        if any(m is not None and m.names != NAMES for m in (self.model, self.risk)):
            raise ValueError("not a thumbnail scheduler model")
        self.tau, self.variant = tau, variant
        self.reset()

    def reset(self):
        self.last = self.prev = self.scene = None

    def observe(self, g):
        self.prev, self.last = self.last, thumbnail(g)
        return self.last

    def start(self, image, raw):
        self.scene = Scene(image, small_mask(raw, image.shape))

    def advance(self, key, images):
        """Replay the frames after the keyframe that a late detection missed, so the
        running sums match what training saw at the same age."""
        previous = key
        for age, image in enumerate(images, 1):
            self.scene.features(image, previous, age)
            previous = image

    def decide(self, image, age):
        x = self.scene.features(image, self.prev, age)
        if self.model is None:  # fixed-cadence ablation
            return False, motion(x)
        score = float(self.model.predict(x)[0])
        fire = should_fire(x, score, self.tau, self.variant)
        if fire and self.risk is not None:
            return fire, score if self.risk is self.model else float(self.risk.predict(x)[0])
        return fire, motion(x)
