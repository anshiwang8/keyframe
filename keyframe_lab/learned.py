"""Stage 4 strategies: chained warp with accumulated confidence, optional refiner, and a
learned keyframe trigger.

Accumulated confidence: c_k = 1 at a keyframe, then c_t = warp(c_{t-1}) * fb(t), where fb is
the forward-backward consistency of the flow pair between t-1 and t. A pixel stays confident
only if every step of the chain that carried it was consistent. It costs one extra (reverse)
flow call per frame, which the Oracle bills.

Trigger: instead of a heavy call every N frames, predict the current warped mask's IoU with
the heavy model from cheap features and call heavy when the prediction drops below tau.
Sweeping tau gives a heavy-calls vs IoU curve to set against every-N at equal heavy calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .flow import fb_confidence

FEATURES = [
    "since_key",
    "uncertain_in_mask",
    "lowconf_frac",
    "area_ratio",
    "flow_mag",
    "border",
    "edge_uncertain",
]
_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def trigger_features(since_key, soft, acc, key_area, flow) -> np.ndarray:
    m = soft > 0.5
    area = m.sum()
    band = cv2.dilate(m.astype(np.uint8), _K).astype(bool)
    edge = band & ~cv2.erode(m.astype(np.uint8), _K).astype(bool)
    if not band.any():
        return np.array([since_key, 0, 0, 0 if key_area == 0 else 0, 0, 0, 0], np.float32)
    unc = 1 - acc[band]
    mag = np.sqrt((flow[band] ** 2).sum(-1)).mean()
    border = float(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    return np.array(
        [
            since_key,
            unc.mean(),
            (acc[band] < 0.5).mean(),
            area / max(key_area, 1),
            mag,
            border,
            (1 - acc[edge]).mean() if edge.any() else 0,
        ],
        np.float32,
    )


@dataclass
class IoUPredictor:
    """Linear model on FEATURES (plus a few squares) predicting IoU vs heavy. Fitted with
    least squares; kept deliberately small so it is cheap and inspectable."""

    w: np.ndarray = None

    @staticmethod
    def design(X):
        X = np.asarray(X, np.float32)
        return np.concatenate([X, X[:, :2] ** 2, np.ones((len(X), 1), np.float32)], 1)

    def fit(self, X, y, ridge=1e-3):
        A = self.design(X)
        self.w = np.linalg.solve(
            A.T @ A + ridge * np.eye(A.shape[1]), A.T @ np.asarray(y, np.float32)
        )
        return self

    def __call__(self, x) -> float:
        return float((self.design(x[None]) @ self.w)[0])


@dataclass
class ConfChained:
    """Heavy every N (or by trigger), chained warp, accumulated fb confidence, optional refiner.

    trigger: None -> every N frames. Else an IoUPredictor; heavy fires when predicted IoU
    < tau or since_key reaches max_gap.
    """

    n: int = 8
    refiner: object = None
    trigger: IoUPredictor | None = None
    tau: float = 0.8
    max_gap: int = 32
    name: str = "conf_chained"
    log: list = field(default_factory=list)  # (t, features) for analysis / training

    @property
    def params(self):
        p = {"refined": self.refiner is not None}
        if self.trigger is None:
            p["N"] = self.n
        else:
            p.update(tau=self.tau, max_gap=self.max_gap)
        return p

    def run(self, oracle):
        soft = acc = None
        k = 0
        key_area = 0
        for t in range(oracle.num_frames):
            if t == 0:
                fire = True
            elif self.trigger is None:
                fire = (t - k) % self.n == 0
            else:
                fire = False  # decided after warping, from the warped mask's features
            if not fire:
                f = oracle.flow(t, t - 1)
                b = oracle.flow(t - 1, t)
                soft = oracle.warp(soft, f)
                acc = oracle.warp(acc, f) * fb_confidence(f, b)
                feats = trigger_features(t - k, soft, acc, key_area, f)
                self.log.append((t, feats))
                if self.trigger is not None and (
                    self.trigger(feats) < self.tau or t - k >= self.max_gap
                ):
                    fire = True
            if fire:
                k = t
                soft = oracle.heavy(t).astype(np.float32)
                acc = np.ones_like(soft)
                key_area = (soft > 0.5).sum()
                out = soft
            elif self.refiner is not None:
                out = oracle.refine(self.refiner, oracle.frame(t), soft, acc)
            else:
                out = soft
            yield out > 0.5, {"keyframe": fire, "since_key": t - k}
