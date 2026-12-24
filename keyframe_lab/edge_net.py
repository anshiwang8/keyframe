"""A small network that moves the edge of a carried mask, applied as a threshold.

`refiner_lite.RefinerLite` predicts a change of the mask's logit near its edge and rebuilds the
soft mask with it. Only the mask that comes out matters, and

    sigmoid(logit(p) + d) > 1/2    is the same as    p > sigmoid(-d),

so this version turns the prediction into a small map of thresholds, scales that up and compares
once. Input and output are sampled bilinearly in the box the pipeline carries anyway. Together
that leaves a fraction of the CPU time around the network, which itself runs on the NPU.

Trained by scripts/edge_net_train.py on DAVIS and YouTube-VOS training videos. Somebody small in
a wide box is only a few of the network's input pixels wide. It cannot judge such an outline and
made crowds worse, so it acts only on people with enough of a core: see `EdgeNet.solid`.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_UNIT = np.arange(256, dtype=np.float32) / 255


def prepare(bgr, soft, size, band):
    """-> (x (4, size, size) float32: RGB and mask in [0, 1]; edge (size, size) bool): the
    network's input for one box, and where it may act: within `band` pixels of the mask's edge."""
    rgb = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    x = np.empty((4, size, size), np.float32)
    for c in range(3):
        cv2.LUT(cv2.extractChannel(rgb, 2 - c), _UNIT, x[c])
    cv2.resize(soft, (size, size), x[3], interpolation=cv2.INTER_LINEAR)
    inside = np.greater(x[3], 0.5).view(np.uint8)
    edge = cv2.subtract(
        cv2.dilate(inside, _K, iterations=band), cv2.erode(inside, _K, iterations=band)
    )
    return x, edge.view(bool)


class EdgeNet:
    def __init__(self, run, size, band, providers=None, core=0.4):
        """run: callable (1, 4, size, size) float32 -> (1, 1, size, size) change of the logit."""
        self.run, self.size, self.band, self.providers = run, size, band, providers
        self.core = core

    @classmethod
    def load(cls, path, device="cpu", threads=1):
        """path: .onnx with a .json of the same name next to it (its size and band)."""
        from .ort_seg import make_session

        path = Path(path)
        meta = json.loads(path.with_name(path.stem.removesuffix("_int8") + ".json").read_text())
        sess = make_session(str(path), device, threads)
        return cls(
            lambda x: sess.run(None, {"x": x})[0], meta["size"], meta["band"], sess.get_providers()
        )

    def solid(self, soft, edge):
        """`edge` around the people of whom a share of at least `core` lies further than the band
        from their outline. None if there are none."""
        inside = np.greater(soft, 0.5)
        n, who = cv2.connectedComponents(inside.view(np.uint8), connectivity=8)
        area = np.bincount(who[inside], minlength=n)
        ok = np.bincount(who[inside & ~edge], minlength=n) >= self.core * area
        ok[0] = False
        if not ok.any():
            return None
        if ok[1:].all():
            return edge
        near = cv2.dilate(ok[who].view(np.uint8), _K, iterations=self.band)
        return edge & near.view(bool)

    def threshold(self, bgr, soft):
        """The value `soft` must exceed to count as inside, (size, size) float32 over the box, or
        None if one half is as good a guess as any."""
        x, edge = prepare(bgr, soft, self.size, self.band)
        edge = self.solid(x[3], edge)
        if edge is None:
            return None
        out = np.full(edge.shape, 0.5, np.float32)
        d = self.run(x[None])[0, 0]
        out[edge] = 1 / (1 + np.exp(d[edge]))
        return out
