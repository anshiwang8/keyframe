"""Stage 4: a tiny U-Net that cleans up a flow-warped mask.

Input (at low resolution, long side `size`): the current RGB frame, the warped soft mask, and
the accumulated flow confidence (how much of the chain since the keyframe was
forward-backward consistent at that pixel). Output: a *correction* to the warped mask's
logit, upsampled and added at full resolution:

    refined = sigmoid(logit(warped_full) + upsample(delta_low))

So where the network has nothing to say (delta ~ 0) the sharp full-res warped edge is kept,
and it only has to learn the fixes: pixels flow dragged along with the background, limbs
that moved faster than DIS tracked, regions uncovered since the keyframe. Trained to match
the heavy model's mask on the current frame (pseudo-GT), on DAVIS train sequences only.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

EPS = 1e-3


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class TinyUNet(nn.Module):
    def __init__(self, c_in=5, w=(16, 32, 64)):
        super().__init__()
        self.e1, self.e2, self.e3 = _block(c_in, w[0]), _block(w[0], w[1]), _block(w[1], w[2])
        self.pool = nn.MaxPool2d(2)
        self.u2, self.d2 = nn.ConvTranspose2d(w[2], w[1], 2, 2), _block(2 * w[1], w[1])
        self.u1, self.d1 = nn.ConvTranspose2d(w[1], w[0], 2, 2), _block(2 * w[0], w[0])
        self.out = nn.Conv2d(w[0], 1, 1)
        nn.init.zeros_(self.out.weight)  # start as identity: delta = 0
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def low_res_size(h, w, size):
    s = size / max(h, w)
    return int(round(w * s / 4) * 4), int(round(h * s / 4) * 4)  # divisible by 4 for the U-Net


def make_input(frame, soft, conf, size):
    """-> (5, h, w) float32 network input at low resolution."""
    h, w = soft.shape
    lw, lh = low_res_size(h, w, size)
    rgb = (
        cv2.resize(frame, (lw, lh), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32)
        / 255
    )
    m = cv2.resize(soft.astype(np.float32), (lw, lh), interpolation=cv2.INTER_AREA)
    c = (
        np.ones_like(m)
        if conf is None
        else cv2.resize(conf.astype(np.float32), (lw, lh), interpolation=cv2.INTER_AREA)
    )
    return np.concatenate([rgb.transpose(2, 0, 1), m[None], c[None]]).astype(np.float32)


class Refiner:
    def __init__(self, net: TinyUNet, size: int = 256, arch: dict | None = None):
        self.net, self.size, self.arch = net.eval(), size, arch or {}

    @classmethod
    def load(cls, path) -> "Refiner":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = TinyUNet(**ck.get("arch", {}))
        net.load_state_dict(ck["state"])
        return cls(net, ck["size"], ck.get("arch", {}))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(), "size": self.size, "arch": self.arch}, path)

    @property
    def params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    @torch.inference_mode()
    def __call__(self, frame, soft, conf) -> np.ndarray:
        """Full-res refined soft mask in [0, 1]."""
        x = torch.from_numpy(make_input(frame, soft, conf, self.size))[None]
        delta = self.net(x)[0, 0].numpy()  # correction to the warped mask's logit
        h, w = soft.shape
        delta = cv2.resize(delta, (w, h), interpolation=cv2.INTER_LINEAR)
        return 1 / (1 + np.exp(-(logit(soft) + delta)))

    def timed(self, frame, soft, conf):
        t0 = time.perf_counter()
        out = self(frame, soft, conf)
        return out, (time.perf_counter() - t0) * 1e3
