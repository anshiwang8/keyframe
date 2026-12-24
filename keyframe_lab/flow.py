"""Optical flow (OpenCV DIS, CPU), mask warping, forward-backward confidence.

Conventions
-----------
`flow(dst, src)` returns a *backward* field F defined on the dst frame: pixel (x, y) in dst
came from (x + F[y,x,0], y + F[y,x,1]) in src. Warping a src-frame mask to dst is then a
single `cv2.remap` lookup with no holes, which is why backward flow is used throughout.

Masks are warped as float in [0, 1] (bilinear) and thresholded at 0.5 only when scored, so
repeated chained warps don't snap edges to the pixel grid every step.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

PRESETS = {
    "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
    "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
    "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
}


def to_gray(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def too_flat(h: int, w: int, finest: int, patch: int = 8) -> bool:
    """Whether DIS must not see a crop of this size as it is.

    If a crop is too small for the finest level that was asked for, OpenCV 5.1 picks another
    pyramid from the width alone. For a crop that is wide but less than 32 rows high (the top of a
    head at the edge of the frame) its coarsest level can be lower than one patch, and OpenCV then
    reads memory outside of the image: garbage, an exception or a crash. Sides under one patch are
    rejected."""
    if min(h, w) < patch:
        return True
    deepest = min(int(math.log2(max(h, w) / (4 * patch)) + 0.5), int(math.log2(min(h, w) // patch)))
    if deepest >= finest:
        return False
    chosen = max(0, math.floor(math.log2(2 * w / (5 * patch))))
    return deepest < 0 or min(h, w) >> chosen < patch


def dis_flow(dis, finest: int, dst, src, ocl: bool = False) -> np.ndarray:
    """dis.calc(dst, src) for grey crops of any size. Where OpenCV cannot handle one, its border
    pixels are repeated up to 32 rows and columns; all others are passed on unchanged."""
    dst, src = np.ascontiguousarray(dst), np.ascontiguousarray(src)
    h, w = dst.shape
    flat = too_flat(h, w, finest)
    if flat:
        pad = (0, max(0, 32 - h), 0, max(0, 32 - w), cv2.BORDER_REPLICATE)
        dst, src = cv2.copyMakeBorder(dst, *pad), cv2.copyMakeBorder(src, *pad)
    # OpenCV can lower this setting for a small input and retain it on later calls.
    dis.setFinestScale(finest)
    f = dis.calc(cv2.UMat(dst), cv2.UMat(src), None).get() if ocl else dis.calc(dst, src, None)
    return f[:h, :w] if flat else f


@dataclass
class FlowResult:
    flow: np.ndarray  # (H, W, 2) float32, backward field on dst
    ms: float


class DISFlow:
    """DIS optical flow (Kroeger et al., ECCV 2016). `scale` < 1 computes flow on a
    downscaled pair and upsamples the field, which is much cheaper and usually enough for
    whole-body masks."""

    def __init__(self, preset: str = "medium", scale: float = 1.0):
        self.preset, self.scale = preset, scale
        self.name = f"dis-{preset}" + (f"@{scale:g}" if scale != 1 else "")
        self._dis = cv2.DISOpticalFlow_create(PRESETS[preset])
        self._finest_scale = self._dis.getFinestScale()

    def __call__(self, dst: np.ndarray, src: np.ndarray) -> FlowResult:
        t0 = time.perf_counter()
        a, b = to_gray(dst), to_gray(src)
        h, w = a.shape
        if self.scale != 1:
            a = cv2.resize(a, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            b = cv2.resize(b, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        f = dis_flow(self._dis, self._finest_scale, a, b)
        if self.scale != 1:
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) / self.scale
        return FlowResult(f, (time.perf_counter() - t0) * 1e3)


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


def warp(img: np.ndarray, flow: np.ndarray, border_value: float = 0.0) -> np.ndarray:
    """Backward-warp `img` (src frame) to the dst frame on which `flow` is defined."""
    h, w = flow.shape[:2]
    gx, gy = _grid(h, w)
    return cv2.remap(
        img.astype(np.float32, copy=False),
        gx + flow[..., 0],
        gy + flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def compose(f_ab: np.ndarray, f_bc: np.ndarray) -> np.ndarray:
    """Chain two backward fields: f_ab lives on a and points into b, f_bc lives on b and
    points into c; the result lives on a and points into c."""
    return f_ab + warp(f_bc, f_ab)


def fb_confidence(
    f_ab: np.ndarray, f_ba: np.ndarray, alpha: float = 0.01, beta: float = 0.5, soft: bool = True
) -> np.ndarray:
    """Forward-backward consistency on frame a (Sundaram et al., ECCV 2010).

    f_ab: field on a pointing into b. f_ba: field on b pointing into a. Following f_ab then
    f_ba should return to the start; the residual is large at occlusions, disocclusions and
    flow failures. Hard test: |r|^2 < alpha(|f_ab|^2 + |f_ba~|^2) + beta. `soft` maps the same
    ratio through exp(-x) so it can be fed to a network; 1 = consistent, 0 = not.
    """
    back = warp(f_ba, f_ab)
    r2 = ((f_ab + back) ** 2).sum(-1)
    tol = alpha * ((f_ab**2).sum(-1) + (back**2).sum(-1)) + beta
    if soft:
        return np.exp(-r2 / tol).astype(np.float32)
    return (r2 < tol).astype(np.float32)
