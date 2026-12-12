"""Lean keyframe pipeline: the same idea (big model on keyframes, DIS flow warp in between),
with every per-frame cost cut down. Nothing here uses the small model.

Three cost levers live in the cheap path, all in `LeanChained`:

- Flow preset and scale: DIS ultrafast/fast/medium, computed at 1, 1/2 or 1/4 resolution.
- ROI: flow and warp only inside the previous mask's bounding box plus a margin. A person
  is often 10-30% of the frame, so this cuts flow work by the same factor. Pixels outside the
  box can't become mask until the next keyframe, which is already true of chained warping
  (it can only move what it has).
- Free drift check (`reset_tau`): after warping, compare the current frame with the previous
  frame warped by the same flow, inside a band around the mask edge. A large photometric
  residual means flow failed where it matters, so the big model is called early. It costs one
  extra remap of a small grey crop, no extra flow call (unlike Stage 4's forward-backward test).

The refiner (`refiner_lite.py`) is optional and only sees the ROI crop.

Timing: every non-key frame's cheap path is timed with perf_counter inside `run`, from the
BGR frame to the output mask (grey conversion, ROI box, flow, warp, check, refiner). The
cost model uses medians of those times from a serial run on an idle machine, plus the big
model's per-call median from the micro benchmark.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .flow import PRESETS

_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def roi_box(mask: np.ndarray, frac: float = 0.15, px: int = 16) -> tuple[int, int, int, int] | None:
    """(y0, y1, x0, x1) of the mask's bounding box grown by frac * box side + px on every side,
    clipped to the frame. None if the mask is empty."""
    rows, cols = mask.any(1), mask.any(0)
    if not rows.any():
        return None
    h, w = mask.shape
    y0, y1 = int(rows.argmax()), int(h - rows[::-1].argmax())
    x0, x1 = int(cols.argmax()), int(w - cols[::-1].argmax())
    my = int(frac * (y1 - y0)) + px
    mx = int(frac * (x1 - x0)) + px
    return max(0, y0 - my), min(h, y1 + my), max(0, x0 - mx), min(w, x1 + mx)


class CropFlow:
    """DIS flow on a crop of the frame pair, at `scale`. Returns a backward field on the dst
    crop (same convention as flow.py) at the crop's full resolution."""

    def __init__(self, preset: str = "fast", scale: float = 1.0):
        self.preset, self.scale = preset, scale
        self._dis = cv2.DISOpticalFlow_create(PRESETS[preset])
        self._finest_scale = self._dis.getFinestScale()

    def __call__(self, dst_g: np.ndarray, src_g: np.ndarray) -> np.ndarray:
        # OpenCV can lower this setting for a small input and retain it on later calls.
        self._dis.setFinestScale(self._finest_scale)
        h, w = dst_g.shape
        s = self.scale
        if s != 1:
            sw, sh = max(16, int(round(w * s))), max(16, int(round(h * s)))
            a = cv2.resize(dst_g, (sw, sh), interpolation=cv2.INTER_AREA)
            b = cv2.resize(src_g, (sw, sh), interpolation=cv2.INTER_AREA)
            f = self._dis.calc(a, b, None)
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
            f[..., 0] *= w / sw
            f[..., 1] *= h / sh
            return f
        return self._dis.calc(np.ascontiguousarray(dst_g), np.ascontiguousarray(src_g), None)


@dataclass
class LeanChained:
    """Big model every N frames (or earlier on drift), chained DIS warp in between.

    preset/scale: DIS config. roi: flow + warp only in the grown bounding box of the previous
    mask (roi_frac/roi_px set the margin). reset_tau: photometric residual (mean abs grey
    difference, 0-255, in the mask edge band) above which the big model is called early;
    None disables. refiner: optional RefinerLite.
    """

    n: int = 8
    preset: str = "fast"
    scale: float = 0.5
    roi: bool = True
    roi_frac: float = 0.15
    roi_px: int = 16
    reset_tau: float | None = None
    min_gap: int = 2
    refiner: object = None
    name: str = "lean_chained"
    _grid: tuple = field(default=None, repr=False)

    @property
    def params(self):
        p = {
            "N": self.n,
            "flow": f"{self.preset}@{self.scale:g}" + ("+roi" if self.roi else ""),
            "refined": self.refiner is not None,
        }
        if self.reset_tau is not None:
            p["reset_tau"] = self.reset_tau
        return p

    def _grids(self, h, w):
        if self._grid is None or self._grid[0].shape != (h, w):
            self._grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return self._grid

    def run(self, oracle):
        flow = CropFlow(self.preset, self.scale)
        soft = prev_g = None
        k = 0
        for t in range(oracle.num_frames):
            frame = oracle.frame(t)
            t0 = time.perf_counter()
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fire = t == 0 or (t - k) % self.n == 0
            resid = np.nan
            if not fire:
                soft, resid = self._step(soft, g, prev_g, flow)
                oracle.counts.flow += 1
                oracle.counts.warp += 1
                if self.reset_tau is not None and t - k >= self.min_gap and resid > self.reset_tau:
                    fire = True
            cheap_ms = (time.perf_counter() - t0) * 1e3
            if fire:
                k = t
                soft = oracle.heavy(t).astype(np.float32)
                out = soft
            elif self.refiner is not None:
                t1 = time.perf_counter()
                oracle.counts.refine += 1
                out = self.refiner(frame, soft)
                cheap_ms += (time.perf_counter() - t1) * 1e3
            else:
                out = soft
            prev_g = g
            yield (
                out > 0.5,
                {"keyframe": fire, "since_key": t - k, "cheap_ms": cheap_ms, "resid": resid},
            )

    def _step(self, soft, g, prev_g, flow):
        h, w = g.shape
        if self.roi:
            box = roi_box(soft > 0.5, self.roi_frac, self.roi_px)
            if box is None:  # nothing to carry until the next keyframe
                return np.zeros_like(soft), 0.0
        else:
            box = (0, h, 0, w)
        y0, y1, x0, x1 = box
        f = flow(g[y0:y1, x0:x1], prev_g[y0:y1, x0:x1])
        gx, gy = self._grids(h, w)
        mx, my = gx[y0:y1, x0:x1] + f[..., 0], gy[y0:y1, x0:x1] + f[..., 1]
        crop = cv2.remap(
            soft, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        out = np.zeros_like(soft)
        out[y0:y1, x0:x1] = crop
        resid = 0.0
        if self.reset_tau is not None:
            m = (crop > 0.5).astype(np.uint8)
            band = cv2.dilate(m, _K5, iterations=2) > cv2.erode(m, _K5, iterations=2)
            if band.any():
                pw = cv2.remap(prev_g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                resid = float(np.abs(pw.astype(np.int16) - g[y0:y1, x0:x1])[band].mean())
        return out, resid


class LeanPipeline:
    """Frame-in, mask-out version of LeanChained that calls the real big model, for the
    end-to-end benchmark (wall time, peak memory) and the live demo."""

    def __init__(
        self, heavy, n=8, preset="ultrafast", scale=1.0, roi=True, refiner=None, reset_tau=None
    ):
        self.heavy, self.refiner = heavy, refiner
        self.cfg = LeanChained(n, preset, scale, roi, reset_tau=reset_tau)
        self.flow = CropFlow(preset, scale)
        self.t, self.k, self.soft, self.prev_g = -1, 0, None, None

    def step(self, frame):
        t0 = time.perf_counter()
        self.t += 1
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        c = self.cfg
        fire = self.t == 0 or (self.t - self.k) % c.n == 0
        if not fire:
            self.soft, resid = c._step(self.soft, g, self.prev_g, self.flow)
            fire = c.reset_tau is not None and self.t - self.k >= c.min_gap and resid > c.reset_tau
        if fire:
            self.k = self.t
            self.soft = self.heavy(frame).mask.astype(np.float32)
            out = self.soft
        elif self.refiner is not None:
            out = self.refiner(frame, self.soft)
        else:
            out = self.soft
        self.prev_g = g
        return out > 0.5, {"ms": (time.perf_counter() - t0) * 1e3, "keyframe": fire}
