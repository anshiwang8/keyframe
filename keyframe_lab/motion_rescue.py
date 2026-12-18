"""Opt-in fast-motion rescue for one EffChained warp step (EffChained._step is untouched).

DIS ultrafast can lose the person at large displacements. The anchor crop can exclude
newly occupied pixels, but matching can also fail when the person stays inside the box.

rescue_step estimates one robust translation of the foreground with sparse pyramidal LK on
corners inside the (eroded) anchor mask, gated by forward-backward consistency and inlier
agreement. If the shift is large and trustworthy, the anchor soft mask and anchor gray frame
are translated by the rounded shift (integer, so lossless) and the ordinary cfg._step runs on
the recentred pair: its box now sits on the current position and DIS only has to resolve the
residual (articulation). Otherwise it is exactly cfg._step(soft, g, anchor_g).

Inputs are the same as cfg._step (no GT, detector, future frames or stored state).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .lean import roi_box

_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@dataclass
class RescueParams:
    min_shift: float = 8.0  # px; below this plain DIS handles it (chosen on train clips)
    max_pts: int = 80
    min_pts: int = 8
    fb_tol: float = 1.0  # px, forward-backward LK error
    inlier_tol: float = 3.0  # px around the median translation
    min_inlier: float = 0.5  # fraction of tracked points agreeing with the median
    win: int = 21
    levels: int = 4
    compact: bool = False
    motion_gate: float = 0.0


DEFAULT = RescueParams()
# Gated, cropped LK for live use. A large subject is tracked at half resolution, where a
# 21 px window would span 42 original pixels and mix in background: use 15 px.
FAST = RescueParams(compact=True, motion_gate=18.0, max_pts=48, levels=3, win=15)


def estimate_shift(soft, g, anchor_g, p: RescueParams = DEFAULT):
    """Return ((dx, dy) or None, diagnostics) in original image pixels."""
    info = {"pts": 0, "inlier": 0.0}
    scale = 1
    if p.compact:
        # Only pay for tracking when the previous foreground actually changed.
        sampled = (soft[::4, ::4] > 0.5).astype(np.uint8)
        count = cv2.countNonZero(sampled)
        if not count or count > sampled.size * 0.25:
            return None, info
        if cv2.mean(cv2.absdiff(anchor_g[::4, ::4], g[::4, ::4]), mask=sampled)[0] < p.motion_gate:
            return None, info
        # Preserve corners on tiny subjects; downsample large ones.
        scale = 2 if count > 400 else 1
        if scale > 1:
            g, anchor_g = (
                cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                for a in (g, anchor_g)
            )
    m = soft[::scale, ::scale][: g.shape[0], : g.shape[1]] > 0.5
    box = roi_box(m, 0.15, 16)
    if box is None:
        return None, info
    y0, y1, x0, x1 = box
    mk = cv2.erode(m[y0:y1, x0:x1].astype(np.uint8), _K5, iterations=1)
    pts = cv2.goodFeaturesToTrack(anchor_g[y0:y1, x0:x1], p.max_pts, 0.01, 5, mask=mk, blockSize=5)
    if pts is None or len(pts) < p.min_pts:
        return None, info
    pts = (pts.reshape(-1, 2) + np.float32([x0, y0])).reshape(-1, 1, 2)
    if p.compact:
        # Run both LK pyramids only on a search window around the foreground.
        pad = 96 // scale
        y, x = max(y0 - pad, 0), max(x0 - pad, 0)
        area = np.s_[y : y1 + pad, x : x1 + pad]
        g, anchor_g = g[area], anchor_g[area]
        pts -= np.float32([x, y])
    lk = dict(
        winSize=(p.win, p.win),
        maxLevel=p.levels,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    nxt, s1, _ = cv2.calcOpticalFlowPyrLK(anchor_g, g, pts, None, **lk)
    back, s2, _ = cv2.calcOpticalFlowPyrLK(g, anchor_g, nxt, None, **lk)
    ok = (s1.ravel() == 1) & (s2.ravel() == 1)
    ok &= np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < p.fb_tol
    info["pts"] = int(ok.sum())
    if ok.sum() < p.min_pts:
        return None, info
    d = (nxt - pts).reshape(-1, 2)[ok]
    med = np.median(d, axis=0)
    inl = np.linalg.norm(d - med, axis=1) < p.inlier_tol
    info["inlier"] = float(inl.mean())
    if inl.mean() < p.min_inlier:
        return None, info
    t = d[inl].mean(0) * scale
    return (float(t[0]), float(t[1])), info


def _shift(img, dx, dy, border, value=0):
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=border, borderValue=value
    )


def rescue_step(cfg, soft, g, anchor_g, p: RescueParams = DEFAULT):
    """Drop-in for cfg._step(soft, g, anchor_g) (no ego homography). Returns (soft, stats);
    stats adds rescue_dx/dy (0 when not used), rescue (bool), rescue_pts, rescue_inlier."""
    shift, info = estimate_shift(soft, g, anchor_g, p)
    dx = dy = 0
    if shift is not None and np.hypot(*shift) >= p.min_shift:
        dx, dy = int(round(shift[0])), int(round(shift[1]))
    if dx or dy:
        soft = _shift(soft, dx, dy, cv2.BORDER_CONSTANT, 0)
        anchor_g = _shift(anchor_g, dx, dy, cv2.BORDER_REPLICATE)
    out, st = cfg._step(soft, g, anchor_g)
    st = dict(st)
    st.update(
        rescue=bool(dx or dy),
        rescue_dx=dx,
        rescue_dy=dy,
        rescue_pts=info["pts"],
        rescue_inlier=info["inlier"],
    )
    return out, st
