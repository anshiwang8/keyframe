"""Which part of the frame the detector should look at.

The network's input size is fixed. When everybody known so far fits in part of the frame, a crop
gives the network, and its mask grid of a quarter of the input size, more pixels per person for
the same cost. The crop has the shape of the network input, so nothing is stretched.

People outside the crop cannot be found, so a caller has to look at the whole frame regularly.
"""

from __future__ import annotations

import cv2
import numpy as np

ASPECT = 512 / 288


def crop_for(mask, shape, aspect=ASPECT, frac=0.15, px=12, floor=0.45):
    """(x0, y0, x1, y1) around the foreground of a bool or uint8 `mask`, in pixels of a frame of
    `shape` (h, w), or None if the whole frame is the better choice.

    The mask may be smaller than the frame (a compact chain state). frac, px: border on every
    side, as a share of the box and in pixels. floor: narrowest crop, as a share of the width."""
    h, w = shape
    x, y, bw, bh = cv2.boundingRect(np.asarray(mask).view(np.uint8))
    if not bw:
        return None
    sy, sx = h / mask.shape[0], w / mask.shape[1]
    x, bw, y, bh = x * sx, bw * sx, y * sy, bh * sy
    cw, ch = bw * (1 + 2 * frac) + 2 * px, bh * (1 + 2 * frac) + 2 * px
    cw = max(cw, ch * aspect, floor * w)
    ch = cw / aspect
    if cw >= 0.85 * w or ch >= 0.95 * h:
        return None
    x0 = int(round(min(max(x + bw / 2 - cw / 2, 0), w - cw)))
    y0 = int(round(min(max(y + bh / 2 - ch / 2, 0), h - ch)))
    return x0, y0, min(w, x0 + int(round(cw))), min(h, y0 + int(round(ch)))
