"""Mask utilities: IoU, compact storage."""

from __future__ import annotations

import numpy as np


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """IoU of two boolean masks. Both empty counts as a perfect 1.0.

    Assumption: an empty frame where both agree there is no person is a correct answer, so
    it scores 1.0. `eval` also records `gt_empty` so these frames can be filtered out.
    """
    pred = pred.astype(bool, copy=False)
    gt = gt.astype(bool, copy=False)
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum() / union)


def pack(masks: np.ndarray) -> np.ndarray:
    """(T, H, W) bool -> bit-packed uint8 (8x smaller)."""
    return np.packbits(masks.astype(bool), axis=-1)


def unpack(packed: np.ndarray, width: int) -> np.ndarray:
    return np.unpackbits(packed, axis=-1, count=width).astype(bool)
