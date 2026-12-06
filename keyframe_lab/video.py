"""Frame sources: a video file or a webcam, with optional resize and frame cap."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    fps: float
    width: int
    height: int
    num_frames: int  # after max_frames cap; -1 for live sources


def _open(source: str | int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video source {source!r}")
    return cap


def probe(path: str, max_frames: int | None = None, long_side: int | None = None) -> VideoInfo:
    cap = _open(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if long_side:
        w, h = _resized_size(w, h, long_side)
    if max_frames:
        n = min(n, max_frames)
    return VideoInfo(str(path), fps, w, h, n)


def _resized_size(w: int, h: int, long_side: int) -> tuple[int, int]:
    s = long_side / max(w, h)
    if s >= 1:
        return w, h
    # keep even dims so video writers are happy
    return int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)


def read_frames(
    source: str | int, max_frames: int | None = None, long_side: int | None = None
) -> Iterator[np.ndarray]:
    """Yield BGR uint8 frames. `source` is a path or a webcam index."""
    cap = _open(source)
    i = 0
    try:
        while max_frames is None or i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if long_side:
                h, w = frame.shape[:2]
                nw, nh = _resized_size(w, h, long_side)
                if (nw, nh) != (w, h):
                    frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            yield frame
            i += 1
    finally:
        cap.release()


def load_frames(path: str, max_frames: int | None = None, long_side: int | None = None) -> np.ndarray:
    """Load a whole clip into memory as (T, H, W, 3) uint8.

    Fine for evaluation clips (~1000 frames at 640px is ~900 MB... so keep clips short or
    downscale). Week 2 flow code needs random access to frames, hence this helper.
    """
    return np.stack(list(read_frames(path, max_frames, long_side)))
