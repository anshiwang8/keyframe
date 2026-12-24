"""The four labelled MOTS20 street sequences (Voigtlaender et al., CVPR 2019): every pedestrian in
every frame has a hand-made mask, and unclear regions are marked to be ignored.

Layout: https://motchallenge.net/data/MOTS.zip unpacked so that data/MOTS/train/MOTS20-02/ holds
img1/, gt/gt.txt and seqinfo.ini. Frames are scaled to 480p like everywhere else.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .video import _resized_size

ROOT = Path("data/MOTS/train")
LONG_SIDE = 854
PEDESTRIAN, IGNORE = 2, 10


def videos(part=None, root=ROOT) -> list[str]:
    return sorted(p.name for p in Path(root).iterdir() if (p / "gt/gt.txt").exists())


def frame_numbers(video, root=ROOT) -> list[int]:
    n = sorted(int(p.stem) for p in (Path(root) / video / "img1").glob("*.jpg"))
    if n != list(range(1, len(n) + 1)):
        raise ValueError(f"{video}: frames are missing")
    return n


def load_frames(video, root=ROOT, only=None) -> list[np.ndarray]:
    n = frame_numbers(video, root)
    out = []
    for i in range(len(n)) if only is None else only:
        f = cv2.imread(str(Path(root) / video / "img1" / f"{n[i]:06d}.jpg"))
        size = _resized_size(f.shape[1], f.shape[0], LONG_SIDE)
        same = size == (f.shape[1], f.shape[0])
        out.append(f if same else cv2.resize(f, size, interpolation=cv2.INTER_AREA))
    return out


def decode_rle(text: str, h: int, w: int) -> np.ndarray:
    """COCO's compressed run lengths -> (h, w) bool. Runs go down the columns, background first;
    each is a base-32 number, from the fourth on relative to the last but one."""
    runs, i = [], 0
    while i < len(text):
        value = shift = 0
        while True:
            c = ord(text[i]) - 48
            value |= (c & 31) << shift
            i, shift = i + 1, shift + 5
            if not c & 32:
                break
        if c & 16:
            value -= 1 << shift
        runs.append(value + (runs[-2] if len(runs) > 2 else 0))
    if min(runs) < 0 or sum(runs) != h * w:
        raise ValueError("run lengths do not fill the frame")
    inside = np.arange(len(runs)) % 2 == 1
    return np.repeat(inside, runs).reshape(w, h).T


def load_labels(video, root=ROOT):
    """-> ({index: (H, W) bool pedestrians}, {index: (H, W) bool ignored}) for every frame."""
    size, masks = None, {PEDESTRIAN: {}, IGNORE: {}}
    for line in (Path(root) / video / "gt/gt.txt").read_text().splitlines():
        t, _, kind, h, w, rle = line.split(" ")
        kind, h, w = int(kind), int(h), int(w)
        if kind not in masks:
            continue
        m = decode_rle(rle, h, w)
        size = _resized_size(w, h, LONG_SIDE)
        t = int(t) - 1
        masks[kind][t] = m | masks[kind].get(t, False)
    empty = np.zeros(size[::-1], bool)

    def scaled(m):
        return cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    n = range(len(frame_numbers(video, root)))
    return tuple(
        {t: scaled(masks[k][t]) if t in masks[k] else empty for t in n}
        for k in (PEDESTRIAN, IGNORE)
    )
