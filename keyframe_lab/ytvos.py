"""People in the YouTube-VOS 2019 test videos, for accuracy on footage this project never used.

Layout (docs/unseen/README.md has the download steps):

    data/YTVOS/test/JPEGImages/<video>/<frame>.jpg    every frame, 30 fps
    data/YTVOS/test/Annotations/<video>/<frame>.png   object ids, every fifth frame
    data/YTVOS/test/meta.json                         the category of every object

The label is the union of the objects whose category is "person". Frames are scaled to DAVIS's
480p width, the size every other study here runs at. Not everybody in a picture is labelled;
`unlabeled` measures that with a detector that is not part of any comparison.

Videos are divided by a hash of their id, fixed before any of them was scored: about a third may
be used for choices ("dev"), the rest only for the final test ("test").
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .video import _resized_size

ROOT = Path("data/YTVOS/test")
LONG_SIDE = 854
MAX_UNLABELED = 0.25  # as for DAVIS (scripts/run_davis.py --max-unlabeled)


def part_of(video: str) -> str:
    return "dev" if int(hashlib.sha256(video.encode()).hexdigest(), 16) % 3 == 0 else "test"


def videos(part: str | None = None, root=ROOT) -> list[str]:
    if part not in (None, "dev", "test"):
        raise ValueError(f"unknown part {part!r}")
    names = sorted(p.name for p in (Path(root) / "JPEGImages").iterdir() if p.is_dir())
    return [v for v in names if part in (None, part_of(v))]


def frame_numbers(video: str, root=ROOT) -> list[int]:
    n = sorted(int(p.stem) for p in (Path(root) / "JPEGImages" / video).glob("*.jpg"))
    if not n or n != list(range(n[0], n[0] + len(n))):
        raise ValueError(f"{video}: frames are missing")
    return n


def load_frames(video: str, root=ROOT, only=None) -> list[np.ndarray]:
    """BGR frames at the working size. `only`: indices into the video, default all."""
    n = frame_numbers(video, root)
    out = []
    for i in range(len(n)) if only is None else only:
        f = cv2.imread(str(Path(root) / "JPEGImages" / video / f"{n[i]:05d}.jpg"))
        h, w = f.shape[:2]
        size = _resized_size(w, h, LONG_SIDE)
        out.append(f if size == (w, h) else cv2.resize(f, size, interpolation=cv2.INTER_AREA))
    return out


def load_labels(video: str, root=ROOT) -> dict[int, np.ndarray]:
    """{index into the video: (H, W) bool person mask} for every labelled frame."""
    from PIL import Image

    root = Path(root)
    objects = json.loads((root / "meta.json").read_text())["videos"][video]["objects"]
    people = [int(k) for k, v in objects.items() if v["category"] == "person"]
    if not people:
        raise ValueError(f"{video}: nobody is labelled")
    first = frame_numbers(video, root)[0]
    out = {}
    for p in sorted((root / "Annotations" / video).glob("*.png")):
        ids = np.array(Image.open(p))
        h, w = ids.shape
        mask = np.isin(ids, people).astype(np.uint8)
        size = _resized_size(w, h, LONG_SIDE)
        out[int(p.stem) - first] = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
    return out


def unlabeled(reference: dict[int, np.ndarray], labels: dict[int, np.ndarray]) -> float:
    """Share of the reference detector's person pixels that lie outside every labelled person."""
    if reference.keys() != labels.keys():
        raise ValueError("the reference must cover exactly the labelled frames")
    found = sum(int(m.sum()) for m in reference.values())
    outside = sum(int((m & ~labels[t]).sum()) for t, m in reference.items())
    return outside / max(found, 1)
