"""Okutama-Action (Barekatain et al., CVPR Workshops 2017): people filmed by drones in 4K.

43 one-minute videos, up to nine people each, every person with a box and an identity. In 4K there
is room to move a smaller camera around inside the recording: see virtual_camera.py.

Layout expected under `root` (git-ignored, not redistributed), from TrainSetVideos.zip and
TestSetVideos.zip of http://okutama-action.org:

    train/videos/1.1.2.mp4 ...   train/labels/1.1.2.txt ...   (SingleActionTrackingLabels)
    test/videos/1.1.8.mp4 ...    test/labels/1.1.8.txt ...

In many videos the labels run a constant number of frames ahead of the pictures. `SHIFT` corrects
that. scripts/okutama_shift.py found the numbers by comparing the labels with detections.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/OKUTAMA")
SIZE = (3840, 2160)
FPS = 30000 / 1001
SHIFT = {
    "1.1.1": 22,
    "1.1.6": 1,
    "1.1.11": 1,
    "1.2.3": 2,
    "1.2.5": 1,
    "1.2.6": 1,
    "1.2.7": 10,
    "1.2.8": 1,
    "1.2.9": 27,
    "1.2.10": 20,
    "1.2.11": 12,
    "2.1.1": 18,
    "2.1.5": 25,
    "2.1.7": 4,
    "2.1.8": 14,
    "2.2.1": 20,
    "2.2.4": 23,
    "2.2.5": 21,
    "2.2.6": 9,
    "2.2.7": 25,
    "2.2.8": 1,
    "2.2.9": 1,
    "2.2.10": 18,
    "2.2.11": 23,
}
# Too few or too poor detections to be sure of the shift: not used for tuning.
UNSURE = ("1.1.9", "2.2.4", "2.2.5", "2.2.6", "2.2.7")


def videos(part, root=ROOT) -> list[str]:
    """part: "train" or "test", the dataset's own split."""
    found = (p.stem for p in (Path(root) / part / "videos").iterdir())
    return sorted(found, key=lambda s: [int(v) for v in s.split(".")])


def path(part, video, root=ROOT) -> Path:
    (p,) = (Path(root) / part / "videos").glob(f"{video}.m*")
    return p


def read_labels(part, video, root=ROOT) -> dict[int, dict[int, tuple]]:
    """{person: {label frame: (x0, y0, x1, y1)}} where the person is in the picture."""
    out: dict[int, dict[int, tuple]] = {}
    for line in (Path(root) / part / "labels" / f"{video}.txt").read_text().splitlines():
        who, x0, y0, x1, y1, t, lost, *_ = line.split(" ")
        if lost == "0":
            out.setdefault(int(who), {})[int(t)] = float(x0), float(y0), float(x1), float(y1)
    return out


def on_feet(part, video, who, start, stop, root=ROOT) -> bool:
    """Is this person never labelled as sitting or lying from frame `start` to `stop`?"""
    shift = SHIFT.get(video, 0)
    for line in (Path(root) / part / "labels" / f"{video}.txt").read_text().splitlines():
        p = line.split(" ")
        if int(p[0]) == who and start <= int(p[5]) - shift < stop:
            if '"Sitting"' in p[10:] or '"Lying"' in p[10:]:
                return False
    return True


def tracks(part, video, count, root=ROOT) -> dict[int, np.ndarray]:
    """{person: (count, 4) boxes in 4K pixels per frame of the video, NaN out of sight}"""
    shift, out = SHIFT.get(video, 0), {}
    for who, boxes in read_labels(part, video, root).items():
        b = np.full((count, 4), np.nan)
        for t, box in boxes.items():
            if 0 <= t - shift < count:
                b[t - shift] = box
        if not np.isnan(b).all():
            out[who] = b
    return out


def episodes(boxes, count, shortest=6.0, longest=20.0, most=8, seed=0):
    """Whom to follow, and when: [(person, first frame, frame after the last)].

    Everybody's stay in the picture is cut into pieces of `shortest` to `longest` seconds. A piece
    starts when the person is wholly in the picture and touches nobody. `most` of them are drawn
    for a video. Uses the labels only."""
    short, long = (int(round(s * FPS)) for s in (shortest, longest))
    found = []
    for who, b in boxes.items():
        alone = np.ones(count, bool)
        for other, o in boxes.items():
            if other != who:  # comparisons with NaN are False
                alone &= ~((o[:, :2] < b[:, 2:] + 10) & (o[:, 2:] > b[:, :2] - 10)).all(1)
        whole = (b[:, :2] > 5).all(1) & (b[:, 2:] < np.array(SIZE) - 5).all(1)
        good = np.flatnonzero(alone & whole)
        edge = np.flatnonzero(np.diff(np.r_[False, ~np.isnan(b[:, 0]), False].astype(int)))
        for t, end in zip(edge[::2], edge[1::2]):
            while True:
                start = good[np.searchsorted(good, t) :][:1]
                if not len(start) or start[0] + short > end:
                    break
                stop = min(int(start[0]) + long, int(end))
                found.append((int(who), int(start[0]), stop))
                t = stop
    pick = np.random.default_rng([seed, count]).permutation(len(found))[:most]
    return sorted((found[i] for i in pick), key=lambda e: e[1])


def length(part, video, root=ROOT) -> int:
    cap = cv2.VideoCapture(str(path(part, video, root)))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def frames(part, video, start=0, stop=None, root=ROOT, ahead=6):
    """Yield (index, 4K BGR frame), decoded on a helper thread."""
    q, halt = queue.Queue(ahead), threading.Event()

    def work():
        cap = cv2.VideoCapture(str(path(part, video, root)))
        i = 0
        try:
            while not halt.is_set() and (stop is None or i < stop):
                if not cap.grab():
                    break
                if i >= start:
                    q.put((i, cap.retrieve()[1]))
                i += 1
        finally:
            cap.release()
            q.put(None)

    t = threading.Thread(target=work, daemon=True)
    t.start()
    try:
        while (item := q.get()) is not None:
            yield item
    finally:
        halt.set()
        while t.is_alive():
            try:
                q.get(timeout=0.05)
            except queue.Empty:
                pass
