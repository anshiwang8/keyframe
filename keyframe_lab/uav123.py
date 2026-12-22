"""UAV123 (Mueller et al., ECCV 2016): the real sequences that follow a person.

Layout expected under `root` (git-ignored, not redistributed):

    anno/...__<clip>.txt          x, y, w, h per frame, NaN while the target is out of sight
    anno/...configSeqs.m          frame range of every clip
    seq/<sequence>/000001.jpg     1280x720 frames at 30 fps

Several clips can be cut from one flight (person14_1, person14_2, ...). `split` keeps all
clips of a flight on one side. The three simulator sequences (person*_s) are left out.
"""

from __future__ import annotations

import queue
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_ROW = re.compile(
    r"'name','((?:person|group|wakeboard)\w+)','path','[^']*\\(\w+)\\','startFrame',(\d+),"
    r"'endFrame',(\d+)"
)


@dataclass(frozen=True)
class Clip:
    name: str
    scene: str
    first: int  # 1-based, inclusive, as in configSeqs.m
    last: int
    root: Path

    def __len__(self):
        return self.last - self.first + 1

    def path(self, i: int) -> Path:
        return self.root / "seq" / self.scene / f"{self.first + i:06d}.jpg"

    def boxes(self) -> np.ndarray:
        """(T, 4) x0, y0, x1, y1 in frame pixels; NaN rows where the target is not visible."""
        (f,) = [
            p
            for p in (self.root / "anno").glob(f"*UAV123__{self.name}.txt")
            if "__att__" not in p.name
        ]
        b = np.genfromtxt(f, delimiter=",", dtype=float).reshape(-1, 4)
        if len(b) != len(self):
            raise ValueError(f"{self.name}: {len(b)} labels for {len(self)} frames")
        b[(b[:, 2] <= 0) | (b[:, 3] <= 0)] = np.nan
        b[:, 0] -= 1  # MATLAB pixels start at 1
        b[:, 1] -= 1
        b[:, 2:] += b[:, :2]
        return b

    def frames(self, count=None, ahead=8):
        """Yield frames in order, decoded on a helper thread."""
        q, stop = queue.Queue(ahead), threading.Event()

        def work():
            for i in range(count or len(self)):
                if stop.is_set():
                    return
                q.put(cv2.imread(str(self.path(i))))
            q.put(None)

        t = threading.Thread(target=work, daemon=True)
        t.start()
        try:
            while (f := q.get()) is not None:
                yield f
        finally:
            stop.set()
            while t.is_alive():
                try:
                    q.get(timeout=0.05)
                except queue.Empty:
                    pass


def clips(root) -> list[Clip]:
    root = Path(root)
    text = min((root / "anno").glob("*configSeqs.m")).read_text(encoding="latin-1")
    rows = {}
    for name, scene, a, b in _ROW.findall(text):
        if not scene.endswith("_s"):
            rows[name] = Clip(name, scene, int(a), int(b), root)
    parts = {c.scene for c in rows.values() if c.name != c.scene}
    keep = [c for c in rows.values() if c.name != c.scene or c.scene not in parts]
    return sorted(keep, key=lambda c: c.name)


def split(all_clips) -> tuple[list[Clip], list[Clip]]:
    """(tuning, held-out) halves by flight, balanced within person, group and wakeboard."""
    rng = np.random.default_rng(0)
    dev = set()
    for kind in ("group", "person", "wakeboard"):
        scenes = sorted({c.scene for c in all_clips if c.scene.startswith(kind)})
        dev |= {scenes[i] for i in rng.permutation(len(scenes))[: len(scenes) // 2]}
    return [c for c in all_clips if c.scene in dev], [c for c in all_clips if c.scene not in dev]
