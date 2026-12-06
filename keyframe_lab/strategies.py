"""Strategies: decide, frame by frame, what mask to output and what it costs.

A strategy only sees the models through `Oracle`, which counts every call. Cost is computed
from those counts, never from what a strategy claims, so a strategy can't under-report.

Offline idealization (week 1): a heavy call's result is available on the same frame it is
requested. Live, it arrives `d` frames later; that is the week 3 async catch-up work.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol

import numpy as np


@dataclass
class CallCounts:
    heavy: int = 0
    tiny: int = 0
    flow: int = 0  # week 2


class Oracle:
    """Model access for strategies, backed by caches, with call counting."""

    def __init__(self, heavy: np.ndarray, tiny: np.ndarray | None = None, frames: np.ndarray | None = None):
        self._heavy, self._tiny, self._frames = heavy, tiny, frames
        self.counts = CallCounts()
        self.num_frames = len(heavy)

    def heavy(self, t: int) -> np.ndarray:
        self.counts.heavy += 1
        return self._heavy[t]

    def tiny(self, t: int) -> np.ndarray:
        if self._tiny is None:
            raise RuntimeError("no tiny-model cache loaded")
        self.counts.tiny += 1
        return self._tiny[t]

    def frame(self, t: int) -> np.ndarray:
        """Raw frame access is free (the camera gives it to everyone)."""
        if self._frames is None:
            raise RuntimeError("frames not loaded")
        return self._frames[t]


class Strategy(Protocol):
    name: str
    params: dict

    def run(self, oracle: Oracle) -> Iterator[tuple[np.ndarray, dict]]:
        """Yield (mask, info) for each frame t = 0..T-1. `info` goes into the per-frame log."""
        ...


@dataclass
class HeavyEveryFrame:
    name: str = "heavy"
    params: dict = field(default_factory=dict)

    def run(self, oracle):
        for t in range(oracle.num_frames):
            yield oracle.heavy(t), {"keyframe": True, "since_key": 0}


@dataclass
class TinyEveryFrame:
    name: str = "tiny"
    params: dict = field(default_factory=dict)

    def run(self, oracle):
        for t in range(oracle.num_frames):
            yield oracle.tiny(t), {"keyframe": False, "since_key": 0}


@dataclass
class HoldLast:
    """Run heavy every N frames, repeat its mask in between. N=1 is HeavyEveryFrame."""

    n: int
    name: str = "hold_last"

    @property
    def params(self):
        return {"N": self.n}

    def run(self, oracle):
        last = None
        for t in range(oracle.num_frames):
            if t % self.n == 0:
                last = oracle.heavy(t)
            yield last, {"keyframe": t % self.n == 0, "since_key": t % self.n}
