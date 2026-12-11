"""Strategies: decide, frame by frame, what mask to output and what it costs.

A strategy only sees the models through `Oracle`, which counts every call. Cost is computed
from those counts, never from what a strategy claims, so a strategy can't under-report.

Offline idealization (stages 1-2): a heavy call's result is available on the same frame it is
requested. `latency.py` (Stage 3) drops that assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol

import numpy as np


@dataclass
class CallCounts:
    heavy: int = 0
    tiny: int = 0
    flow: int = 0  # DIS calls
    warp: int = 0  # cv2.remap of a mask (cheap, but counted so nothing is free)
    refine: int = 0  # Stage 4 refiner network calls


class Oracle:
    """Model access for strategies, backed by caches, with call counting."""

    def __init__(
        self,
        heavy: np.ndarray,
        tiny: np.ndarray | None = None,
        frames: np.ndarray | None = None,
        flows: "FlowStore | None" = None,
    ):
        self._heavy, self._tiny, self._frames = heavy, tiny, frames
        self._flows = flows
        self.counts = CallCounts()
        self.num_frames = len(heavy)

    def flow(self, dst: int, src: int) -> np.ndarray:
        """Backward flow field on frame `dst` pointing into frame `src` (see flow.py)."""
        if self._flows is None:
            raise RuntimeError("no flow store loaded")
        self.counts.flow += 1
        return self._flows.get(dst, src)

    def heavy(self, t: int) -> np.ndarray:
        self.counts.heavy += 1
        return self._heavy[t]

    def tiny(self, t: int) -> np.ndarray:
        if self._tiny is None:
            raise RuntimeError("no tiny-model cache loaded")
        self.counts.tiny += 1
        return self._tiny[t]

    def warp(self, img: np.ndarray, flow: np.ndarray) -> np.ndarray:
        from .flow import warp

        self.counts.warp += 1
        return warp(img, flow)

    def refine(self, refiner, frame, soft, conf) -> np.ndarray:
        self.counts.refine += 1
        return refiner(frame, soft, conf)

    def frame(self, t: int) -> np.ndarray:
        """Raw frame access is free (the camera gives it to everyone)."""
        if self._frames is None:
            raise RuntimeError("frames not loaded")
        return self._frames[t]


class FlowStore:
    """Computes flows on demand and memoizes them, so the N=1..16 sweep doesn't recompute
    the same (dst, src) pair. Memoization only saves wall time here; the Oracle still bills
    every request, as a live system would have to compute it. `ms` keeps the latency of each
    pair actually computed, for the cost model."""

    def __init__(self, frames: np.ndarray, flow_fn, max_items: int = 4096):
        self.frames, self.flow_fn, self.max_items = frames, flow_fn, max_items
        self._memo: dict[tuple[int, int], np.ndarray] = {}
        self.ms: list[float] = []

    def get(self, dst: int, src: int) -> np.ndarray:
        key = (dst, src)
        f = self._memo.get(key)
        if f is None:
            r = self.flow_fn(self.frames[dst], self.frames[src])
            self.ms.append(r.ms)
            f = r.flow
            if len(self._memo) < self.max_items:
                self._memo[key] = f
        return f

    @property
    def median_ms(self) -> float:
        return float(np.median(self.ms)) if self.ms else 0.0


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


@dataclass
class WarpChained:
    """Heavy every N frames; in between, warp the previous output one frame forward with
    flow(t -> t-1). One flow call per non-key frame. Cheap, but warp error accumulates and
    anything the previous mask lost (occluded, out of frame) never comes back until the next
    keyframe. This is Deep Feature Flow's propagation applied to masks instead of features."""

    n: int
    name: str = "warp_chained"

    @property
    def params(self):
        return {"N": self.n}

    def run(self, oracle):
        soft = None
        for t in range(oracle.num_frames):
            key = t % self.n == 0
            if key:
                soft = oracle.heavy(t).astype(np.float32)
            else:
                soft = oracle.warp(soft, oracle.flow(t, t - 1))
            yield soft > 0.5, {"keyframe": key, "since_key": t % self.n}


@dataclass
class WarpStraight:
    """Heavy every N frames; in between, warp the keyframe mask directly with flow(t -> k).
    One flow call per non-key frame, same as chained, but no accumulation: each frame is one
    interpolation away from the heavy mask. Weaker when t-k is large, because DIS has to
    match across a big displacement in one go."""

    n: int
    name: str = "warp_straight"

    @property
    def params(self):
        return {"N": self.n}

    def run(self, oracle):
        key_mask, k = None, 0
        for t in range(oracle.num_frames):
            key = t % self.n == 0
            if key:
                k, key_mask = t, oracle.heavy(t).astype(np.float32)
                out = key_mask
            else:
                out = oracle.warp(key_mask, oracle.flow(t, k))
            yield out > 0.5, {"keyframe": key, "since_key": t - k}
