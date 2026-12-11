"""Stage 3: strategies where the heavy result is late.

Live, the heavy model (~0.5 s/frame on CPU) runs in the background. A heavy call on frame k
returns at frame k + d. Stages 1-2 assumed d = 0. Here every strategy only uses heavy results
that have already arrived at the frame it is answering for.

Catch-up warp is the idea from Li et al., "Low-Latency Video Semantic Segmentation" (CVPR
2018): the slow branch runs on keyframes while a cheap branch keeps every frame current, and
the slow result is propagated forward to the present when it lands. Here the cheap branch is
DIS flow on masks: per-frame flows are already being computed to keep the display mask
moving, so they are kept in a ring buffer of the last d frames, and the late keyframe mask is
pushed through them (k -> k+1 -> ... -> now) the moment it arrives. No extra flow calls; d
extra remaps, and d flow fields of memory.

All three strategies output None until the first heavy result arrives (frame d); scoring
skips those frames, so compare on frames t >= d.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class LateHoldLast:
    """The naive live baseline: show the newest heavy mask that has arrived. It is always at
    least d frames stale."""

    n: int
    d: int
    name: str = "late_hold_last"

    @property
    def params(self):
        return {"N": self.n, "d": self.d}

    def run(self, oracle):
        pending, shown, key = {}, None, None
        for t in range(oracle.num_frames):
            if t % self.n == 0:
                pending[t + self.d] = (t, oracle.heavy(t))  # launched now, readable at t + d
            if t in pending:
                key, shown = pending.pop(t)
            yield shown, {"since_key": None if key is None else t - key}


@dataclass
class CatchUpChained:
    """Keep the display mask current with per-frame chained warps. When the heavy mask for
    frame k lands at k+d, warp it through the buffered flows k+1..k+d and replace the
    display mask with it."""

    n: int
    d: int
    name: str = "catchup_chained"

    @property
    def params(self):
        return {"N": self.n, "d": self.d}

    def run(self, oracle):
        pending, soft, key = {}, None, None
        buf = deque(maxlen=max(self.d, 1))  # flow(t, t-1) for the last d frames
        for t in range(oracle.num_frames):
            if t % self.n == 0:
                pending[t + self.d] = (t, oracle.heavy(t))
            if t > 0:
                f = oracle.flow(t, t - 1)
                buf.append(f)
                if soft is not None:
                    soft = oracle.warp(soft, f)
            if t in pending:
                key, m = pending.pop(t)
                m = m.astype(np.float32)
                for f in (
                    list(buf)[len(buf) - (t - key) :] if t > key else []
                ):  # flows k+1 .. t, oldest first
                    m = oracle.warp(m, f)
                soft = m
            yield (
                (None if soft is None else soft > 0.5),
                {"since_key": None if key is None else t - key},
            )


@dataclass
class CatchUpStraight:
    """When the heavy mask for k has landed, warp it straight to the current frame with one
    flow(t, k) per frame. Needs only frame k kept around, but DIS has to match across at
    least d frames of motion, every frame."""

    n: int
    d: int
    name: str = "catchup_straight"

    @property
    def params(self):
        return {"N": self.n, "d": self.d}

    def run(self, oracle):
        pending, key, km = {}, None, None
        for t in range(oracle.num_frames):
            if t % self.n == 0:
                pending[t + self.d] = (t, oracle.heavy(t))
            if t in pending:
                key, km = pending.pop(t)
                km = km.astype(np.float32)
            if km is None:
                yield None, {"since_key": None}
            elif t == key:
                yield km > 0.5, {"since_key": 0}
            else:
                yield oracle.warp(km, oracle.flow(t, key)) > 0.5, {"since_key": t - key}
