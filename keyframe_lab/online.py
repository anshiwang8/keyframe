"""Frame-in, mask-out pipelines that call the real models (no caches).

`SyncPipeline` runs one strategy sequentially: every model call happens inline, so wall time
per frame is the honest single-stream cost. The benchmark uses it to check the cache-based
cost model and to measure memory and energy.

`AsyncCatchUp` is the live version (Stage 3): the heavy model runs in a background thread on
whatever frame was current when it became free, and its result is warped forward through
buffered per-frame flows when it lands (Li et al., CVPR 2018 style catch-up). It also exposes
the stale heavy mask, so the demo can show naive hold-last side by side with the same heavy
results.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .flow import DISFlow, fb_confidence, warp

MODES = ("heavy", "tiny", "hold", "chained", "straight", "chained_refined")


@dataclass
class StepInfo:
    ms: float
    keyframe: bool = False
    parts: dict = field(default_factory=dict)  # ms per component this frame


class SyncPipeline:
    def __init__(
        self,
        mode: str,
        heavy=None,
        tiny=None,
        flow: DISFlow | None = None,
        n: int = 8,
        refiner=None,
    ):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode, self.heavy, self.tiny, self.flow, self.n, self.refiner = (
            mode,
            heavy,
            tiny,
            flow,
            n,
            refiner,
        )
        self.t, self.prev, self.key_frame, self.key_mask, self.soft = -1, None, None, None, None

    def step(self, frame: np.ndarray) -> tuple[np.ndarray, StepInfo]:
        t0 = time.perf_counter()
        self.t += 1
        parts = {}
        mode = self.mode
        if mode == "heavy":
            r = self.heavy(frame)
            parts["heavy"] = r.ms
            out, key = r.mask, True
        elif mode == "tiny":
            r = self.tiny(frame)
            parts["tiny"] = r.ms
            out, key = r.mask, False
        else:
            key = self.t % self.n == 0
            if key:
                r = self.heavy(frame)
                parts["heavy"] = r.ms
                self.key_frame, self.key_mask = frame, r.mask.astype(np.float32)
                self.soft = self.key_mask
            elif mode == "hold":
                pass
            elif mode in ("chained", "chained_refined"):
                f = self.flow(frame, self.prev)
                parts["flow"] = f.ms
                self.soft = warp(self.soft, f.flow)
            elif mode == "straight":
                f = self.flow(frame, self.key_frame)
                parts["flow"] = f.ms
                self.soft = warp(self.key_mask, f.flow)
            out = self.soft
            if mode == "chained_refined" and not key:
                t1 = time.perf_counter()
                out = self.refiner(frame, self.soft, None)
                parts["refine"] = (time.perf_counter() - t1) * 1e3
            out = out > 0.5
        self.prev = frame
        return out, StepInfo((time.perf_counter() - t0) * 1e3, key, parts)


class AsyncCatchUp:
    """Heavy model in a background thread; per-frame chained flow keeps the mask current.

    step(frame) returns (catch_up_mask, stale_heavy_mask, info). Memory: one flow field per
    frame of heavy latency is buffered (H x W x 2 float32 each), dropped once used.
    """

    def __init__(self, heavy, flow: DISFlow, confidence: bool = False):
        self.heavy, self.flow, self.confidence = heavy, flow, confidence
        self.conf: np.ndarray | None = None  # forward-backward consistency of the latest flow
        self.t, self.prev, self.soft, self.stale = -1, None, None, None
        self.flows: OrderedDict[int, np.ndarray] = OrderedDict()  # t -> flow(t, t-1)
        self._lock = threading.Lock()
        self._job: tuple[int, np.ndarray] | None = None
        self._result: tuple[int, np.ndarray, float] | None = None
        self._busy_k: int | None = None
        self._wake = threading.Event()
        self._stop = False
        self.last_latency_frames: int | None = None
        self.last_heavy_ms: float | None = None
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while not self._stop:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                job, self._job = self._job, None
            if job is None:
                continue
            k, frame = job
            r = self.heavy(frame)
            with self._lock:
                self._result = (k, r.mask, r.ms)

    def close(self):
        self._stop = True
        self._wake.set()

    @property
    def buffer_bytes(self) -> int:
        return sum(f.nbytes for f in self.flows.values())

    def step(self, frame: np.ndarray):
        t0 = time.perf_counter()
        self.t += 1
        t = self.t
        flow_ms = 0.0
        if self.prev is not None:
            f = self.flow(frame, self.prev)
            flow_ms = f.ms
            self.flows[t] = f.flow
            if self.confidence:  # costs a second flow call per frame
                r = self.flow(self.prev, frame)
                flow_ms += r.ms
                self.conf = fb_confidence(f.flow, r.flow)
            if self.soft is not None:
                self.soft = warp(self.soft, f.flow)
        self.prev = frame

        with self._lock:
            res, self._result = self._result, None
        if res is not None:
            k, mask, ms = res
            m = mask.astype(np.float32)
            for j in range(k + 1, t + 1):  # catch up: k -> k+1 -> ... -> t
                m = warp(m, self.flows[j])
            self.soft, self.stale = m, mask
            self.last_latency_frames, self.last_heavy_ms = t - k, ms
            self._busy_k = None
        if self._busy_k is None:  # worker free: hand it the current frame
            with self._lock:
                self._job = (t, frame.copy())
            self._busy_k = t
            self._wake.set()
        for j in [
            j for j in self.flows if j <= self._busy_k
        ]:  # flows before the in-flight key are dead
            del self.flows[j]

        out = None if self.soft is None else self.soft > 0.5
        info = StepInfo((time.perf_counter() - t0) * 1e3, res is not None, {"flow": flow_ms})
        return out, self.stale, info
