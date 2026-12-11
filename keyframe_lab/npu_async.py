"""Keyframe model on an accelerator (NPU / iGPU), running in parallel with DIS warping on the CPU.

Same output as `lean.LeanPipeline` (big model every N frames, chained DIS warp inside the
mask's box in between), but the big model never blocks the CPU loop:

- A reader thread decodes frames ahead of the main loop.
- As soon as keyframe k + N has been read, it is submitted to the accelerator worker, so the
  accelerator works on the next keyframe while the CPU warps frames k+1 .. k+N-1.
- The main loop only waits when it reaches keyframe k + N and the result isn't back yet.

Steady state cost per frame is max(accel_ms / N, cheap_ms) instead of accel_ms / N +
cheap_ms. Every output mask is bit-identical to the serial pipeline with the same big-model
masks, so accuracy can be scored from cached masks (scripts/run_lean.py). The price is
latency: a frame's mask is ready about N frames + one big-model call after it arrives,
which is fine for offline video and too much for live camera use (see `causal` below).

causal=True is the live-camera variant: no look-ahead. Keyframe t is submitted when it
arrives, frames keep being warped from the old mask meanwhile, and when the result comes back
(d frames later) it is carried forward to the current frame through the d frames' flows
inside its own box, then the chain continues from it (Stage 3's catch-up, on the lean path).
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .lean import CropFlow, LeanChained


class AsyncKeyframePipeline:
    def __init__(
        self,
        heavy,
        n: int = 3,
        preset: str = "ultrafast",
        scale: float = 1.0,
        roi: bool = True,
        causal: bool = False,
    ):
        self.heavy, self.n, self.causal = heavy, n, causal
        self.cfg = LeanChained(n, preset, scale, roi)
        self.flow = CropFlow(preset, scale)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="accel")
        self.accel_ms: list[float] = []
        self.wait_ms: list[float] = []

    def _heavy(self, frame):
        t0 = time.perf_counter()
        m = self.heavy(frame).mask.astype(np.float32)
        self.accel_ms.append((time.perf_counter() - t0) * 1e3)
        return m

    def _warp(self, soft, g, prev_g):
        return self.cfg._step(soft, g, prev_g, self.flow)[0]

    def run(self, frames):
        """frames: iterable of BGR frames. Yields (mask, info) per frame, in order."""
        return self._run_causal(frames) if self.causal else self._run_lookahead(frames)

    # ------------------------------------------------------------ offline: look-ahead
    def _run_lookahead(self, frames):
        n = self.n
        q: queue.Queue = queue.Queue(maxsize=2 * n + 2)
        done = object()
        stop = threading.Event()

        class _Failed:  # carries an exception from the reader thread to the main loop
            def __init__(self, exc):
                self.exc = exc

        def put(item):  # gives up once the consumer is gone, so the thread can't block forever
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        def reader():
            try:
                for f in frames:
                    if not put(f):
                        return
            except BaseException as e:  # noqa: BLE001 - re-raised in the main loop
                put(_Failed(e))
                return
            put(done)

        threading.Thread(target=reader, daemon=True).start()
        buf: deque = deque()  # (t, frame, future|None) read but not yet emitted
        futs = {}
        t_read = 0
        eof = False

        def fill(upto):
            nonlocal t_read, eof
            while not eof and t_read <= upto:
                f = q.get()
                if f is done:
                    eof = True
                    break
                if isinstance(f, _Failed):
                    raise RuntimeError("frame reader failed") from f.exc
                fut = self.pool.submit(self._heavy, f) if t_read % n == 0 else None
                if fut is not None:
                    futs[t_read] = fut
                buf.append((t_read, f))
                t_read += 1

        soft = prev_g = None
        t = 0
        try:
            while True:
                fill(t + n)  # keep the next keyframe in flight while frames t .. t+n-1 are warped
                if not buf:
                    break
                t, frame = buf.popleft()
                t0 = time.perf_counter()
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                key = t % n == 0
                wait = 0.0
                if key:
                    tw = time.perf_counter()
                    soft = futs.pop(t).result()
                    wait = (time.perf_counter() - tw) * 1e3
                    self.wait_ms.append(wait)
                else:
                    soft = self._warp(soft, g, prev_g)
                prev_g = g
                yield (
                    soft > 0.5,
                    {
                        "t": t,
                        "keyframe": key,
                        "ms": (time.perf_counter() - t0) * 1e3,
                        "wait_ms": wait,
                    },
                )
                t += 1
        finally:  # error or early exit: release the reader and drop keyframes nobody will read
            stop.set()
            for fut in futs.values():
                fut.cancel()

    # ------------------------------------------------------------ live: causal catch-up
    def _run_causal(self, frames):
        n = self.n
        soft = prev_g = None
        pending = None  # (t_key, future)
        hist: list = []  # grey frames since the pending keyframe, for catch-up
        k = 0
        for t, frame in enumerate(frames):
            t0 = time.perf_counter()
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            lag = 0
            if t == 0:  # nothing to warp yet: the first frame has to wait
                soft = self.pool.submit(self._heavy, frame).result()
                k = 0
            else:
                if t - k >= n and pending is None:
                    pending = (t, self.pool.submit(self._heavy, frame))
                    hist = [g]
                    k = t
                elif pending is not None:
                    hist.append(g)
                if pending is not None and pending[1].done():
                    m = pending[1].result()
                    lag = t - pending[0]
                    for a, b in zip(hist[:-1], hist[1:]):  # carry the result to frame t
                        m = self._warp(m, b, a)
                    soft, pending, hist = m, None, []
                else:
                    soft = self._warp(soft, g, prev_g)
            prev_g = g
            yield (
                soft > 0.5,
                {
                    "t": t,
                    "keyframe": lag > 0 or t == 0,
                    "lag": lag,
                    "ms": (time.perf_counter() - t0) * 1e3,
                },
            )

    def close(self):
        self.pool.shutdown(wait=True)
