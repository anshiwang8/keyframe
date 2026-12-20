"""Keyframe refresh with a pre-warp policy and optional non-blocking detector calls.

Same chain as `eff.EffPipeline` (DIS warp in the mask box, guided-filter snap, refiner on
in-between frames, one retry when a detection loses the mask). Two differences:

- **When to call.** A policy (`thumbnail.ThumbnailPolicy`) decides *before* any warp,
  from 1/8-resolution grey frames and the last detection only, so a static scene costs one
  resize per frame. `cfg.n` stays the longest gap. Contract, per clip: `reset()`;
  `observe(g)` once per frame in order, returning a uint8 thumbnail; `start(thumb, raw)`
  per adopted detection (raw float32, full-res, before snapping); `advance(key, thumbs)`
  to replay the frames a late detection missed; `decide(thumb, age)` -> (fire, motion) on
  frames where no call is due or pending, age = t - frame of the last call.
- **Not waiting for the detector** (`deferred=True`). The call runs on one worker thread
  (detector and the snap of its mask) for the current frame, which is served the old chain
  warped to it. The next frame adopts the result first. With `adopt_ms`, that frame waits
  at most `adopt_ms` from its processing start; if the result is not back it is served the
  old chain too, and the result is adopted on the following frame, carried through the
  missed frame by one extra warp step (the policy replays its features). No call is made
  while one is pending. Calls stay synchronous for the first frame, retries, a lost chain,
  and `motion >= urgent`. With `defer_above_ms`, a call is deferred only while the recent
  detector-plus-snap time says a synchronous one would not fit: in Best performance power
  mode one YOLO11m call takes ~23 ms and keyframes stay synchronous (fresh); on a slower
  NPU state (~35 ms, more than a 30 fps frame) calls move to the worker.

`keys.observe` records a deferred call at its submission frame, so cadence and retries
follow the same rules as the synchronous pipeline. With a policy that never fires and
`deferred=False`, outputs are bit-identical to `EffPipeline`; with `adopt_ms=None` they
match `scripts/deadline_train.simulate` exactly (tests/test_deadline.py,
scripts/deadline_parity.py). `rescue=True` warps with `motion_rescue.rescue_step`.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_for

import cv2
import numpy as np

from .eff import Dis, _Keyframes


class RefreshPipeline:
    def __init__(
        self,
        heavy,
        cfg,
        refiner,
        policy,
        *,
        deferred=False,
        rescue=False,
        urgent=None,
        adopt_ms=None,
        defer_above_ms=None,
    ):
        """heavy: callable(frame) -> object with .mask. cfg: EffChained with the Keyframe
        setup (n = longest gap; no trigger, gate or ego). refiner: optional callable(frame,
        soft) -> soft for in-between frames. rescue: warp with motion_rescue.rescue_step.
        urgent: policy motion at or above which a fire is synchronous. adopt_ms: longest wait
        for a deferred result on the next frame (None: wait as long as it takes).
        defer_above_ms: defer a call only while a synchronous one is expected to cost more
        than this, from a running mean of detector-plus-snap times (detect_ms) that persists
        across clips; otherwise call synchronously. None: always defer (if deferred)."""
        if cfg.trigger is not None or cfg.gate is not None or cfg.ego is not None:
            raise ValueError("the policy replaces cfg.trigger; gate and ego are unsupported")
        if adopt_ms is not None and not deferred:
            raise ValueError("adopt_ms needs deferred=True")
        if defer_above_ms is not None and not deferred:
            raise ValueError("defer_above_ms needs deferred=True")
        self.heavy, self.cfg, self.refiner, self.policy = heavy, cfg, refiner, policy
        self.deferred, self.urgent, self.adopt_ms = deferred, urgent, adopt_ms
        self.defer_above_ms = defer_above_ms
        self.detect_ema = None  # running mean of detect_ms, kept across clips
        self._warp = cfg._step
        if rescue:
            from .motion_rescue import FAST, rescue_step

            self._warp = lambda soft, g, anchor: rescue_step(cfg, soft, g, anchor, FAST)
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="detector") if deferred else None
        self._det_lock = threading.Lock()  # one detector session: never overlap calls
        ort = getattr(refiner, "_ort", None)
        self.refiner_providers = ort.get_providers() if ort is not None else None

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _timed(self, ms, weight=0.25):
        self.detect_ema = (
            ms if self.detect_ema is None else (1 - weight) * self.detect_ema + weight * ms
        )

    def _detect(self, frame, g):
        """Detector call plus the edge snap of its mask on frame g (pure functions, so a
        deferred call does both on the worker). Returns (raw, snapped start, ms)."""
        t0 = time.perf_counter()
        with self._det_lock:
            raw = self.heavy(frame).mask.astype(np.float32)
        soft = self.cfg._snap_full(raw, g) if self.cfg.snap_key else raw
        return raw, soft, (time.perf_counter() - t0) * 1e3

    def run(self, frames):
        """Yield (mask, info) per frame. info: ms (main-thread time for this frame),
        keyframe (a call was made or submitted for this frame), retry, deferred (the call
        went to the worker), scheduler_ms, motion (policy value, NaN if not consulted),
        wait_ms (blocked on a deferred result), detect_ms (worker time of the result adopted
        here, or of this frame's synchronous call), lag (frames between a call and the frame
        its result was adopted on; 0 if none was adopted)."""
        cfg, policy = self.cfg, self.policy
        cfg.flow = Dis(cfg.preset, cfg.scale, cfg.vr, cfg.ocl)
        policy.reset()
        keys = _Keyframes(cfg.n, cfg.retry_empty)
        soft = anchor = None
        pending = None  # [t, future, grey, thumbnail, chain before the call, missed frames]
        try:
            for t, frame in enumerate(frames):
                t0 = time.perf_counter()
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                wait_ms = detect_ms = 0.0
                lag = 0
                if pending is not None:
                    ts, fut, gs, thumb_s, previous, missed = pending
                    w0 = time.perf_counter()
                    if self.adopt_ms is not None and not missed:  # bounded wait, first frame
                        left = self.adopt_ms - (w0 - t0) * 1e3
                        wait_for([fut], timeout=max(left, 0.0) / 1e3)
                    if fut.done() or self.adopt_ms is None or missed:
                        raw, start, detect_ms = fut.result()
                        self._timed(detect_ms)
                        keys.observe(ts, previous, start)
                        policy.start(thumb_s, raw)
                        soft, anchor = start, gs
                        for gm, _ in missed:  # carry it through frames served meanwhile
                            soft = self._warp(soft, gm, anchor)[0]
                            anchor = gm
                        policy.advance(thumb_s, [th for _, th in missed])
                        pending, lag = None, t - ts
                    wait_ms = (time.perf_counter() - w0) * 1e3
                thumb = policy.observe(g)
                retry = bool(keys.retry)
                fire = pending is None and (t >= keys.due or retry)
                scheduler_ms, motion = 0.0, float("nan")
                if pending is None and not fire:
                    s0 = time.perf_counter()
                    fire, motion = policy.decide(thumb, t - keys.last)
                    scheduler_ms = (time.perf_counter() - s0) * 1e3
                lost = soft is None or not (soft > 0.5).any()
                urgent = self.urgent is not None and motion >= self.urgent
                slow = self.defer_above_ms is None or (
                    self.detect_ema is not None and self.detect_ema > self.defer_above_ms
                )
                late = bool(fire and self.deferred and slow and not (retry or lost or urgent))
                if fire and not late:
                    previous = soft
                    raw, soft, detect_ms = self._detect(frame, g)
                    self._timed(detect_ms)
                    keys.observe(t, previous, soft)
                    policy.start(thumb, raw)
                    anchor, out = g, soft
                else:
                    if late:
                        fut = self._pool.submit(self._detect, frame.copy(), g)
                        pending = [t, fut, g, thumb, soft, []]
                    elif pending is not None:
                        pending[5].append((g, thumb))
                    soft = self._warp(soft, g, anchor)[0]
                    anchor = g
                    out = self.refiner(frame, soft) if self.refiner is not None else soft
                info = {
                    "ms": (time.perf_counter() - t0) * 1e3,
                    "keyframe": bool(fire),
                    "retry": retry and bool(fire),
                    "deferred": late,
                    "scheduler_ms": scheduler_ms,
                    "motion": motion,
                    "wait_ms": wait_ms,
                    "detect_ms": detect_ms,
                    "lag": lag,
                }
                yield out > 0.5, info
        finally:  # an unadopted last call still ran: surface its errors before the next clip
            if pending is not None:
                pending[1].result()
