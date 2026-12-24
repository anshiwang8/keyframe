"""Keyframe 2: the same idea as `eff.EffPipeline`, with a better and cheaper step between looks.

A large detector looks at every `every`-th frame. DIS optical flow and an edge-aware filter carry
its mask to the others. What differs from the older pipeline (docs/unseen has the evidence):

- **Edges.** A small network corrects the outline of what is served on carried frames, unless the
  people are too small for it (edge_net.py).
- **Memory.** A detector misses people it saw a moment ago. Somebody a look no longer reports
  is carried on for up to `looks` looks before being given up, and the next look that finds the
  person clears the count. Only whole people count (see `_gone`). This replaces the retry of the
  older pipelines.
- **Cost.** The state is a soft mask inside a box, not a whole frame. Boxes of `compact_area`
  pixels or more are carried at half resolution, with the flow computed at the same grid as
  before (finest level 1 instead of 2), which costs no accuracy we could measure.
- **Leaps.** When the picture around the people changes a lot, a thumbnail search first finds
  how far they moved as a whole, up to 64 pixels, and the flow starts from there.
- **Waiting.** With `background=True` a look never delays its own frame: that frame is served the
  carried mask, the detector then runs on a worker thread, and its result is the starting point
  of the next frame. Only the first frame and cuts wait. Results do not depend on timing: the
  next frame waits for a detector that is still busy.
- **Zoom** (optional). When everybody fits in part of the frame, a look covers only that part
  (zoom.crop_for), except that every `scan`-th look covers the whole frame.
- **Rhythm.** A cut in the video (see `is_cut`) asks for a look at once, and nobody is carried or
  remembered across it. Otherwise the rhythm is fixed. With a `budget`, a look can come earlier: every frame then spends `tick` plus the change of the picture
  around the people (thumbnail.Scene), and a look is due when the sum passes the budget. That
  gained at most .003 over a fixed rhythm with as many calls, and it calls least in crowds, where
  a mask ages fastest. So it is off.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import scratch
from .eff import _unit, guided_filter
from .flow import PRESETS, dis_flow
from .thumbnail import Scene
from .zoom import crop_for

MIN_COMPACT_SIDE = 64  # a thinner box stays at full resolution
SMALLEST = 150  # pixels; smaller leftovers are detector noise, not people


class State:
    """A soft mask that is zero outside a box. `box` = (y0, y1, x0, x1) on the frame divided by
    `scale` (1 or 2), `soft` its values, `missed` None or how many looks each pixel has survived
    without being detected (uint8, same shape)."""

    __slots__ = ("box", "soft", "scale", "missed")

    def __init__(self, box=None, soft=None, scale=1, missed=None):
        self.box, self.soft, self.scale, self.missed = box, soft, scale, missed

    @property
    def empty(self):
        return self.soft is None


def thumbnail(g):
    """Grey image at 1/8 resolution, halved three times. Without an odd last row or column OpenCV
    averages 2 x 2 pixels in one fast pass; dividing by eight directly takes several times longer."""
    for _ in range(3):
        h, w = g.shape[0] // 2, g.shape[1] // 2
        g = cv2.resize(g[: 2 * h, : 2 * w], (w, h), interpolation=cv2.INTER_AREA)
    return g


def grown_box(soft, origin, shape, frac, px):
    """Box around soft > 0.5 (or a bool mask), grown like lean.roi_box, on a frame of `shape`.
    None if empty."""
    inside = soft if soft.dtype == bool else np.greater(soft, 0.5)
    x, y, w, h = cv2.boundingRect(inside.view(np.uint8))
    if not w:
        return None
    y, x = y + origin[0], x + origin[1]
    my, mx = int(frac * h) + px, int(frac * w) + px
    return max(0, y - my), min(shape[0], y + h + my), max(0, x - mx), min(shape[1], x + w + mx)


def window(img, box, scale=1):
    """`img` inside `box`, given in pixels of `img` divided by `scale` (1 or 2), at that
    resolution. A box that sticks out of the image sees its border pixels repeated."""
    h, w = img.shape[:2]
    y0, y1, x0, x1 = (scale * v for v in box)
    part = img[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
    pad = max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w)
    if any(pad):
        part = cv2.copyMakeBorder(part, *pad, cv2.BORDER_REPLICATE)
    if scale == 1:
        return part
    return cv2.resize(part, (box[3] - box[2], box[1] - box[0]), interpolation=cv2.INTER_AREA)


def alike(thumb, before, reach=8):
    """Correlation of two thumbnails at the shift of up to `reach` pixels (64 of the frame) that
    fits best: close to 1 for neighbouring frames, also when the camera moves."""
    h, w = thumb.shape
    m = min(reach, h // 4, w // 4)
    middle = cv2.blur(before, (5, 5))[m : h - m, m : w - m]
    return float(cv2.matchTemplate(cv2.blur(thumb, (5, 5)), middle, cv2.TM_CCOEFF_NORMED).max())


def is_cut(thumb, past):
    """Whether the video was cut right before `thumb`. past: the thumbnails of up to three frames
    before it, the latest first, none from before an earlier cut.

    More than half of the picture must have changed, and it must be clearly less like its
    predecessor than the pictures before were like theirs. Very fast motion and flashes make
    neighbouring pictures unlike each other too, but rarely from one frame to the next."""
    changed = cv2.compare(cv2.absdiff(thumb, past[0]), 15, cv2.CMP_GT)
    if 2 * cv2.countNonZero(changed) <= changed.size:
        return False
    now = alike(thumb, past[0])
    if now >= 0.8:
        return False
    return now < min((alike(a, b) for a, b in zip(past, past[1:])), default=0.75) - 0.2


def leap(state, thumb, previous, gate=12, reach=8, better=0.4):
    """How far the people moved as a whole between two thumbnails: (dx, dy) in frame pixels, a
    multiple of 8, or (0, 0) unless the picture where they were changed by more than `gate` grey
    levels and one displacement up to `reach` thumbnail pixels explains them `better` than
    standing still."""
    q = 8 // state.scale  # thumbnail pixels are 8 frame pixels, or this many of the state's
    top, left = -(-state.box[0] // q), -(-state.box[2] // q)
    dy, dx = top * q + q // 2 - state.box[0], left * q + q // 2 - state.box[2]
    who = np.greater(state.soft[dy::q, dx::q], 0.5)  # at the centers of thumbnail pixels
    who = who[: thumb.shape[0] - top, : thumb.shape[1] - left]
    x, y, w, h = cv2.boundingRect(np.ascontiguousarray(who).view(np.uint8))
    if min(w, h) < 3:
        return 0, 0
    who, y, x = who[y : y + h, x : x + w], y + top, x + left
    was, now = previous[y : y + h, x : x + w], thumb[y : y + h, x : x + w]
    if cv2.mean(cv2.absdiff(was, now))[0] < gate:
        return 0, 0
    y0, x0 = max(0, y - reach), max(0, x - reach)
    around = thumb[y0 : y + h + reach, x0 : x + w + reach]
    cost = cv2.matchTemplate(
        around.astype(np.float32),
        was.astype(np.float32),
        cv2.TM_SQDIFF,
        mask=who.astype(np.float32),
    )
    least, _, at, _ = cv2.minMaxLoc(cost)
    dx, dy = at[0] - (x - x0), at[1] - (y - y0)
    if max(abs(dx), abs(dy)) < 2 or least > better * cost[y - y0, x - x0]:
        return 0, 0
    return 8 * dx, 8 * dy


def moved(state, dx, dy, shape):
    """`state` displaced by whole pixels of its own grid; what leaves the frame is dropped."""
    s = state.scale
    h, w = ((n + s - 1) // s for n in shape)
    y0, x0 = state.box[0] + dy // s, state.box[2] + dx // s
    y1, x1 = y0 + state.soft.shape[0], x0 + state.soft.shape[1]
    box = max(0, y0), min(h, y1), max(0, x0), min(w, x1)
    if box[0] >= box[1] or box[2] >= box[3]:
        return State()
    part = np.s_[box[0] - y0 : box[1] - y0, box[2] - x0 : box[3] - x0]
    missed = None if state.missed is None else state.missed[part]
    return State(box, state.soft[part], s, missed)


class Keyframe2:
    def __init__(
        self,
        heavy,
        edges=None,
        *,
        every=3,
        looks=2,
        background=False,
        compact_area=40_000,
        zoom=False,
        scan=2,
        margin=(0.08, 8),
        snap=1e-3,
        snap_r=4,
        snap_scale=4,
        budget=None,
        tick=6.0,
    ):
        """heavy: callable(frame) -> object with .mask (H, W) bool; with zoom=True also
        heavy.mask(frame, region) -> (H, W) bool. edges: optional edge_net.EdgeNet, applied to
        what is served on carried frames, never to what is carried on. snap_r: radius of the
        edge-aware filter in pixels; a wide one eats into people who are not much wider."""
        if every < 1 or looks < 0 or scan < 1:
            raise ValueError("every and scan start at 1, looks at 0")
        if budget is not None and not (np.isfinite(budget) and budget > 0):
            raise ValueError("budget must be positive, or None for a fixed rhythm")
        if compact_area is not None and compact_area <= 0:
            raise ValueError("compact_area must be positive, or None")
        self.heavy, self.edges = heavy, edges
        self.every, self.budget, self.tick, self.looks = every, budget, tick, looks
        self.background, self.compact_area = background, compact_area
        self.zoom, self.scan = zoom, scan
        h, w = getattr(heavy, "in_hw", None) or (288, 512)
        self.aspect = w / h  # of the detector's input
        self.margin, self.snap, self.snap_r, self.snap_scale = margin, snap, snap_r, snap_scale
        self._dis = cv2.DISOpticalFlow_create(PRESETS["ultrafast"])
        self._finest = self._dis.getFinestScale()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="look") if background else None
        self._grid = None
        self.refiner_providers = getattr(edges, "providers", None)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    # ------------------------------------------------------------------ carrying the mask
    def step(self, state, g, anchor, thumb=None, previous=None):
        """`state` belongs to the frame `anchor`; returns it carried to the frame `g`. thumb,
        previous: thumbnails of the two, to follow leaps."""
        if state.empty:
            return state
        dx, dy = (0, 0) if thumb is None else leap(state, thumb, previous)
        if dx or dy:
            state = moved(state, dx, dy, g.shape)
            if state.empty:
                return state
        return self._flow_step(state, g, anchor, dx, dy)

    def _flow_step(self, state, g, anchor, dx, dy):
        """dx, dy: pixels `state` has already been moved by since `anchor`."""
        frac, px = self.margin
        s, soft, missed, origin = state.scale, state.soft, state.missed, state.box[::2]
        shape = tuple((n + s - 1) // s for n in g.shape)
        box = grown_box(soft, origin, shape, frac, px // s)
        if box is None:
            return State()
        y0, y1, x0, x1 = box
        if (
            s == 1
            and self.compact_area is not None
            and (y1 - y0) * (x1 - x0) >= self.compact_area
            and min(y1 - y0, x1 - x0) >= MIN_COMPACT_SIDE
        ):
            # Halve the old mask on the frame's own half-resolution grid, then start over there.
            by0, by1, bx0, bx1 = state.box
            hy0, hy1, hx0, hx1 = by0 // 2, (by1 + 1) // 2, bx0 // 2, (bx1 + 1) // 2
            pad = (by0 % 2, 2 * hy1 - by1, bx0 % 2, 2 * hx1 - bx1)
            size = (hx1 - hx0, hy1 - hy0)
            if any(pad):
                soft = cv2.copyMakeBorder(soft, *pad, cv2.BORDER_CONSTANT, value=0)
                if missed is not None:
                    missed = cv2.copyMakeBorder(missed, *pad, cv2.BORDER_CONSTANT, value=0)
            soft = cv2.resize(soft, size, interpolation=cv2.INTER_AREA)
            if missed is not None:
                missed = cv2.resize(missed, size, interpolation=cv2.INTER_NEAREST)
            half = State((hy0, hy1, hx0, hx1), soft, 2, missed)
            return self._flow_step(half, g, anchor, dx, dy)
        cur = window(g, box, s)
        old = window(anchor, (y0 - dy // s, y1 - dy // s, x0 - dx // s, x1 - dx // s), s)
        f = dis_flow(self._dis, max(0, self._finest - (s > 1)), cur, old)
        at = cv2.add(self._pixels(shape)[y0:y1, x0:x1], f, scratch.take(f.shape))
        cv2.subtract(at, (origin[1], origin[0], 0, 0), at)  # -> pixels of the old box
        out = cv2.remap(
            soft,
            at,
            None,
            cv2.INTER_LINEAR,
            scratch.take(cur.shape),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if missed is not None:
            missed = cv2.remap(
                missed, at, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
        out = self._snapped(cur, out, s)
        return State(box, out, s, missed)

    def _pixels(self, shape):
        """(x, y) of every pixel of a frame of `shape`; one array serves both resolutions."""
        if self._grid is None or self._grid.shape[0] < shape[0] or self._grid.shape[1] < shape[1]:
            h, w = shape
            self._grid = np.dstack(
                np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            )
        return self._grid

    def _snapped(self, grey, soft, s=1):
        r, scale = max(1, self.snap_r // s), max(1, self.snap_scale // s)
        return guided_filter(_unit(grey), soft, r, self.snap, scale)

    # ------------------------------------------------------------------ what is served
    @staticmethod
    def whole(state, shape):
        """The state as a full-frame float32 mask at its own resolution."""
        out = scratch.zeros(tuple((n + state.scale - 1) // state.scale for n in shape))
        if not state.empty:
            y0, y1, x0, x1 = state.box
            out[y0:y1, x0:x1] = state.soft
        return out

    @staticmethod
    def painted(state, shape, limits=None):
        """The state as a full-frame bool mask. limits: EdgeNet.threshold's map over the box, or
        None for one half everywhere."""
        out = np.zeros(shape, bool)
        if state.empty:
            return out
        y0, y1, x0, x1 = (state.scale * v for v in state.box)
        soft, size = state.soft, (x1 - x0, y1 - y0)
        if state.scale > 1:
            big = scratch.take(size[::-1])
            soft = cv2.resize(soft, size, big, interpolation=cv2.INTER_LINEAR)
        part = out[y0:y1, x0:x1]  # smaller than the box on a frame with an odd side
        limit = 0.5
        if limits is not None:
            big = scratch.take(size[::-1])
            limit = cv2.resize(limits, size, big, interpolation=cv2.INTER_LINEAR)
            limit = limit[: part.shape[0], : part.shape[1]]
        np.greater(soft[: part.shape[0], : part.shape[1]], limit, out=part)
        return out

    def served(self, frame, state, fresh=False):
        if self.edges is None or state.empty or fresh:
            return self.painted(state, frame.shape[:2])
        y0, y1, x0, x1 = (state.scale * v for v in state.box)
        limits = self.edges.threshold(frame[y0:y1, x0:x1], state.soft)
        return self.painted(state, frame.shape[:2], limits)

    # ------------------------------------------------------------------ looking
    def _timed_look(self, *args):
        t0 = time.perf_counter()
        return (*self._look(*args), (time.perf_counter() - t0) * 1e3)

    def _look(self, frame, g, thumb, state, anchor, whole_frame):
        """One detector call on `frame`, merged with what is being carried.

        state: the carried mask, or None to start afresh. It belongs to `frame` itself when
        `anchor` is None, else to the previous frame with grey image `anchor`; it is then
        only brought up to date if the detector seems to have missed somebody.
        Returns (new state, scene for a `budget` or None, region or None)."""
        shape, region = g.shape, None
        before = None
        if state is not None and not state.empty:
            before = self.painted(state, shape)
            if self.zoom and not whole_frame:
                region = crop_for(before, shape, self.aspect)
        raw = self.heavy(frame).mask if region is None else self.heavy.mask(frame, region)
        if region is not None and not raw.any():
            region, raw = None, self.heavy(frame).mask  # nobody there: look everywhere
        new = self._detected(raw, g)
        if before is not None and self.looks:
            new = self._remember(new, raw, before, state, g, anchor)
        if self.budget is None:
            return new, None, region
        mask = self.painted(new, shape)  # sampled at the centers of the thumbnail's pixels
        small = mask[4::8, 4::8][: thumb.shape[0], : thumb.shape[1]].astype(np.uint8)
        return new, Scene(thumb, small), region

    def _detected(self, raw, g):
        box = grown_box(raw, (0, 0), g.shape, *self.margin)
        if box is None:
            return State()
        y0, y1, x0, x1 = box
        return State(box, self._snapped(g[y0:y1, x0:x1], raw[y0:y1, x0:x1].astype(np.float32)))

    @staticmethod
    def _gone(before, raw, reach):
        """The connected people of `before` that the detection `raw` no longer shows: at least
        half of each lies further than `reach` pixels from every detection. The rest of somebody
        who was found again is a mask that lagged behind, not a person.
        Returns (half-resolution labels, which labels are gone), or None."""
        a = before[::2, ::2].astype(np.uint8)
        near = cv2.dilate(raw[::2, ::2].astype(np.uint8), np.ones((reach + 1, reach + 1), np.uint8))
        left = cv2.subtract(a, near)
        if 4 * cv2.countNonZero(left) < SMALLEST:
            return None
        n, labels, stats, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
        area = stats[:, cv2.CC_STAT_AREA]
        gone = 2 * np.bincount(labels[left > 0], minlength=n) >= area
        gone &= 4 * area >= max(SMALLEST, 0.2 * area[1:].sum())  # 5% of everybody
        gone[0] = False
        return (labels, gone) if gone.any() else None

    def _remember(self, new, raw, before, state, g, anchor):
        """Add the people of `state` that the detection `raw` does not show."""
        if anchor is not None:  # one frame behind: allow for its motion, then look properly
            if self._gone(before, raw, 12) is None:
                return new
            state = self.step(state, g, anchor)
            before = self.painted(state, g.shape)
        found = self._gone(before, raw, 4)
        if found is None:
            return new
        labels, gone = found
        missed = np.zeros(g.shape, np.uint8)
        if state.missed is not None:
            y0, y1, x0, x1 = (state.scale * v for v in state.box)
            part = missed[y0:y1, x0:x1]
            big = cv2.resize(state.missed, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            part[:] = big[: part.shape[0], : part.shape[1]]
        count = np.zeros(len(gone), np.uint8)  # looks without a detection, including this one
        for i in np.flatnonzero(gone):
            times = 1 + int(np.median(missed[::2, ::2][labels == i]))
            count[i] = times if times <= self.looks else 0
        if not count.any():
            return new
        marks = cv2.resize(count[labels], (0, 0), fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        marks = marks[: g.shape[0], : g.shape[1]] * before
        soft = self.whole(new, g.shape)
        soft[marks > 0] = 1.0
        y0, y1, x0, x1 = grown_box(soft, (0, 0), g.shape, *self.margin)
        return State((y0, y1, x0, x1), soft[y0:y1, x0:x1].copy(), 1, marks[y0:y1, x0:x1].copy())

    # ------------------------------------------------------------------ the loop
    def _due(self, scene, thumb, previous, age):
        """Whether to look now although the video was not cut."""
        if self.budget is None:
            return age >= self.every
        x = scene.features(thumb, previous, age)
        if age >= self.every:
            return True
        if not x[1]:  # nobody in the picture
            return age >= 3
        return age >= 2 and self.tick * age + x[11] > self.budget

    def run(self, frames):
        """Yield (mask, info) per frame. info: ms (work on the calling thread), keyframe (a look
        was started for this frame), deferred (it runs in the background), cut, compact, zoomed
        (region of the look that produced the current state, or None), remembered (somebody is
        shown from memory), lag (frames since the background look whose result arrived here,
        else 0), look_ms (what that look took on its thread), wait_ms (spent waiting for it)."""
        state = scene = anchor = previous = pending = region = None
        last = since_whole = 0
        past = []  # thumbnails of the last three frames since a cut, the latest first
        try:
            for t, frame in enumerate(frames):
                t0 = time.perf_counter()
                if min(frame.shape[:2]) < 16:
                    raise ValueError("frames need at least 16 rows and columns")
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                thumb = thumbnail(g)
                lag, wait, look = 0, 0.0, 0.0
                if pending is not None:
                    state, scene, region, look = pending.result()
                    pending, lag, wait = None, t - last, (time.perf_counter() - t0) * 1e3
                    since_whole = since_whole + 1 if region is not None else 0
                age = t - last
                cut = state is not None and is_cut(thumb, past)
                fire = state is None or cut or self._due(scene, thumb, previous, age)
                block = fire and (state is None or cut or not self.background)
                everywhere = since_whole >= self.scan - 1
                if block:
                    old = None if cut else state
                    state, scene, region = self._look(frame, g, thumb, old, anchor, everywhere)
                    since_whole = since_whole + 1 if region is not None else 0
                else:
                    state = self.step(state, g, anchor, thumb, previous)
                out = self.served(frame, state, fresh=block)
                if fire:
                    last = t
                info = {
                    "keyframe": bool(fire),
                    "deferred": bool(fire and not block),
                    "retry": False,
                    "cut": cut,
                    "compact": state.scale == 2,
                    "zoomed": region,
                    "remembered": state.missed is not None,
                    "lag": lag,
                    "look_ms": look,
                    "wait_ms": wait,
                }
                if fire and not block:  # the output is ready; the caller may reuse `frame`
                    pending = self._pool.submit(
                        self._timed_look, scratch.copy(frame), g, thumb, state, None, everywhere
                    )
                anchor, previous, past = g, thumb, [thumb, *([] if cut else past[:2])]
                info["ms"] = (time.perf_counter() - t0) * 1e3
                yield out, info
        finally:  # the last look still ran: let its errors surface before the next clip
            if pending is not None:
                pending.result()
