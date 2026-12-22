"""Efficiency sweep (Stage 7): every cheap-path idea for the keyframe pipeline in one strategy.

`EffChained` is `lean.LeanChained` (big model every N frames, chained DIS warp inside the mask's
box in between) with each idea as a switch, so every variant runs through the same code and is
timed the same way. Nothing here uses the small model.

Flow quality
- `vr`: force DIS variational refinement on (iterations) or off (0); None keeps the preset's.
- `fb`: forward-backward consistency. A second DIS call (prev -> cur) gives a per-pixel
  confidence; low-confidence flow is replaced by a confidence-weighted blur of its neighbours
  before warping, so occlusion edges stop smearing the mask.
- `snap`: guided filter (He et al. 2010) on the warped soft mask with the grey frame as guide,
  pulling the mask edge back onto image edges. Box filters only, ~1 ms in the box.

Cheaper in-between frames
- `gate`: motion gate. Keep an anchor frame (the last one flow was computed against); if the
  mean abs grey difference between the current frame and the anchor inside the box (at 1/4
  res) is below `gate`, reuse the mask and skip flow entirely. Slow drift still accumulates
  against the anchor, so it is caught once it adds up.
- `scale` < 1: DIS on a downscaled crop (existing lever). `ocl`: DIS through OpenCL (iGPU).

Adaptive keyframe spacing (`trigger`, `tau`, `n` = max gap, `min_gap`)
- "fb": mean flow inconsistency (1 - confidence) in the mask's edge band (needs `fb`).
- "resid": photometric residual in the edge band (Stage 5's drift check).
- "motion": accumulated mean |flow| inside the mask since the keyframe, in pixels.
- "area": relative change in mask area since the keyframe.

Recovery (`retry_empty`): if a scheduled keyframe loses a nonempty mask, check the next
frame once. Keep the original schedule and respect the empty result on the missed frame.

Drone ego-motion (`ego`): pre-warp the previous frame with a rotation homography before DIS, so
flow only has to explain the subject's own motion.
- "gyro": the homography comes from `oracle.homs[t]` (noisy gyro, see scripts/ego.py).
- "klt": KLT corners outside the person's box + RANSAC homography, from the frames alone.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .flow import PRESETS
from .lean import roi_box

_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


_UNIT = np.arange(256, dtype=np.float32) / 255


def _unit(gray):
    """uint8 -> float32 in [0, 1]: identical to astype(np.float32) / 255 in one pass."""
    return cv2.LUT(gray, _UNIT)


def guided_filter(
    guide: np.ndarray, p: np.ndarray, r: int = 4, eps: float = 1e-3, s: int = 1
) -> np.ndarray:
    """Grey guided filter. guide in [0, 1] float32, p soft mask float32.

    s > 1: the fast guided filter (He & Sun 2015). The coefficients come from 1/s-resolution
    copies with radius r/s and are upsampled before being applied to the full-resolution
    guide. About 3x cheaper at s=2 on a full frame; s=1 is the exact filter."""
    if s > 1:
        return _fast_guided_filter(guide, p, r, eps, s)
    k = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    mi, mp = box(guide), box(p)
    cov = box(guide * p) - mi * mp
    var = box(guide * guide) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return np.clip(box(a) * guide + box(b), 0, 1)


def _fast_guided_filter(guide, p, r, eps, s):
    h, w = guide.shape
    small = (max(1, w // s), max(1, h // s))
    gs = cv2.resize(guide, small, interpolation=cv2.INTER_AREA)
    ps = cv2.resize(p, small, interpolation=cv2.INTER_AREA)
    k = 2 * max(1, round(r / s)) + 1
    box = lambda x: cv2.boxFilter(x, -1, (k, k), borderType=cv2.BORDER_REFLECT)  # noqa: E731
    mi, mp = box(gs), box(ps)
    a = cv2.divide(
        cv2.subtract(box(cv2.multiply(gs, ps)), cv2.multiply(mi, mp)),
        cv2.add(cv2.subtract(box(cv2.multiply(gs, gs)), cv2.multiply(mi, mi)), eps),
    )
    b = cv2.subtract(mp, cv2.multiply(a, mi))
    up = lambda x: cv2.resize(box(x), (w, h), interpolation=cv2.INTER_LINEAR)  # noqa: E731
    q = cv2.add(cv2.multiply(up(a), guide), up(b))
    return cv2.min(cv2.max(q, 0.0), 1.0)


class Dis:
    """DIS on a crop pair, at `scale`, optional variational refinement override and OpenCL."""

    def __init__(self, preset="ultrafast", scale=1.0, vr=None, ocl=False, half_above=None):
        """half_above: crops of more than this many pixels use half of `scale`."""
        self.scale, self.ocl, self.half_above = scale, ocl, half_above
        self._dis = cv2.DISOpticalFlow_create(PRESETS[preset])
        self._finest_scale = self._dis.getFinestScale()
        if vr is not None:
            self._dis.setVariationalRefinementIterations(int(vr))

    def __call__(self, dst, src):
        h, w = dst.shape
        s = self.scale
        if self.half_above is not None and h * w > self.half_above:
            s /= 2
        if s != 1:
            sw, sh = max(16, int(round(w * s))), max(16, int(round(h * s)))
            dst = cv2.resize(dst, (sw, sh), interpolation=cv2.INTER_AREA)
            src = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = w, h
        # OpenCV can lower this setting for a small input and retain it on later calls.
        self._dis.setFinestScale(self._finest_scale)
        if self.ocl:
            f = self._dis.calc(
                cv2.UMat(np.ascontiguousarray(dst)), cv2.UMat(np.ascontiguousarray(src)), None
            ).get()
        else:
            f = self._dis.calc(np.ascontiguousarray(dst), np.ascontiguousarray(src), None)
        if s != 1:
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
            f[..., 0] *= w / sw
            f[..., 1] *= h / sh
        return f


def _apply_h(H, x, y):
    d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    return (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / d, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / d


def klt_homography(prev_g, g, exclude=None, max_pts=200):
    """Homography mapping prev -> cur from KLT tracks outside `exclude` (y0, y1, x0, x1)."""
    m = np.full(prev_g.shape, 255, np.uint8)
    if exclude is not None:
        y0, y1, x0, x1 = exclude
        m[y0:y1, x0:x1] = 0
    p0 = cv2.goodFeaturesToTrack(prev_g, max_pts, 0.01, 12, mask=m, blockSize=7)
    if p0 is None or len(p0) < 8:
        return np.eye(3)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, g, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 8:
        return np.eye(3)
    H, _ = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 3.0)
    if H is None:
        return np.eye(3)
    h, w = prev_g.shape  # reject degenerate fits: no corner may move more than a third of the frame
    xs, ys = _apply_h(H, np.array([0, w, 0, w], float), np.array([0, 0, h, h], float))
    if (
        not np.all(np.isfinite(xs))
        or np.abs(xs - [0, w, 0, w]).max() > w / 3
        or np.abs(ys - [0, 0, h, h]).max() > h / 3
    ):
        return np.eye(3)
    return H


@dataclass
class _Keyframes:
    """Shared schedule for cached and live inference. Retries never move the next regular call."""

    n: int
    retry_empty: bool
    due: int = 0
    last: int = 0
    retry: bool = False

    def observe(self, t, previous, current):
        """Record a detector call, including early triggers. Return whether it was a retry."""
        retry = self.retry
        self.last = t
        if not retry:
            self.due = t + self.n
        self.retry = (
            self.retry_empty
            and not retry
            and self.n > 1
            and previous is not None
            and not (current > 0.5).any()
            and bool((previous > 0.5).any())
        )
        return retry


@dataclass
class EffChained:
    n: int = 2
    preset: str = "ultrafast"
    scale: float = 1.0
    roi: bool = True
    vr: int | None = None
    fb: bool = False
    snap: float | None = None
    snap_r: int = 4
    snap_key: bool = False  # also snap the keyframe model's own mask (upsampled from 288x512)
    gate: float | None = None
    ocl: bool = False
    trigger: str | None = None
    tau: float = 0.0
    min_gap: int = 1
    # trigger="learned": a schedule.TreeEnsemble (.npz) scoring schedule.ChainFeatures after
    # each warp; the detector fires when the score > tau (n is then the longest gap).
    trigger_model: str | None = None
    ego: str | None = None
    refiner: object = None  # RefinerLite on the output (the chain itself stays unrefined)
    refiner_tag: str = ""
    refiner_path: str | None = (
        None  # load a RefinerLite (ONNX Runtime, CPU) by path, e.g. for render_video specs
    )
    label: str = ""
    name: str = "eff"
    retry_empty: bool = False
    snap_scale: int = 1  # >1: fast guided filter at 1/snap_scale resolution (guided_filter s)
    half_above: int | None = None  # half-resolution flow for crops of more pixels than this
    # trace=True keeps the last warp step's intermediates in `last_step` (box, flow, pre-snap
    # crop, ...) for keyframe-scheduling features (schedule.py). It never changes outputs.
    trace: bool = field(default=False, repr=False)
    last_step: dict | None = field(default=None, repr=False)
    margin: tuple = (0.15, 16)  # border around the mask box: share of its sides + pixels
    _grid: tuple = field(default=None, repr=False)
    _grid2: np.ndarray = field(default=None, repr=False)
    _tmodel: object = field(default=None, repr=False)

    def _learned(self, shape):
        """(ChainFeatures, TreeEnsemble) for trigger="learned". Switches the warp trace on.
        The tables the model was trained on had no motion gate and no ego pre-warp."""
        if self.gate is not None or self.ego is not None:
            raise ValueError('trigger="learned" does not support the motion gate or ego')
        if not self.trigger_model:
            raise ValueError('trigger="learned" needs trigger_model')
        from .schedule import ChainFeatures, TreeEnsemble  # schedule imports this module

        if self._tmodel is None:
            self._tmodel = TreeEnsemble.load(self.trigger_model)
        self.trace = True
        return ChainFeatures(shape), self._tmodel

    def make_flow(self):
        return Dis(self.preset, self.scale, self.vr, self.ocl, self.half_above)

    @property
    def params(self):
        return {"N": self.n, "label": self.label or self.auto_label()}

    def auto_label(self):
        s = f"{self.preset}@{self.scale:g}" + ("+roi" if self.roi else "")
        for k in ("vr", "snap", "gate", "ego"):
            v = getattr(self, k)
            if v is not None:
                s += f" {k}={v}"
        if self.snap is not None and self.snap_r != 4:
            s += f" r={self.snap_r}"
        if self.snap is not None and self.snap_scale != 1:
            s += f" fast/{self.snap_scale}"
        if self.half_above is not None:
            s += f" half>{self.half_above}"
        if self.snap_key:
            s += " snapkey"
        if self.fb:
            s += " fb"
        if self.ocl:
            s += " ocl"
        if self.refiner is not None:
            s += f" refiner={self.refiner_tag}"
        if self.trigger:
            s += f" trig={self.trigger}>{self.tau:g}"
        if self.retry_empty:
            s += " retry_empty"
        return s + f" N={self.n}"

    def _grids(self, h, w):
        if self._grid is None or self._grid[0].shape != (h, w):
            self._grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._grid2 = np.dstack(self._grid)
        return self._grid

    # ------------------------------------------------------------------ one warp step
    def _step(self, soft, g, anchor_g, H=None):
        """Warp `soft` (on the anchor frame) to the current frame `g`. H: homography mapping
        anchor -> current pixel coords (ego pre-warp), or None. Returns (soft, stats)."""
        h, w = g.shape
        st = {"fb_err": np.nan, "resid": np.nan, "motion": 0.0}
        self.last_step = None
        if self.roi:
            box = roi_box(soft > 0.5, *self.margin)
            if box is None:
                return np.zeros_like(soft), st
            if H is not None:  # the box lives on the anchor: move its corners to the current frame
                y0, y1, x0, x1 = box
                xs, ys = _apply_h(
                    H, np.array([x0, x1, x0, x1], float), np.array([y0, y0, y1, y1], float)
                )
                y0, y1 = max(0, int(ys.min())), min(h, int(np.ceil(ys.max())))
                x0, x1 = max(0, int(xs.min())), min(w, int(np.ceil(xs.max())))
                if (
                    y1 - y0 < 32 or x1 - x0 < 32
                ):  # DIS needs a few patches; also guards bad homographies
                    return np.zeros_like(soft), st
                box = (y0, y1, x0, x1)
        else:
            box = (0, h, 0, w)
        y0, y1, x0, x1 = box
        gx, gy = self._grids(h, w)
        cx, cy = gx[y0:y1, x0:x1], gy[y0:y1, x0:x1]
        cur = g[y0:y1, x0:x1]
        if H is not None:  # anchor frame resampled into current coords, inside the box
            Hi = np.linalg.inv(H)
            ax, ay = _apply_h(Hi, cx, cy)
            ax, ay = ax.astype(np.float32), ay.astype(np.float32)
            src = cv2.remap(anchor_g, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            src = anchor_g[y0:y1, x0:x1]
        f = self.flow(cur, src)
        if self.fb:
            fwd = self.flow(src, cur)
            back = cv2.remap(
                fwd,
                cx - x0 + f[..., 0],
                cy - y0 + f[..., 1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            r2 = ((f + back) ** 2).sum(-1)
            tol = 0.01 * ((f**2).sum(-1) + (back**2).sum(-1)) + 0.5
            c = np.exp(-r2 / tol).astype(np.float32)
            k = (15, 15)
            den = cv2.blur(c, k) + 1e-3
            fs = np.dstack([cv2.blur(c * f[..., 0], k) / den, cv2.blur(c * f[..., 1], k) / den])
            f = c[..., None] * f + (1 - c[..., None]) * fs
        if H is None:  # one interleaved map: same sums, no strided copies
            at, mx, my = cv2.add(self._grid2[y0:y1, x0:x1], f), None, None
        else:
            mx, my = _apply_h(Hi, cx + f[..., 0], cy + f[..., 1])
            at, my = mx.astype(np.float32), my.astype(np.float32)
            mx = at
        crop = cv2.remap(
            soft, at, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        if mx is None and (self.trace or self.trigger == "resid"):
            mx, my = at[..., 0], at[..., 1]
        pre = crop
        if self.snap is not None:
            crop = guided_filter(_unit(cur), crop, self.snap_r, self.snap, self.snap_scale)
        if self.trace:
            self.last_step = {
                "box": box,
                "flow": f,
                "pre": pre,
                "post": crop,
                "mx": mx,
                "my": my,
                "cur": cur,
                "homography": H,
            }
        m = crop > 0.5
        if self.trigger in ("fb", "resid"):
            mu = m.astype(np.uint8)
            band = cv2.dilate(mu, _K5, iterations=2) > cv2.erode(mu, _K5, iterations=2)
            if band.any():
                if self.trigger == "fb":
                    st["fb_err"] = float(1 - c[band].mean())
                else:
                    pw = cv2.remap(
                        anchor_g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                    )
                    st["resid"] = float(np.abs(pw.astype(np.int16) - cur)[band].mean())
        if self.trigger == "motion" and m.any():
            st["motion"] = float(np.hypot(f[..., 0], f[..., 1])[m].mean())
        out = np.zeros(soft.shape, soft.dtype)
        out[y0:y1, x0:x1] = crop
        return out, st

    def _snap_full(self, soft, g):
        box = roi_box(soft > 0.5, *self.margin)
        if box is None:
            return soft
        y0, y1, x0, x1 = box
        out = np.zeros(soft.shape, soft.dtype)
        out[y0:y1, x0:x1] = guided_filter(
            _unit(g[y0:y1, x0:x1]),
            soft[y0:y1, x0:x1],
            self.snap_r,
            self.snap,
            self.snap_scale,
        )
        return out

    def _moved(self, soft, g, anchor_g):
        box = roi_box(soft > 0.5, *self.margin)
        if box is None:
            return 0.0
        y0, y1, x0, x1 = box
        a = g[y0:y1:4, x0:x1:4]
        b = anchor_g[y0:y1:4, x0:x1:4]
        return float(cv2.absdiff(a, b).mean())

    # ------------------------------------------------------------------ strategy loop
    def run(self, oracle):
        self.flow = self.make_flow()
        if self.refiner_path and self.refiner is None:
            from .refiner_lite import RefinerLite

            self.refiner = RefinerLite.load(self.refiner_path, onnx=True)
            self.refiner_tag = self.refiner_tag or self.refiner_path
        homs = getattr(oracle, "homs", None)
        soft = anchor_g = prev_g = None
        H_acc = np.eye(3)  # anchor -> previous frame
        keys = _Keyframes(self.n, self.retry_empty)
        motion_acc = 0.0
        area0 = 1.0
        learned = self.trigger == "learned"
        fx = tm = None
        for t in range(oracle.num_frames):
            frame = oracle.frame(t)
            t0 = time.perf_counter()
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if learned and fx is None:
                fx, tm = self._learned(g.shape)
            fire = t >= keys.due or keys.retry
            retry = False
            flowed = False
            sig = np.nan
            refined = None  # the refiner's output, when computed before the decision
            if not fire:
                prev_anchor = anchor_g
                H = None
                if self.ego == "gyro":
                    H = homs[t] @ H_acc
                elif self.ego == "klt":
                    box = roi_box(soft > 0.5, *self.margin)
                    H = klt_homography(prev_g, g, box) @ H_acc
                if (
                    self.gate is not None
                    and self._moved(soft, g, anchor_g) < self.gate
                    and H is None
                ):
                    pass  # reuse the mask; anchor stays, so slow drift keeps adding up against it
                else:
                    soft, st = self._step(soft, g, anchor_g, H)
                    anchor_g, H_acc, flowed = g, np.eye(3), True
                    oracle.counts.flow += 1 + int(self.fb)
                    oracle.counts.warp += 1
                    motion_acc += st["motion"]
                    if self.trigger == "fb":
                        sig = st["fb_err"]
                    elif self.trigger == "resid":
                        sig = st["resid"]
                if H is not None and not flowed:
                    H_acc = H
                if self.trigger == "motion":
                    sig = motion_acc
                elif self.trigger == "area":
                    sig = abs(float((soft > 0.5).sum()) / area0 - 1)
                elif learned:  # the refiner's correction is a feature, so refine first
                    refined = soft
                    if self.refiner is not None:
                        refined = self.refiner(frame, soft)
                        oracle.counts.refine += 1
                    f = fx.step(g, prev_anchor, soft, refined, self.last_step)
                    sig = float(tm.predict(f)[0])
                if self.trigger and t - keys.last >= self.min_gap and sig > self.tau:
                    fire = True
            cheap_ms = (time.perf_counter() - t0) * 1e3
            if fire:
                previous = soft
                raw = oracle.heavy(t).astype(np.float32)
                soft = raw
                if self.snap_key:
                    t1 = time.perf_counter()
                    soft = self._snap_full(soft, g)
                    cheap_ms += (
                        time.perf_counter() - t1
                    ) * 1e3  # billed, though keyframe cheap_ms isn't pooled
                retry = keys.observe(t, previous, soft)
                if learned:
                    fx.key(g, raw, soft)
                anchor_g, H_acc, motion_acc = g, np.eye(3), 0.0
                area0 = max(1.0, float((soft > 0.5).sum()))
            out = soft
            if not fire and refined is not None:
                out = refined
            elif self.refiner is not None and not fire:
                t1 = time.perf_counter()
                out = self.refiner(frame, soft)
                cheap_ms += (time.perf_counter() - t1) * 1e3
                oracle.counts.refine += 1
            prev_g = g
            yield (
                out > 0.5,
                {
                    "keyframe": fire,
                    "retry": retry,
                    "since_key": t - keys.last,
                    "cheap_ms": cheap_ms,
                    "flowed": flowed,
                    "sig": sig,
                },
            )


class EffPipeline:
    """Frame-in, mask-out version of EffChained with the real keyframe model, for wall-clock,
    CPU and energy runs (scripts/run_npu_async.py mode "eff"). Supports the levers that survived
    the sweep: n, flow preset/scale, guided-filter snap (chain and keyframes), motion gate, and
    an optional refiner (any callable (frame, soft) -> soft, e.g. RefinerLite on the NPU)."""

    def __init__(self, heavy, cfg: EffChained, refiner=None):
        self.heavy, self.cfg, self.refiner = heavy, cfg, refiner
        cfg.flow = cfg.make_flow()
        self.reset()

    def reset(self):
        self.t, self.soft, self.anchor_g = -1, None, None
        self.keys = _Keyframes(self.cfg.n, self.cfg.retry_empty)
        self._fx = self._tm = None

    def step(self, frame):
        """Only the fixed schedule and trigger="learned" are supported here; the other
        Stage 7 triggers exist in EffChained.run (offline) only."""
        t0 = time.perf_counter()
        c = self.cfg
        self.t += 1
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        learned = c.trigger == "learned"
        if learned and self._fx is None:
            self._fx, self._tm = c._learned(g.shape)
        fire = self.t >= self.keys.due or self.keys.retry
        retry = False
        if not fire:
            prev_anchor = self.anchor_g
            if c.gate is None or c._moved(self.soft, g, self.anchor_g) >= c.gate:
                self.soft = c._step(self.soft, g, self.anchor_g)[0]
                self.anchor_g = g
            out = self.soft
            if self.refiner is not None:
                out = self.refiner(frame, self.soft)
            if learned:
                f = self._fx.step(g, prev_anchor, self.soft, out, c.last_step)
                sig = float(self._tm.predict(f)[0])
                fire = self.t - self.keys.last >= c.min_gap and sig > c.tau
        if fire:
            previous = self.soft
            raw = self.heavy(frame).mask.astype(np.float32)
            self.soft = raw
            if c.snap_key:
                self.soft = c._snap_full(self.soft, g)
            retry = self.keys.observe(self.t, previous, self.soft)
            if learned:
                self._fx.key(g, raw, self.soft)
            self.anchor_g = g
            out = self.soft
        return out > 0.5, {
            "ms": (time.perf_counter() - t0) * 1e3,
            "keyframe": fire,
            "retry": retry,
            "since_key": self.t - self.keys.last,
        }
