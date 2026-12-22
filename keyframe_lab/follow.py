"""Follow one person from a moving camera with few detector calls.

The Keyframe idea (detect on some frames, carry the result in between) for a drone:

- **Zoom.** The detector input is fixed (288x512), so a distant person is only a few pixels
  tall once the whole frame is shrunk to it. While the target is locked, the detector sees
  only a crop around the predicted position. Same model, same input size, same cost per call.
- **One target.** Detections stay separate. The one that best agrees with the predicted
  position, the size and the clothing colors is the target; everyone else is ignored.
- **Moving camera.** Camera motion (a gyro homography, or estimated from the background) is
  removed before the optical flow and from the target's own velocity.
- **Contact.** Two people who touch are often detected as one. While someone else is that
  close, the target's colors are not updated, its size only slowly, a suddenly larger box
  is ignored, and the detector runs on every frame, so the two can be told apart later.
- **Lost targets.** After a missed detection the next frame detects again in a wider crop.
  After `max_miss` misses in a row the target is reported lost and one call per frame
  searches: where the person can have walked to by now, then the whole frame and parts of it.

    follower = Follower(OrtSegmenter("weights/yolo11m-seg_288x512_int8_npu.onnx", "npu"))
    follower.start(frame, box)              # x0, y0, x1, y1 of the person to follow
    out = follower.step(next_frame)         # out.state, out.box, out.confidence, out.mask()

Everything is causal: `step` uses the current frame and the past only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .eff import EffChained

LOCKED, COASTING, LOST = "locked", "coasting", "lost"
NEUTRAL = 0.83


@dataclass
class FollowConfig:
    every: int = 3  # frames between detector calls while locked
    zoom: bool = True  # False: always show the detector the whole frame
    person_frac: float = 0.4  # wanted person height as a share of the crop height
    min_crop: int = 144  # smallest crop height in frame pixels (upsampled 2x to the input)
    camera: str | None = "image"  # estimate camera motion from the background, or None
    conf: float = 0.10  # detector threshold while the position is known
    conf_scan: float = 0.30  # and while scanning for a lost target
    gate: float = 1.5  # largest centre error of a match, in mean box sides (grows with misses)
    max_size: float = 0.7  # largest |log height ratio| of a match
    accept: float = 1.6  # largest matching cost
    # Color similarity on the UAV123 tuning clips: the same person one second later scores
    # above 0.85 in 95% of cases, other people in the frame below 0.83 in 95% of cases.
    w_color: float = 5.0  # weight of (1 - color similarity) in the matching cost
    min_color: float = 0.70  # smallest color similarity of a match
    max_miss: int = 8  # missed calls in a row before the target counts as lost
    contact_rules: bool = True  # see "Contact" above
    check_colors: bool = True  # call the detector as soon as the carried mask looks wrong
    speed: float = 5.0  # fastest walk or run, m/s, assuming a person is 1.7 m tall
    fps: float = 30.0
    max_reach: float = 6.0  # cap on that distance, in body heights
    near_color: float = 0.76  # color similarity to re-find a target within its reach
    far_color: float = 0.86  # and anywhere else in the frame
    scan_size: float = 0.8  # largest |log height ratio| when re-finding a target


@dataclass
class Follow:
    """What a flight controller needs from one frame."""

    state: str
    box: tuple[float, float, float, float]  # best estimate; when lost, the last known place
    confidence: float  # 1 = just confirmed by the detector, 0 = lost
    called: bool  # the detector ran on this frame
    region: tuple[int, int, int, int] | None = None  # what the detector was shown
    velocity: tuple[float, float] = (0.0, 0.0)  # px/frame, camera motion removed
    camera_ok: bool = True  # False: the background estimate failed and was not used
    contact: bool = False  # another person is touching the target
    ms: float = 0.0
    patch: np.ndarray | None = field(default=None, repr=False)  # soft mask near the target
    origin: tuple[int, int] = (0, 0)
    shape: tuple[int, int] = (0, 0)

    @property
    def center(self):
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2

    def mask(self) -> np.ndarray:
        """Full-frame bool mask of the target (empty when there is none)."""
        out = np.zeros(self.shape, bool)
        if self.patch is not None:
            (x, y), (h, w), (H, W) = self.origin, self.patch.shape, self.shape
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
            if x0 < x1 and y0 < y1:
                out[y0:y1, x0:x1] = self.patch[y0 - y : y1 - y, x0 - x : x1 - x] > 0.5
        return out


def camera_motion(prev, cur, box=None, scale=4.0):
    """Similarity transform (3x3, full-frame pixels) taking background points from the
    previous to the current thumbnail, or None if too few points agree. `box` (full-frame
    pixels) is the target, which is left out of the fit."""
    mask = np.full(prev.shape, 255, np.uint8)
    if box is not None:
        pad = 0.25 * max(box[2] - box[0], box[3] - box[1])
        x0, y0 = (max(int((v - pad) / scale), 0) for v in box[:2])
        x1, y1 = (max(int((v + pad) / scale) + 1, 0) for v in box[2:])
        mask[y0:y1, x0:x1] = 0
    pts = cv2.goodFeaturesToTrack(prev, 150, 0.01, 8, mask=mask, blockSize=5)
    if pts is None or len(pts) < 12:
        return None
    lk = dict(winSize=(15, 15), maxLevel=3)
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, **lk)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, **lk)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1)
    good &= np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.0
    if good.sum() < 12:
        return None
    a, b = pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]
    M, inl = cv2.estimateAffinePartial2D(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=500, confidence=0.99
    )
    if M is None or inl.sum() < max(12, 0.4 * len(a)):
        return None
    H = np.eye(3)
    H[:2] = M
    # Thumbnail pixel centres sit at (x + .5) * scale - .5 in the frame.
    S = np.array([[scale, 0, (scale - 1) / 2], [0, scale, (scale - 1) / 2], [0, 0, 1]])
    return S @ H @ np.linalg.inv(S)


def apply_h(H, x, y):
    v = H @ np.array([x, y, 1.0])
    return v[0] / v[2], v[1] / v[2]


def color_signature(frame, mask, origin):
    """Hue-saturation and brightness histogram of the upper and lower half of a person."""
    x, y = origin
    h, w = mask.shape
    if h < 4 or w < 2:
        return None
    hsv = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)
    m = mask.astype(np.uint8)
    out = []
    for half in (slice(0, h // 2), slice(h // 2, h)):
        if cv2.countNonZero(m[half]) < 6:
            return None
        part, pm = hsv[half], m[half]
        hs = cv2.calcHist([part], [0, 1], pm, [12, 4], [0, 180, 0, 256]).ravel()
        v = cv2.calcHist([part], [2], pm, [8], [0, 256]).ravel()
        out += [hs / hs.sum(), v / v.sum()]
    return np.sqrt(np.concatenate(out) / len(out))


def similarity(a, b):
    """Bhattacharyya coefficient of two signatures. When one is unavailable (a person of a
    few pixels) return a neutral value that neither confirms nor rules out a match."""
    return NEUTRAL if a is None or b is None else float(a @ b)


class Follower:
    def __init__(self, seg, cfg: FollowConfig | None = None, chain: EffChained | None = None):
        """seg: an object with `in_hw` and `instances(frame, region, conf)`
        (ort_seg.OrtSegmenter). chain: warp and snap settings, default the fast snap."""
        self.seg, self.cfg = seg, cfg or FollowConfig()
        self.chain = chain or EffChained(snap=1e-3, snap_r=8, snap_key=True, snap_scale=2)
        self.chain.flow = self.chain.make_flow()
        self.chain.trace = True
        self._snap = self.chain.snap
        self.box = None

    # ------------------------------------------------------------------ public
    def start(self, frame, box):
        """Lock onto the person in `box` (x0, y0, x1, y1). Runs the detector once to get the
        mask; without a matching detection the given box is used as it is."""
        t0 = time.perf_counter()
        self.shape = frame.shape[:2]
        self.box = tuple(float(v) for v in box)
        self.vel = np.zeros(2)
        self.size = np.array([self.box[2] - self.box[0], self.box[3] - self.box[1]])
        self.first = self.sig = None  # colors at the start, and slowly adapted ones
        self.miss = self.scan = self.since = self.unseen = self.merges = 0
        self.lost = self.contact = self.suspect = False
        self.gray = self._gray(frame)
        self.thumb = self._thumb(self.gray)
        region = self._region()
        found = self.seg.instances(frame, region, self.cfg.conf)
        best = max(found, key=lambda i: _iou(i.box, self.box), default=None)
        if best is not None and _iou(best.box, self.box) >= 0.3:
            self._lock(frame, best, found, start=True)
        else:
            x0, y0, x1, y1 = self._clip_int(self.box)
            self.patch = _ellipse(y1 - y0, x1 - x0)
            self.origin = (x0, y0)
            self.first = self.sig = color_signature(frame, self.patch > 0.5, self.origin)
            self.miss = 1  # not confirmed by the detector: try again on the next frame
        return self._out(True, region, True, t0)

    def step(self, frame, H=None):
        """Next frame. `H`: optional 3x3 homography from the previous to the current frame's
        pixels (for example from a gyro); otherwise see FollowConfig.camera."""
        if self.box is None:
            raise RuntimeError("call start() first")
        t0 = time.perf_counter()
        c = self.cfg
        gray = self._gray(frame)
        thumb = self._thumb(gray)
        camera_ok = True
        if H is None and c.camera == "image":
            H = camera_motion(self.thumb, thumb, None if self.lost else self.box)
            camera_ok = H is not None
        self._carry(frame, gray, H)
        self.gray, self.thumb = gray, thumb
        self.since += 1
        self.unseen += 1
        called, region = False, None
        if self.since >= c.every or self.miss or self.lost or self.contact or self.suspect:
            called = True
            region = self._scan_region() if self.lost else self._region()
            self._detect(frame, region)
        return self._out(called, region, camera_ok, t0)

    # ------------------------------------------------------------------ between detections
    def _carry(self, frame, gray, H):
        x0, y0, x1, y1 = self.box
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        gx, gy, s = cx, cy, 1.0
        if H is not None:
            gx, gy = apply_h(H, cx, cy)
            ax, ay = apply_h(H, cx + 10, cy)
            s = float(np.clip(np.hypot(ax - gx, ay - gy) / 10, 0.8, 1.25))
        move = None if self.lost or self.patch is None else self._flow(gray, H)
        # A carried mask that no longer shows the target's colors sits on whatever hides the
        # target, or has slipped off. Drop it, coast at the last velocity, and call the
        # detector on this frame instead of waiting for the next scheduled call.
        self.suspect = False
        if move is not None and self.cfg.check_colors and not self._looks_right(frame):
            self.suspect, self.patch, move = True, None, None
        if move is not None:
            nx, ny = cx + move[0], cy + move[1]
            self.vel = 0.7 * self.vel + 0.3 * np.array([nx - gx, ny - gy])
        else:
            nx, ny = gx + self.vel[0], gy + self.vel[1]
            self.vel *= 0.97
            if self.patch is not None:  # keep the mask on the target when the flow fails
                self.origin = (
                    int(round(self.origin[0] + nx - cx)),
                    int(round(self.origin[1] + ny - cy)),
                )
        # The zoom estimate has a small bias. It may resize the box until the next detection,
        # but never accumulates in the reference size used for matching.
        if not self.lost:
            w, h = w * s, h * s
        H_, W_ = self.shape
        nx, ny = np.clip(nx, 0, W_ - 1), np.clip(ny, 0, H_ - 1)
        self.box = (nx - w / 2, ny - h / 2, nx + w / 2, ny + h / 2)

    def _flow(self, gray, H):
        """Warp the mask with the Keyframe chain inside a window. Returns the target's
        displacement, or None if the mask did not survive the warp."""
        ox, oy = self.origin
        ph, pw = self.patch.shape
        x0, y0, x1, y1 = ox, oy, ox + pw, oy + ph
        if H is not None:
            q = [apply_h(H, x, y) for x in (x0, x1) for y in (y0, y1)]
            x0, x1 = min(x0, *(p[0] for p in q)), max(x1, *(p[0] for p in q))
            y0, y1 = min(y0, *(p[1] for p in q)), max(y1, *(p[1] for p in q))
        m = 48
        x0, y0, x1, y1 = self._clip_int((x0 - m, y0 - m, x1 + m, y1 + m))
        soft = np.zeros((y1 - y0, x1 - x0), np.float32)
        a0, b0 = max(ox, x0), max(oy, y0)
        a1, b1 = min(ox + pw, x1), min(oy + ph, y1)
        if a1 - a0 < 2 or b1 - b0 < 2:
            return None
        soft[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0] = self.patch[
            b0 - oy : b1 - oy, a0 - ox : a1 - ox
        ]
        before = cv2.countNonZero((soft > 0.5).astype(np.uint8))
        Hw = None
        if H is not None:  # the same transform in window coordinates
            T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
            Hw = T @ H @ np.linalg.inv(T)
        self.chain.snap = self._snap if self._snappable(self.box) else None
        warped, _ = self.chain._step(soft, gray[y0:y1, x0:x1], self.gray[y0:y1, x0:x1], Hw)
        st = self.chain.last_step
        if st is None:
            return None
        inside = st["post"] > 0.5
        area = int(inside.sum())
        if not before or not 0.4 <= area / before <= 2.5:
            return None
        by0, by1, bx0, bx1 = st["box"]
        yy, xx = np.nonzero(inside)
        dx = float(np.median(xx + bx0 - st["mx"][inside]))
        dy = float(np.median(yy + by0 - st["my"][inside]))
        self._keep(warped, (x0, y0))
        return dx, dy

    def _looks_right(self, frame):
        x, y = self.origin
        m = self.patch > 0.5
        H, W = self.shape
        if x < 0 or y < 0 or x + m.shape[1] > W or y + m.shape[0] > H:
            return True  # leaving the frame: too little to judge
        return self._sim(color_signature(frame, m, self.origin)) >= self.cfg.min_color

    def _keep(self, soft, origin):
        """Store only the part of a soft mask around the target."""
        ys, xs = np.nonzero(soft > 0.05)
        if not len(xs):
            self.patch = None
            return
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        self.patch = soft[y0:y1, x0:x1].copy()
        self.origin = (int(origin[0] + x0), int(origin[1] + y0))

    # ------------------------------------------------------------------ detections
    def _detect(self, frame, region):
        c = self.cfg
        found = self.seg.instances(frame, region, c.conf_scan if self.lost else c.conf)
        best, best_cost = None, np.inf
        x0, y0, x1, y1 = self.box
        cx, cy, height = (x0 + x1) / 2, (y0 + y1) / 2, max(self.size[1], 1.0)
        reach = self._reach()
        for i in found:
            size = abs(np.log(max(i.box[3] - i.box[1], 1.0) / height))
            sim = self._sim(color_signature(frame, i.mask, i.origin))
            dist = np.hypot((i.box[0] + i.box[2]) / 2 - cx, (i.box[1] + i.box[3]) / 2 - cy)
            if self.lost:
                if size > c.scan_size or sim < (c.near_color if dist < reach else c.far_color):
                    continue
                cost = c.w_color * (1 - sim) + 0.5 * size + dist / reach - 0.3 * i.score
            else:
                dist /= max(self.size.mean(), 1.0) * (1 + 0.5 * self.miss)
                if dist > c.gate or size > c.max_size or sim < c.min_color:
                    continue
                cost = dist + 0.5 * size + c.w_color * (1 - sim) - 0.3 * i.score
                if cost > c.accept:
                    continue
            if cost < best_cost:
                best, best_cost = i, cost
        self.since = 0
        if best is not None:
            self._lock(frame, best, found)
            return
        self.miss += 1
        if self.miss > c.max_miss and not self.lost:
            self.lost, self.contact, self.patch, self.scan = True, False, None, 0

    def _sim(self, sig):
        return max(similarity(self.first, sig), similarity(self.sig, sig))

    def _reach(self):
        """How far (px) the target can be from the coasted position by now. Capped: after a
        long absence nearly everyone would be in reach, and only the colors can decide."""
        c = self.cfg
        return self.size[1] * min(1.5 + c.speed / 1.7 / c.fps * self.unseen, c.max_reach)

    def _touched(self, inst, found):
        """Is someone else within a tenth of a body width of this detection?"""
        x0, y0, x1, y1 = inst.box
        pad = 0.1 * self.size[0]
        for o in found:
            if o is not inst and o.score >= 0.25:
                a0, b0, a1, b1 = o.box
                if a0 < x1 + pad and a1 > x0 - pad and b0 < y1 and b1 > y0:
                    return True
        return False

    def _lock(self, frame, inst, found, start=False):
        new = np.array([inst.box[2] - inst.box[0], inst.box[3] - inst.box[1]])
        ratio = new / np.maximum(self.size, 1.0)
        touched = self.cfg.contact_rules and self._touched(inst, found)
        merged = (
            self.cfg.contact_rules
            and self.contact  # someone was close on the last call
            and self.patch is not None
            and max(ratio) > 1.25
            and self.merges < 30  # a lasting change of size is not a merge
        )
        self.merges = self.merges + 1 if merged else 0
        self.contact = touched or merged
        self.miss = self.since = self.unseen = 0
        if merged:  # probably two people in one box: trust the carried mask instead
            return
        if self.lost:
            self.vel = np.zeros(2)
            self.lost = False
        if not start:
            self.box = tuple(float(v) for v in inst.box)
        clean = not self.contact and (start or max(np.abs(np.log(ratio))) < 0.35)
        if clean:
            self.size = new if start else 0.7 * self.size + 0.3 * new
        else:  # contact, or a change of pose or distance
            self.size = 0.9 * self.size + 0.1 * new
        sig = color_signature(frame, inst.mask, inst.origin)
        if sig is not None:
            if self.first is None:
                self.first = self.sig = sig
            elif clean and self._sim(sig) > 0.85:
                self.sig = 0.95 * self.sig + 0.05 * sig
                self.sig /= np.linalg.norm(self.sig)
        m = 24
        x, y = inst.origin
        h, w = inst.mask.shape
        x0, y0, x1, y1 = self._clip_int((x - m, y - m, x + w + m, y + h + m))
        soft = np.zeros((y1 - y0, x1 - x0), np.float32)
        soft[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = inst.mask
        self.chain.snap = self._snap if self._snappable(inst.box) else None
        if self.chain.snap_key and self.chain.snap is not None:
            snapped = self.chain._snap_full(soft, self.gray[y0:y1, x0:x1])
            if (snapped > 0.5).any():  # a few-pixel mask can be smoothed away
                soft = snapped
        self._keep(soft, (x0, y0))

    # ------------------------------------------------------------------ where to look
    def _region(self):
        """Crop around the prediction, or None for the whole frame."""
        if not self.cfg.zoom:
            return None
        x0, y0, x1, y1 = self.box
        in_h, in_w = self.seg.in_hw
        aspect = in_w / in_h
        grow = 1.35**self.miss
        w, h = max(x1 - x0, self.size[0]), max(y1 - y0, self.size[1])
        ch = max(h / self.cfg.person_frac, 1.6 * w / aspect, self.cfg.min_crop)
        ch *= grow
        return self._place((x0 + x1) / 2, (y0 + y1) / 2, ch, aspect)

    def _place(self, cx, cy, ch, aspect):
        H, W = self.shape
        cw = ch * aspect
        if ch >= 0.95 * H and cw >= 0.95 * W:
            return None
        ch, cw = min(int(round(ch)), H), min(int(round(cw)), W)
        x0 = int(np.clip(round(cx - cw / 2), 0, W - cw))
        y0 = int(np.clip(round(cy - ch / 2), 0, H - ch))
        return (x0, y0, x0 + cw, y0 + ch)

    def _scan_region(self):
        """One region per frame while lost, in turn: where the target can be by now, the
        whole frame, and one of nine half-size tiles (nearest first)."""
        k = self.scan
        self.scan += 1
        if not self.cfg.zoom:
            return None
        H, W = self.shape
        in_h, in_w = self.seg.in_hw
        aspect = in_w / in_h
        cx, cy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
        if k % 3 == 0:
            r = self._reach()
            return self._place(cx, cy, max(2 * r, self.size[1] / self.cfg.person_frac), aspect)
        if k % 3 == 1:
            return None
        spots = [(x * W, y * H) for y in (0.25, 0.5, 0.75) for x in (0.25, 0.5, 0.75)]
        spots.sort(key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        return self._place(*spots[(k // 3) % len(spots)], H / 2, aspect)

    # ------------------------------------------------------------------ small helpers
    def _snappable(self, box):
        """The edge snap averages over 2r+1 pixels, which erases people of about that size."""
        return min(box[2] - box[0], box[3] - box[1]) >= 2.5 * self.chain.snap_r

    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _thumb(gray):
        return cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)

    def _clip_int(self, box):
        H, W = self.shape
        x0 = int(np.clip(np.floor(box[0]), 0, W - 2))
        y0 = int(np.clip(np.floor(box[1]), 0, H - 2))
        x1 = int(np.clip(np.ceil(box[2]), x0 + 2, W))
        y1 = int(np.clip(np.ceil(box[3]), y0 + 2, H))
        return x0, y0, x1, y1

    def _out(self, called, region, camera_ok, t0):
        state = LOST if self.lost else COASTING if self.miss else LOCKED
        conf = 0.0 if self.lost else 0.8**self.miss * 0.97**self.since
        return Follow(
            state,
            self.box,
            conf,
            called,
            region,
            (float(self.vel[0]), float(self.vel[1])),
            camera_ok,
            self.contact,
            (time.perf_counter() - t0) * 1e3,
            self.patch,
            self.origin if self.patch is not None else (0, 0),
            self.shape,
        )


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _ellipse(h, w):
    out = np.zeros((h, w), np.float32)
    cv2.ellipse(out, (w // 2, h // 2), (max(w // 2 - 1, 1), max(h // 2 - 1, 1)), 0, 0, 360, 1.0, -1)
    return out
