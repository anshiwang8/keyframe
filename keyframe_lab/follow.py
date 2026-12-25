"""Follow one person from a moving camera with few detector calls.

The Keyframe idea (detect on some frames, carry the result in between) for a drone:

- **Zoom.** The detector input is fixed (288x512), so a distant person is only a few pixels
  tall once the whole frame is shrunk to it. While the target is locked, the detector sees
  only a crop around the predicted position. Same model, same input size, same cost per call.
- **One target.** Detections stay separate. The one that best agrees with the predicted
  position, the size and the clothing colors is the target; everyone else is ignored.
- **In between** the target is found again by its own picture: the pixels of its mask are
  searched for near the place where the camera motion and its velocity take it. Optical flow,
  which Keyframe uses for masks, works on patches of about 32 pixels and mostly sees the ground
  behind a person who is 20 pixels wide.
- **Moving camera.** Camera motion (a gyro homography, or estimated from the background) is
  removed from the target's velocity.
- **Contact.** Two people who touch are often detected as one. While someone else is that
  close, the target's colors are not updated, its size only slowly, a suddenly larger box
  is ignored, and the detector runs on every frame, so the two can be told apart later. A box
  that doubles from one call to the next is taken for two people at any time.
- **Lost targets.** After a missed detection the next frame detects again in a wider crop.
  After `max_miss` misses in a row, unless its pixels were still followed, the target is reported
  lost and one call per frame searches: where the person can have walked to by now, then the
  whole frame and parts of it.

    follower = Follower(OrtSegmenter("weights/yolo11m-seg_288x512_int8_npu_lean.onnx", "npu"))
    follower.start(frame, box)              # x0, y0, x1, y1 of the person to follow
    out = follower.step(next_frame)         # out.state, out.box, out.confidence, out.mask()

Everything is causal: `step` uses the current frame and the past only. `LiveFollower` has the same
interface, but its `step` never waits for the detector, which works in the background.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import scratch

_FAST = cv2.FastFeatureDetector_create(threshold=12)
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
    # A match is at most this far from where the target was carried, in mean box sides, plus what
    # it can have walked while out of sight. Else it is somebody else.
    gate: float = 0.4
    max_size: float = 0.7  # largest |log height ratio| of a match
    accept: float = 1.6  # largest matching cost
    # Color similarity on the UAV123 tuning clips: the same person one second later scores
    # above 0.85 in 95% of cases, other people in the frame below 0.83 in 95% of cases.
    w_color: float = 5.0  # weight of (1 - color similarity) in the matching cost
    min_color: float = 0.70  # smallest color similarity of a match
    max_miss: int = 8  # missed calls in a row before the target counts as lost,
    trust: float = 2.0  # unless it was followed from picture to picture, for so long (s)
    contact_rules: bool = True  # see "Contact" above
    double: float = 1.8  # a box so much larger (area) than the one followed so far holds two people
    check_colors: bool = True  # call the detector as soon as the carried mask looks wrong
    reach: int = 24  # px around its expected place in which the target is searched for
    tall: int = 48  # larger people are searched for at a lower resolution
    # Difference to its last picture (rms), relative to the contrast within the target. On the
    # tuning clips 99% of people stay below 0.65 from one frame to the next; so does 5% of what
    # else is in the picture, best match within `reach`. Up to `most_change`, which a sprinter
    # reaches, the colors have to agree clearly (`sure_color`).
    max_change: float = 0.65
    most_change: float = 0.85
    sure_color: float = 0.85
    slip: float = 0.3  # a detection this far (mean box sides) from where the target was carried
    # means that it was carried wrongly
    speed: float = 5.0  # fastest walk or run, m/s, assuming a person is 1.7 m tall
    fastest: float = 12.0  # m/s: a wakeboarder
    fps: float = 30.0
    max_reach: float = 6.0  # cap on that distance, in body heights
    near_color: float = 0.80  # color similarity to re-find a target within its reach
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
    age: float = 0.0  # seconds since the frame on which the detector last found the target
    ms: float = 0.0
    patch: np.ndarray | None = field(default=None, repr=False)  # bool mask near the target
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
                out[y0:y1, x0:x1] = self.patch[y0 - y : y1 - y, x0 - x : x1 - x]
        return out


def camera_motion(prev, cur, box=None, scale=4.0, hint=None):
    """Similarity transform (3x3, full-frame pixels) taking background points from the
    previous to the current thumbnail, or None if too few points agree. `box` (full-frame
    pixels) is the target, which is left out of the fit.

    Two FAST corners per cell of a grid, tracked once. Good features to track followed there and
    back again take three times as long and line up neighbouring frames no better. hint: a rough
    transform to start from (full-frame pixels), for example the gimbal's own turn."""
    mask = np.full(prev.shape, 255, np.uint8)
    if box is not None:
        pad = 0.25 * max(box[2] - box[0], box[3] - box[1])
        x0, y0 = (max(int((v - pad) / scale), 0) for v in box[:2])
        x1, y1 = (max(int((v + pad) / scale) + 1, 0) for v in box[2:])
        mask[y0:y1, x0:x1] = 0
    pts = _corners(prev, mask)
    if len(pts) < 12:
        return None
    # Thumbnail pixel centres sit at (x + .5) * scale - .5 in the frame.
    S = np.array([[scale, 0, (scale - 1) / 2], [0, scale, (scale - 1) / 2], [0, 0, 1]])
    guess, flags = None, 0
    if hint is not None:
        G = np.linalg.inv(S) @ hint @ S
        guess = cv2.perspectiveTransform(pts[:, None], G).astype(np.float32)
        flags = cv2.OPTFLOW_USE_INITIAL_FLOW
    lk = dict(winSize=(11, 11), maxLevel=3, flags=flags)
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts[:, None], guess, **lk)
    nxt = nxt.reshape(-1, 2)
    good = ok.ravel() == 1
    if good.sum() < 12:
        return None
    a, b = pts[good], nxt[good]
    M, inl = cv2.estimateAffinePartial2D(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=500, confidence=0.99
    )
    if M is None or inl.sum() < max(12, 0.4 * len(a)):
        return None
    H = np.eye(3)
    H[:2] = M
    return S @ H @ np.linalg.inv(S)


def _corners(gray, mask, per_cell=2, grid=(6, 10)):
    """(N, 2) float32: the strongest FAST corners of every cell, so that they are spread out."""
    found = _FAST.detect(gray, mask)
    if not found:
        return np.empty((0, 2), np.float32)
    xy = np.array([k.pt for k in found], np.float32)
    h, w = gray.shape
    cell = (xy[:, 1] * grid[0] // h).astype(int) * grid[1] + (xy[:, 0] * grid[1] // w).astype(int)
    order = np.lexsort((-np.array([k.response for k in found]), cell))
    cell = cell[order]
    first = np.r_[True, cell[1:] != cell[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(cell)), 0))
    return xy[order[np.arange(len(cell)) - start < per_cell]]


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
    def __init__(self, seg, cfg: FollowConfig | None = None):
        """seg: an object with `in_hw` and `instances(frame, region, conf)`
        (ort_seg.OrtSegmenter)."""
        self.seg, self.cfg = seg, cfg or FollowConfig()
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
        self.patch, self.origin = None, (0, 0)
        self.miss = self.scan = self.since = self.merges = 0
        self.unseen = 0.0  # frame periods since the last confirmed detection
        self.blind = 0.0  # frame periods since it was last found, by the detector or by its pixels
        self.lost = self.contact = False
        self.fresh = True  # its velocity is not known yet
        # Where the target was last detected, moved by the camera since, and how long ago
        self.fix, self.fix_age = _center(self.box), 0.0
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
            self.first = self.sig = color_signature(frame, self.patch, self.origin)
            self.miss = 1  # not confirmed by the detector: try again on the next frame
        return self._out(True, region, True, t0)

    def step(self, frame, H=None, hint=None, dt=None):
        """Next frame. `H`: optional 3x3 homography from the previous to the current frame's
        pixels (for example from a gyro); otherwise see FollowConfig.camera. hint: a rough one,
        for example the turn of a gimbal without the motion of the drone. It is only the start
        of the estimate from the picture, and replaces that if it fails. dt: seconds since the
        previous frame, if that is not 1 / fps because some were skipped."""
        if self.box is None:
            raise RuntimeError("call start() first")
        t0 = time.perf_counter()
        gray, thumb, H, camera_ok, steps = self._observe(frame, H, hint, dt)
        self._carry(frame, gray, H, steps)
        self.gray, self.thumb = gray, thumb
        called, region = self._due(), None
        if called:
            region = self._scan_region() if self.lost else self._region()
            conf = self.cfg.conf_scan if self.lost else self.cfg.conf
            self._judge(frame, self.seg.instances(frame, region, conf))
        return self._out(called, region, camera_ok, t0)

    def _observe(self, frame, H, hint, dt):
        """-> grey frame, its thumbnail, camera motion since the last frame, was that known?,
        frame periods since the last frame"""
        gray = self._gray(frame)
        thumb = self._thumb(gray)
        camera_ok = True
        if H is None and self.cfg.camera == "image":
            H = camera_motion(self.thumb, thumb, None if self.lost else self.box, hint=hint)
            camera_ok = H is not None
        H = hint if H is None else H
        steps = 1.0 if dt is None else max(dt * self.cfg.fps, 0.1)
        self.since += 1
        self.unseen += steps
        self.fix, self.fix_age = _pan(H, self.fix), self.fix_age + steps
        return gray, thumb, H, camera_ok, steps

    def _due(self):
        """Is it time for a detection? At once after a miss, but if the detector keeps failing on
        somebody who is still followed, there is no hurry."""
        unsure = 0 < self.miss <= 3 or self.lost or self.contact or self.patch is None
        return bool(self.since >= self.cfg.every or unsure)

    # ------------------------------------------------------------------ between detections
    def _carry(self, frame, gray, H, steps=1.0):
        """Bring box, mask and velocity from the frame of `self.gray` to this one, `steps` frame
        periods later. H: camera motion in between."""
        before = self.box, self.vel
        change = self._move(gray, H, steps)
        # A mask that no longer shows the target's colors sits on whatever hides the target, or
        # has slipped off.
        if self.patch is not None and not self._looks_right(frame, change, steps):
            self.box, self.vel = before
            self._coast(H, steps)

    def _move(self, gray, H, steps):
        """The same without a look at the colors. Returns how much the target has changed."""
        if self.patch is None:
            return self._coast(H, steps)
        (cx, cy), (gx, gy) = _center(self.box), _pan(H, _center(self.box))
        ahead = gx - cx + steps * self.vel[0], gy - cy + steps * self.vel[1]
        found = self._search(gray, ahead)
        if found is None:  # hidden, or changed too fast
            return self._coast(H, steps)
        dx, dy, change = found
        self._speed(np.array([cx + dx - gx, cy + dy - gy]) / steps, steps)
        self.blind = 0.0
        self.origin = int(round(self.origin[0] + dx)), int(round(self.origin[1] + dy))
        self._put(cx + dx, cy + dy, H)
        return change

    def _speed(self, seen, steps):
        """Update the velocity with one measured over `steps` frame periods. One measurement
        may be wrong, for example when a camera drops frames: never believe it fully, nor that
        somebody is faster than `fastest`."""
        most = self.size[1] / 1.7 * self.cfg.fastest / self.cfg.fps
        seen = seen * min(1.0, most / max(np.hypot(*seen), 1e-6))
        self.vel = seen + (0.5 if self.fresh else 0.7) ** steps * (self.vel - seen)
        self.fresh = False

    def _coast(self, H, steps):
        """Without a mask, go on at the last velocity. The detector then runs on this frame
        instead of the next scheduled one."""
        self.patch = None
        self.blind += steps
        gx, gy = _pan(H, _center(self.box))
        self._put(gx + steps * self.vel[0], gy + steps * self.vel[1], H)
        self.vel = self.vel * 0.97**steps

    def _put(self, x, y, H):
        """Center the box on (x, y). The zoom estimate has a small bias. It may resize the box
        until the next detection, but never accumulates in the size used for matching."""
        w, h = self.box[2] - self.box[0], self.box[3] - self.box[1]
        if H is not None and not self.lost:
            cx, cy = _center(self.box)
            (gx, gy), (ax, ay) = apply_h(H, cx, cy), apply_h(H, cx + 10, cy)
            s = float(np.clip(np.hypot(ax - gx, ay - gy) / 10, 0.8, 1.25))
            w, h = w * s, h * s
        x, y = np.clip(x, 0, self.shape[1] - 1), np.clip(y, 0, self.shape[0] - 1)
        self.box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)

    def _search(self, gray, move):
        """Look for the pixels of the mask around the place they would have after `move`.
        Returns how far they went (dx, dy) and how much they changed, or None if they are not
        there."""
        c = self.cfg
        H, W = self.shape
        (ox, oy), (ph, pw) = self.origin, self.patch.shape
        x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + pw, W), min(oy + ph, H)
        s = max(1, round((y1 - y0) / c.tall))  # search at 1/s of the resolution
        tw, th = (x1 - x0) // s, (y1 - y0) // s
        if tw < 3 or th < 5:
            return None
        x1, y1 = x0 + tw * s, y0 + th * s
        r = int(np.ceil(c.reach * (2 if self.fresh else 1) / s))
        wx, wy = int(round(x0 + move[0])) - r * s, int(round(y0 + move[1])) - r * s
        ww, wh = (tw + 2 * r) * s, (th + 2 * r) * s
        pad = max(0, -wy), max(0, wy + wh - H), max(0, -wx), max(0, wx + ww - W)
        if pad[0] + pad[1] >= wh or pad[2] + pad[3] >= ww:
            return None
        window = gray[max(wy, 0) : wy + wh, max(wx, 0) : wx + ww]
        if any(pad):
            window = cv2.copyMakeBorder(window, *pad, cv2.BORDER_REPLICATE)
        what = self.gray[y0:y1, x0:x1]
        mask = self.patch[y0 - oy : y1 - oy, x0 - ox : x1 - ox].astype(np.uint8)
        if s > 1:
            area = dict(interpolation=cv2.INTER_AREA)
            what = cv2.resize(what, (tw, th), **area)
            mask = cv2.resize(mask, (tw, th), **area)
            window = cv2.resize(window, (tw + 2 * r, th + 2 * r), **area)
        count = cv2.countNonZero(mask)
        if count < 12:
            return None
        cost = cv2.matchTemplate(
            window.astype(np.float32),
            what.astype(np.float32),
            cv2.TM_SQDIFF,
            mask=mask.astype(np.float32),
        )
        least, _, (bx, by), _ = cv2.minMaxLoc(cost)
        contrast = float(cv2.meanStdDev(what, mask=mask)[1][0, 0])
        change = np.sqrt(max(least, 0.0) / count) / (contrast + 10)  # 10: noise of the pictures
        if change > c.most_change:
            return None
        fx = _between(cost[by, max(bx - 1, 0) : bx + 2]) if 0 < bx < 2 * r else 0.0
        fy = _between(cost[max(by - 1, 0) : by + 2, bx]) if 0 < by < 2 * r else 0.0
        return wx + (bx + fx) * s - x0, wy + (by + fy) * s - y0, change

    def _looks_right(self, frame, change=0.0, steps=1.0):
        """Does the mask show the target's colors? After a big change of its picture they have to
        agree better; people change with time, so more is normal after several frames."""
        c, (x, y), m = self.cfg, self.origin, self.patch
        big = change > c.max_change + 0.05 * (steps - 1)
        H, W = self.shape
        if x < 0 or y < 0 or x + m.shape[1] > W or y + m.shape[0] > H:
            return not big  # leaving the frame: too little to judge the colors
        if not (big or c.check_colors):
            return True
        return self._sim(color_signature(frame, m, self.origin)) >= (
            c.sure_color if big else c.min_color
        )

    # ------------------------------------------------------------------ detections
    def _judge(self, frame, found):
        """Find the target among the detections of `frame`, given its predicted place there.
        Returns whether box and mask now come from a detection."""
        c = self.cfg
        best, best_cost = None, np.inf
        x0, y0, x1, y1 = self.box
        cx, cy, height = (x0 + x1) / 2, (y0 + y1) / 2, max(self.size[1], 1.0)
        side, reach = max(self.size.mean(), 1.0), self._reach()
        # Pixels alone can be wrong too: believe them a little less with every frame.
        near = c.gate * side + height * c.speed / 1.7 / c.fps * (self.blind + 0.2 * self.unseen)
        for i in found:
            size = abs(np.log(max(i.box[3] - i.box[1], 1.0) / height))
            dist = np.hypot((i.box[0] + i.box[2]) / 2 - cx, (i.box[1] + i.box[3]) / 2 - cy)
            if size > (c.scan_size if self.lost else c.max_size) or (dist > near and not self.lost):
                continue
            sim = self._sim(color_signature(frame, i.mask, i.origin))
            cost = c.w_color * (1 - sim) + 0.5 * size - 0.3 * i.score
            if self.lost:
                alike = sim >= (c.near_color if dist < reach else c.far_color)
                cost += dist / reach
            else:
                cost += dist / max(side, near)
                alike = sim >= c.min_color and cost <= c.accept
            if alike and cost < best_cost:
                best, best_cost = i, cost
        self.since = 0
        if best is not None:
            return self._lock(frame, best, found)
        self.miss += 1
        followed = self.patch is not None and self.unseen <= c.trust * c.fps
        if self.miss > c.max_miss and not followed and not self.lost:
            self.lost, self.contact, self.patch, self.scan = True, False, None, 0
        return False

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
        """Returns whether the detection was taken over."""
        new = np.array([inst.box[2] - inst.box[0], inst.box[3] - inst.box[1]])
        ratio = new / np.maximum(self.size, 1.0)
        touched = self.cfg.contact_rules and self._touched(inst, found)
        x0, y0, x1, y1 = self.box
        swollen = new.prod() > self.cfg.double * max((x1 - x0) * (y1 - y0), 1.0)
        merged = (
            self.cfg.contact_rules
            and self.patch is not None
            # Someone was close on the last call, or the box doubles from one call to the next.
            and (self.contact and max(ratio) > 1.25 or swollen and not start)
            and self.merges < 30  # a lasting change of size is not a merge
        )
        self.merges = self.merges + 1 if merged else 0
        self.contact = touched or merged
        self.miss = self.since = 0
        self.unseen = self.blind = 0.0
        here, there = np.array(_center(inst.box)), _center(self.box)
        # Was it not followed since the last detection, or wrongly?
        off = np.hypot(*(here - there)) / max(self.size.mean(), 1.0)
        self.slipped = self.patch is None or off > self.cfg.slip
        if merged:  # probably two people in one box: trust the carried mask instead
            return False
        if self.lost:
            self.vel, self.fresh = np.zeros(2), True
            self.lost = False
        elif self.slipped and 0 < self.fix_age < self.cfg.fps:
            self._speed((here - self.fix) / self.fix_age, self.fix_age)
        self.fix, self.fix_age = tuple(here), 0.0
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
        self.patch, self.origin = inst.mask.astype(bool), tuple(map(int, inst.origin))
        return True

    # ------------------------------------------------------------------ where to look
    def _region(self):
        """Crop around the prediction, or None for the whole frame."""
        if not self.cfg.zoom:
            return None
        x0, y0, x1, y1 = self.box
        in_h, in_w = self.seg.in_hw
        aspect = in_w / in_h
        grow = 1.35 ** (self.miss if self.patch is None else self.miss % 3)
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
    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _thumb(gray):
        """A quarter of the size, halved twice: OpenCV averages 2 x 2 pixels in one fast pass."""
        for _ in range(2):
            h, w = gray.shape[0] // 2, gray.shape[1] // 2
            gray = cv2.resize(gray[: 2 * h, : 2 * w], (w, h), interpolation=cv2.INTER_AREA)
        return gray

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
            self.unseen / self.cfg.fps,
            (time.perf_counter() - t0) * 1e3,
            self.patch,
            self.origin if self.patch is not None else (0, 0),
            self.shape,
        )


class Worker:
    """One detection at a time on a thread of its own."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="look")
        self.job = None

    def submit(self, f, *args):
        self.job = self.pool.submit(f, *args)

    def poll(self):
        """The result, or None while it is still being worked on. Raises what the job raised."""
        if self.job is None or not self.job.done():
            return None
        job, self.job = self.job, None
        return job.result()

    def drop(self):
        """Forget the job, after waiting for it: the detector must not run twice at once."""
        job, self.job = self.job, None
        if job is not None:
            job.exception()

    def close(self):
        self.pool.shutdown(wait=True)


@dataclass
class _Look:
    """A detection on its way: the frame it is made on, and what was known there."""

    frame: np.ndarray
    gray: np.ndarray
    box: tuple
    doubt: tuple  # Follower.unseen, blind
    fix: tuple  # Follower.fix, fix_age
    since: list = field(default_factory=list)  # (grey frame, camera motion, frame periods)


class LiveFollower(Follower):
    """A `Follower` whose `step` never waits for the detector.

    A drone has to steer on every frame, however long a detection takes. Each step carries the
    target to the newest frame, which costs a few milliseconds, and the detector works in the
    background whenever it is due and free. Its result belongs to an older frame. It is judged
    there, against the place where the target was then, and corrects where it is now by the same
    amount. Only if the target was not followed since, or wrongly, the detected person is followed
    from there through the frames in between."""

    def __init__(self, seg, cfg: FollowConfig | None = None, worker=None):
        super().__init__(seg, cfg)
        self.worker, self.look = worker or Worker(), None
        self.caught_up = 0  # pictures that the last step went through again

    def close(self):
        self.worker.close()

    def rest(self):
        """Wait for a running detection and forget it. Call it before using the detector for
        something else: it must not run twice at once."""
        self.worker.drop()
        self.look = None

    def start(self, frame, box):
        """As for `Follower`. Waits for this one detection."""
        self.rest()
        return super().start(frame, box)

    def step(self, frame, H=None, hint=None, dt=None):
        if self.box is None:
            raise RuntimeError("call start() first")
        t0 = time.perf_counter()
        gray, thumb, H, camera_ok, steps = self._observe(frame, H, hint, dt)
        self._carry(frame, gray, H, steps)
        self.caught_up = 0
        if self.look is not None:
            self.look.since.append((gray, H, steps))
            found = self.worker.poll()
            if found is not None:
                self._adopt(frame, gray, found)
        self.gray, self.thumb = gray, thumb
        called, region = self.look is None and self._due(), None
        if called:
            region = self._scan_region() if self.lost else self._region()
            conf = self.cfg.conf_scan if self.lost else self.cfg.conf
            fix = self.fix, self.fix_age
            self.look = _Look(scratch.copy(frame), gray, self.box, (self.unseen, self.blind), fix)
            self.worker.submit(self.seg.instances, self.look.frame, region, conf)
        return self._out(called, region, camera_ok, t0)

    def _adopt(self, frame, gray, found):
        """Judge the detections of an older frame there, and bring the result to this one."""
        look, self.look = self.look, None
        now, fix, doubt = self.box, (self.fix, self.fix_age), (self.unseen, self.blind)
        self.box, (self.fix, self.fix_age), (self.unseen, self.blind) = (
            look.box,
            look.fix,
            look.doubt,
        )
        held = self.patch is not None
        taken = self._judge(look.frame, found)
        self.since = len(look.since)
        if self.miss:
            self.unseen, self.blind = doubt
        else:
            self.unseen = sum(steps for *_, steps in look.since)
        if not taken:
            self.box, (self.fix, self.fix_age) = now, fix
            return
        for _, H, steps in look.since:
            self.fix, self.fix_age = _pan(H, self.fix), self.fix_age + steps
        if held and not self.slipped:
            (ax, ay), (bx, by), (x0, y0, x1, y1) = _center(look.box), _center(now), self.box
            dx, dy = bx - ax, by - ay
            self.box = x0 + dx, y0 + dy, x1 + dx, y1 + dy
            self.origin = int(round(self.origin[0] + dx)), int(round(self.origin[1] + dy))
            return
        last, self.gray, self.caught_up = self.gray, look.gray, len(look.since)
        for g, H, steps in look.since:
            self._move(g, H, steps)
            self.gray = g
        self.gray = last
        if self.patch is not None and not self._looks_right(frame):
            self.patch = None


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _pan(H, point):
    """Where the camera motion alone takes a point."""
    return point if H is None else apply_h(H, *point)


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _ellipse(h, w):
    out = np.zeros((h, w), np.uint8)
    cv2.ellipse(out, (w // 2, h // 2), (max(w // 2 - 1, 1), max(h // 2 - 1, 1)), 0, 0, 360, 1, -1)
    return out > 0


def _between(three):
    """Where a parabola through three neighbouring costs is lowest, from the middle one."""
    a, b, c = (float(v) for v in three)
    bend = a - 2 * b + c
    return float(np.clip((a - c) / (2 * bend), -0.5, 0.5)) if bend > 0 else 0.0
