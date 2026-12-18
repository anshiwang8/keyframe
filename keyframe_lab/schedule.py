"""Keyframe scheduling: propagation tables, exact schedule replay, oracle schedules, triggers.

Why a table works. In `EffChained` the mask on a non-key frame depends only on the last
keyframe k (its snapped detection) and the frames k+1..t: the chain is warped and snapped
step by step, and the refiner corrects the *output* while the chain stays unrefined. So for
one clip, the output at t = k + d for every keyframe k and gap d = 1..G is a finite table, and
every schedule's per-frame outputs are entries of it. That gives

- `replay`: an exact, fast re-scoring of any schedule (fixed N, fractional N, trigger), with
  the same keyframe/retry state machine as `EffChained.run`;
- `dp_lagrange` / `dp_budget`: the best possible schedule given ground truth, an upper bound
  for every causal trigger at the same number of detector calls;
- decision-level training targets for a learned trigger (`gain_targets`, `dp_advantage`).

`ChainFeatures` computes the trigger's inputs from what the chain already has (flow field,
pre/post-snap crops, refiner output, a 1/8-resolution grey frame), so table building and a
live pipeline see the same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .eff import Dis, EffChained
from .masks import iou

FEATURES = [
    "since_key",  # frames since the keyframe
    "empty",  # chain mask is empty
    "area_ratio",  # mask area / keyframe mask area
    "area_step",  # |area / previous area - 1|
    "flow_mask",  # mean |flow| on the mask, px
    "flow_p90",  # 90th percentile |flow| on the mask
    "flow_box",  # mean |flow| over the flow box
    "flow_grad_band",  # flow discontinuity in the mask's edge band
    "resid_band",  # photometric residual of the warp (grey levels), edge band
    "resid_mask",  # ... on the mask
    "resid_box",  # ... over the flow box
    "snap_delta",  # how far the guided filter moved the warped mask, edge band
    "ref_delta",  # how far the refiner moved it, edge band
    "ref_flip",  # pixels the refiner flipped / mask area
    "soft_unc",  # soft-mask pixels in (0.1, 0.9) / mask area
    "border",  # mask touches the frame border
    "box_frac",  # flow box area / frame area
    "gdiff_prev",  # 1/8-res grey change vs the previous frame, whole frame
    "gdiff_key",  # ... vs the keyframe
    "gdiff_out_prev",  # ... outside the flow box (people entering, cuts)
    "gdiff_out_key",
    "cum_flow",  # sums / maxima since the keyframe
    "cum_resid_band",
    "max_resid_band",
    "cum_ref_delta",
    "cum_area_step",
    "cum_snap_delta",
    "cum_gdiff_out",
    "key_area_frac",  # keyframe mask area / frame area
    "key_snap",  # how far snapping moved the detector's own mask at the keyframe
]
NF = len(FEATURES)
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _band(m: np.ndarray) -> np.ndarray:
    mu = m.astype(np.uint8)
    return cv2.dilate(mu, _K5, iterations=2) > cv2.erode(mu, _K5, iterations=2)


def _mean(x: np.ndarray, sel: np.ndarray) -> float:
    return float(x[sel].mean()) if sel.any() else 0.0


class ChainFeatures:
    """Trigger inputs for one chain. Call `key` on every keyframe and `step` after every warp
    (with `EffChained(trace=True)`, so `cfg.last_step` holds the warp's intermediates)."""

    def __init__(self, shape: tuple[int, int]):
        self.h, self.w = shape
        self.sh, self.sw = max(1, self.h // 8), max(1, self.w // 8)

    def _small(self, g: np.ndarray) -> np.ndarray:
        return cv2.resize(g, (self.sw, self.sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    def key(self, g: np.ndarray, raw: np.ndarray, soft: np.ndarray) -> None:
        """raw: the detector's mask as float; soft: the chain's start (raw after snapping)."""
        self.s_key = self.s_prev = self._small(g)
        m = soft > 0.5
        self.area_key = self.area_prev = float(m.sum())
        self.key_area_frac = self.area_key / (self.h * self.w)
        band = _band(m)
        self.key_snap = _mean(np.abs(soft - raw), band)
        self.d = 0
        self.cum = dict(flow=0.0, resid=0.0, maxres=0.0, ref=0.0, area=0.0, snap=0.0, gout=0.0)

    def step(self, g, anchor_g, soft, out, trace) -> np.ndarray:
        """g/anchor_g: grey frames t and t-1 (uint8); soft: chain after the warp; out: the
        refined output (or soft); trace: `cfg.last_step` (None if the chain is empty)."""
        self.d += 1
        s = self._small(g)
        dprev, dkey = np.abs(s - self.s_prev), np.abs(s - self.s_key)
        self.s_prev = s
        outside = np.ones((self.sh, self.sw), bool)
        z = dict(flow_mask=0.0, flow_p90=0.0, flow_box=0.0, flow_grad_band=0.0, resid_band=0.0)
        z.update(resid_mask=0.0, resid_box=0.0, snap_delta=0.0, ref_delta=0.0, ref_flip=0.0)
        z.update(soft_unc=0.0, border=0.0, box_frac=0.0)
        area = 0.0
        if trace is not None:
            y0, y1, x0, x1 = trace["box"]
            post, pre, f, cur = trace["post"], trace["pre"], trace["flow"], trace["cur"]
            m = post > 0.5
            area = float(m.sum())
            band = _band(m)
            mag = np.hypot(f[..., 0], f[..., 1])
            if area:
                mm = mag[m]
                z["flow_mask"] = float(mm.mean())
                z["flow_p90"] = float(
                    np.partition(mm, int(0.9 * (mm.size - 1)))[int(0.9 * (mm.size - 1))]
                )
            z["flow_box"] = float(mag.mean())
            grad = np.zeros_like(mag)
            grad[:, :-1] += np.abs(np.diff(f, axis=1)).sum(-1)
            grad[:-1, :] += np.abs(np.diff(f, axis=0)).sum(-1)
            z["flow_grad_band"] = _mean(grad, band)
            pw = cv2.remap(
                anchor_g,
                trace["mx"],
                trace["my"],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            r = cv2.absdiff(pw, cur).astype(np.float32)
            z["resid_band"], z["resid_mask"] = _mean(r, band), _mean(r, m)
            z["resid_box"] = float(r.mean())
            z["snap_delta"] = _mean(np.abs(post - pre), band)
            oc = out[y0:y1, x0:x1]
            z["ref_delta"] = _mean(np.abs(oc - post), band)
            z["ref_flip"] = float(((oc > 0.5) != m).sum()) / max(area, 1.0)
            z["soft_unc"] = float(((post > 0.1) & (post < 0.9)).sum()) / max(area, 1.0)
            z["border"] = float(
                (y0 == 0 and m[0].any())
                or (y1 == self.h and m[-1].any())
                or (x0 == 0 and m[:, 0].any())
                or (x1 == self.w and m[:, -1].any())
            )
            z["box_frac"] = (y1 - y0) * (x1 - x0) / (self.h * self.w)
            sy0, sy1 = y0 * self.sh // self.h, -(-y1 * self.sh // self.h)
            sx0, sx1 = x0 * self.sw // self.w, -(-x1 * self.sw // self.w)
            outside[sy0:sy1, sx0:sx1] = False
        gout_prev, gout_key = _mean(dprev, outside), _mean(dkey, outside)
        area_step = abs(area / self.area_prev - 1) if self.area_prev else float(area > 0)
        self.area_prev = area
        c = self.cum
        c["flow"] += z["flow_mask"]
        c["resid"] += z["resid_band"]
        c["maxres"] = max(c["maxres"], z["resid_band"])
        c["ref"] += z["ref_delta"]
        c["area"] += area_step
        c["snap"] += z["snap_delta"]
        c["gout"] += gout_prev
        return np.array(
            [
                self.d,
                float(area == 0),
                area / self.area_key if self.area_key else 0.0,
                area_step,
                z["flow_mask"],
                z["flow_p90"],
                z["flow_box"],
                z["flow_grad_band"],
                z["resid_band"],
                z["resid_mask"],
                z["resid_box"],
                z["snap_delta"],
                z["ref_delta"],
                z["ref_flip"],
                z["soft_unc"],
                z["border"],
                z["box_frac"],
                float(dprev.mean()),
                float(dkey.mean()),
                gout_prev,
                gout_key,
                c["flow"],
                c["resid"],
                c["maxres"],
                c["ref"],
                c["area"],
                c["snap"],
                c["gout"],
                self.key_area_frac,
                self.key_snap,
            ],
            np.float32,
        )


# ---------------------------------------------------------------------------- tables


@dataclass
class Table:
    """Everything a schedule can produce on one clip. Index [k, d] means: last keyframe k,
    frame t = k + d. d = 0 is the keyframe itself. NaN where t >= T or the frame is unscored."""

    seq: str
    scored: np.ndarray  # (T,) bool: the GT has a person
    key_iou: np.ndarray  # (T,) IoU of the (snapped) detection vs GT
    key_nonempty: np.ndarray  # (T,) the (snapped) detection is nonempty
    iou: np.ndarray  # (T, G+1) output IoU vs GT
    agree: np.ndarray  # (T, G+1) output IoU vs the snapped detection at t (label-free target)
    nonempty: np.ndarray  # (T, G+1) chain (pre-refiner) mask nonempty
    feats: np.ndarray  # (T, G+1, NF) trigger features after the warp to t

    @property
    def T(self) -> int:
        return len(self.scored)

    @property
    def G(self) -> int:
        return self.iou.shape[1] - 1

    def save(self, path) -> None:
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @classmethod
    def load(cls, path) -> "Table":
        z = np.load(path)
        return cls(**{k: (str(z[k]) if k == "seq" else z[k]) for k in cls.__dataclass_fields__})


def build_table(seq, frames, heavy, gt, cfg: EffChained, refiner, G: int) -> Table:
    """Run the chain from every frame as a keyframe for up to G frames. `cfg` supplies the
    flow/snap settings (motion gate and ego pre-warp are not supported); `refiner` is any
    callable (frame, soft) -> soft or None."""
    if cfg.gate is not None or cfg.ego is not None:
        raise ValueError("tables assume no motion gate and no ego pre-warp")
    T = len(frames)
    cfg.flow = Dis(cfg.preset, cfg.scale, cfg.vr, cfg.ocl)
    cfg.trace = True
    greys = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    scored = gt.reshape(T, -1).any(1)
    raws = [heavy[t].astype(np.float32) for t in range(T)]
    key_soft = [cfg._snap_full(r, g) if cfg.snap_key else r for r, g in zip(raws, greys)]
    key_mask = [s > 0.5 for s in key_soft]
    key_iou = np.array(
        [iou(key_mask[t], gt[t]) if scored[t] else np.nan for t in range(T)], np.float64
    )
    tab = np.full((T, G + 1), np.nan, np.float64)
    agree = np.full((T, G + 1), np.nan, np.float64)
    nonempty = np.zeros((T, G + 1), bool)
    feats = np.zeros((T, G + 1, NF), np.float32)
    fx = ChainFeatures(greys[0].shape)
    for k in range(T):
        soft = key_soft[k]
        tab[k, 0], agree[k, 0], nonempty[k, 0] = key_iou[k], 1.0, key_mask[k].any()
        fx.key(greys[k], raws[k], soft)
        anchor = greys[k]
        for d in range(1, G + 1):
            t = k + d
            if t >= T:
                break
            soft = cfg._step(soft, greys[t], anchor)[0]
            out = refiner(frames[t], soft) if refiner is not None else soft
            feats[k, d] = fx.step(greys[t], anchor, soft, out, cfg.last_step)
            anchor = greys[t]
            om = out > 0.5
            if scored[t]:
                tab[k, d] = iou(om, gt[t])
            agree[k, d] = iou(om, key_mask[t])
            nonempty[k, d] = bool((soft > 0.5).any())
    key_nonempty = np.array([m.any() for m in key_mask], bool)
    return Table(seq, scored, key_iou, key_nonempty, tab, agree, nonempty, feats)


# ---------------------------------------------------------------------------- replay


@dataclass
class Replay:
    seq: str
    keys: list[int]  # frames with a detector call
    retries: list[int]
    ious: np.ndarray  # IoU on scored frames, in frame order
    frames: int

    @property
    def calls(self) -> int:
        return len(self.keys)


def replay(
    tab: Table,
    n: float = 3,
    retry_empty=True,
    trigger=None,
    min_gap=1,
    metric="iou",
    history=False,
):
    """Replay `EffChained.run`'s schedule on a table.

    n: gap to the next regular call. A fractional n places regular calls at round(i * n)
    (uniform rate, no trigger). With a trigger, n is the longest gap (integer).
    trigger: callable (k, d) -> bool, asked after the warp to t = k + d, or None. With
    history=True it is called as trigger(k, d, keys), keys being the calls so far (so a
    controller can look at how the previous segment drifted, e.g. tab.agree[k', k - k']).
    Retry semantics match `_Keyframes`: a retry does not move the next regular call; the
    "previous" mask is the chain at t-1 for a scheduled call and at t for a triggered one.
    metric: "iou" (vs GT) or "agree" (vs the detector) for the returned per-frame scores.
    """
    if trigger is not None and n != int(n):
        raise ValueError("a trigger needs an integer longest gap n")
    src, key_src = (tab.iou, tab.key_iou) if metric == "iou" else (tab.agree, None)
    T = tab.T
    due, regular, last, retry, k = 0, 0, 0, False, 0
    keys, retries, scores = [], [], []
    for t in range(T):
        fire = t >= due or retry
        prev_ne = None
        if fire:
            if t > 0:
                prev_ne = bool(tab.nonempty[k, t - 1 - k])
        else:
            d = t - k
            if d > tab.G:
                raise ValueError(f"{tab.seq}: gap {d} exceeds the table's G={tab.G}")
            asked = t - last >= min_gap and trigger is not None
            if asked and (trigger(k, d, keys) if history else trigger(k, d)):
                fire, prev_ne = True, bool(tab.nonempty[k, d])
            elif tab.scored[t]:
                scores.append(src[k, d])
        if fire:
            was_retry = retry
            last = k = t
            if not was_retry:
                regular += 1
                due = t + int(n) if trigger is not None else int(round(regular * n))
            retry = bool(
                retry_empty
                and not was_retry
                and n > 1
                and prev_ne is not None
                and not tab.key_nonempty[t]
                and prev_ne
            )
            keys.append(t)
            if was_retry:
                retries.append(t)
            if tab.scored[t]:
                scores.append(key_src[t] if key_src is not None else 1.0)
    return Replay(tab.seq, keys, retries, np.asarray(scores, np.float64), T)


def pooled(replays: list[Replay]) -> dict:
    """Frame-weighted mean, clip-weighted mean, p10 and call fraction over clips."""
    allv = np.concatenate([r.ious for r in replays]) if replays else np.zeros(0)
    frames = sum(r.frames for r in replays)
    return {
        "iou": float(allv.mean()) if allv.size else math.nan,
        "iou_clip": float(np.mean([r.ious.mean() for r in replays if r.ious.size])),
        "p10": float(np.quantile(allv, 0.1)) if allv.size else math.nan,
        "calls": sum(r.calls for r in replays),
        "frames": frames,
        "call_frac": sum(r.calls for r in replays) / max(frames, 1),
        "retries": sum(len(r.retries) for r in replays),
    }


# ---------------------------------------------------------------------------- oracles


def _rewards(tab: Table, metric="iou"):
    """Per-frame reward of a keyframe at t, and of the chain from k at t (0 on unscored)."""
    T, G = tab.T, tab.G
    rc = np.full((T, G + 1), -np.inf)  # -inf: the frame k + d is past the clip's end
    if metric == "iou":
        rk = np.where(tab.scored, np.nan_to_num(tab.key_iou), 0.0)
        for d in range(1, G + 1):
            k = np.arange(T - d)
            rc[k, d] = np.where(tab.scored[k + d], np.nan_to_num(tab.iou[k, d]), 0.0)
    else:
        rk = np.ones(T)
        for d in range(1, G + 1):
            k = np.arange(T - d)
            rc[k, d] = tab.agree[k, d]
    return rk, rc


def _reach(tab: Table, gmax: int | None) -> int:
    """Longest chain a schedule may run. `gmax` is the longest keyframe spacing, the same
    meaning as `replay`'s n with a trigger: a call is forced gmax frames after the last one,
    so chained frames are at most gmax - 1 from their keyframe (the clip's tail included).
    None uses the whole table (spacing G + 1)."""
    if gmax is None:
        return tab.G
    if gmax < 1:
        raise ValueError("gmax must be >= 1")
    return min(gmax - 1, tab.G)


def dp_lagrange(tab: Table, lam: float, gmax: int | None = None, metric="iou", allowed=None):
    """Schedule maximizing sum(reward) - lam * calls, frame 0 a keyframe, keyframe spacing
    <= gmax (see `_reach`). Returns (keys, total reward). Ignores retries (the oracle can
    place them itself). allowed: optional (T,) bool, frames where a keyframe may start
    (frame 0 always may)."""
    T, G = tab.T, _reach(tab, gmax)
    rk, rc = _rewards(tab, metric)
    if allowed is not None:
        rk = np.where(np.asarray(allowed, bool), rk, -np.inf)
        rk[0] = _rewards(tab, metric)[0][0]
    # best[k]: best value for frames 0..t with the last keyframe at k (k in t-G..t)
    NEG = -1e18
    best = np.full(T, NEG)
    back = np.full((T, T), -1, np.int32)  # back[t, k] for k == t: previous chain start
    best[0] = rk[0] - lam
    for t in range(1, T):
        lo = max(0, t - G)
        prev = best.copy()
        # fire at t: from any live chain at t-1
        live = np.arange(max(0, t - 1 - G), t)
        j = live[np.argmax(prev[live])]
        fire_val = prev[j] + rk[t] - lam
        # continue chains k in [lo, t-1]
        for kk in range(max(0, t - 1 - G), t):
            best[kk] = prev[kk] + rc[kk, t - kk] if kk >= lo else NEG
        best[t] = fire_val
        back[t, t] = j
    kend = int(np.argmax(best[max(0, T - 1 - G) : T])) + max(0, T - 1 - G)
    total = float(best[kend])
    keys, k = [], kend
    # walk back: chain start k, find where k was fired from
    while k > 0:
        keys.append(k)
        k = int(back[k, k])
    keys.append(0)
    return sorted(keys), total


def dp_budget(tab: Table, budget: int, gmax: int | None = None, metric="iou"):
    """Best schedule with exactly `budget` detector calls (frame 0 included), keyframe
    spacing <= gmax (see `_reach`). Returns (keys, reward), or (None, -inf) if the budget
    cannot cover the clip. O(T * G * budget)."""
    T, G = tab.T, _reach(tab, gmax)
    rk, rc = _rewards(tab, metric)
    B = budget
    NEG = -1e18
    # val[k, b]: best value for frames 0..t, last keyframe k, b calls used
    val = np.full((T, B + 1), NEG)
    parent = {}  # (t, b) -> previous chain start when firing at t with b calls
    val[0, 1] = rk[0]
    for t in range(1, T):
        prev = val.copy()
        lo = max(0, t - 1 - G)
        live = prev[lo:t]  # (n_live, B+1)
        arg = np.argmax(live, axis=0)  # best chain start per b at t-1
        bestprev = live[arg, np.arange(B + 1)]
        val[:t] = NEG
        for kk in range(lo, t):
            if t - kk <= G:
                val[kk] = prev[kk] + rc[kk, t - kk]
        fire = np.full(B + 1, NEG)
        fire[1:] = bestprev[:-1] + rk[t]
        val[t] = fire
        for b in range(1, B + 1):
            parent[(t, b)] = lo + int(arg[b - 1])
    lo = max(0, T - 1 - G)
    kend = lo + int(np.argmax(val[lo:T, B]))
    total = float(val[kend, B])
    if total <= NEG / 2:
        return None, -math.inf
    keys, k, b = [], kend, B
    while k > 0:
        keys.append(k)
        k, b = parent[(k, b)], b - 1
    keys.append(0)
    return sorted(keys), total


def score_keys(tab: Table, keys, metric="iou") -> Replay:
    """Score an explicit keyframe set (no retries) on a table."""
    ks = sorted(set(keys))
    if not ks or ks[0] != 0:
        raise ValueError("frame 0 must be a keyframe")
    src, key_src = (tab.iou, tab.key_iou) if metric == "iou" else (tab.agree, None)
    scores, i = [], 0
    for t in range(tab.T):
        if i + 1 < len(ks) and ks[i + 1] == t:
            i += 1
        k = ks[i]
        if not tab.scored[t]:
            continue
        if k == t:
            scores.append(key_src[t] if key_src is not None else 1.0)
        else:
            if t - k > tab.G:
                raise ValueError("gap exceeds table")
            scores.append(src[k, t - k])
    return Replay(tab.seq, ks, [], np.asarray(scores, np.float64), tab.T)


# ---------------------------------------------------------------------------- targets


def gain_targets(tab: Table, h: int, metric="iou") -> np.ndarray:
    """(T, G+1) gain of firing at t = k + d instead of continuing the chain from k, summed
    over frames t..t+h-1 (and only as far as the old chain may run, d + j <= G). NaN where
    t >= T or d == 0."""
    rk, rc = _rewards(tab, metric)
    T, G = tab.T, tab.G
    out = np.full((T, G + 1), np.nan)
    for k in range(T):
        for d in range(1, G + 1):
            t = k + d
            if t >= T:
                break
            g = 0.0
            for j in range(h):
                if t + j >= T or d + j > G:
                    break
                new = rk[t] if j == 0 else rc[t, j]
                g += new - rc[k, d + j]
            out[k, d] = g
    return out


def dp_advantage(tab: Table, lam: float, gmax: int | None = None, metric="iou") -> np.ndarray:
    """(T, G+1) advantage of firing at t = k + d over continuing, under the optimal
    continuation with call cost `lam` and keyframe spacing <= gmax (backward DP; matches
    `replay(n=gmax, trigger=...)`). NaN where undefined, including d >= gmax, where the
    call is forced and nothing is decided."""
    T, G = tab.T, _reach(tab, gmax)
    rk, rc = _rewards(tab, metric)
    # U[t, d]: best value of frames t..T-1 given chain start k = t - d, before deciding at t.
    # d in 1..G+1; d == G+1 forces a fire.
    U = np.zeros((T + 1, G + 2))
    for t in range(T - 1, -1, -1):
        fire = rk[t] - lam + (U[t + 1, 1] if t + 1 <= T else 0.0)
        for d in range(1, G + 2):
            k = t - d
            if k < 0:
                U[t, d] = fire
                continue
            if d <= G:
                cont = rc[k, d] + U[t + 1, d + 1]
                U[t, d] = max(fire, cont)
            else:
                U[t, d] = fire
    adv = np.full((T, tab.G + 1), np.nan)
    for k in range(T):
        for d in range(1, G + 1):
            t = k + d
            if t >= T:
                break
            fire = rk[t] - lam + U[t + 1, 1]
            cont = rc[k, d] + U[t + 1, d + 1]
            adv[k, d] = fire - cont
    return adv


# ---------------------------------------------------------------------------- runtime model


class TreeEnsemble:
    """A fitted sklearn HistGradientBoostingRegressor as plain arrays, so a live pipeline can
    score trigger features with numpy only. Trees are padded to the same node count and walked
    level by level for all trees at once."""

    def __init__(self, feature, threshold, left, right, leaf, value, baseline, depth, names):
        self.feature, self.threshold = feature, threshold
        self.left, self.right, self.leaf, self.value = left, right, leaf, value
        self.baseline, self.depth, self.names = float(baseline), int(depth), list(names)
        self._trees = np.arange(len(feature))

    @classmethod
    def from_sklearn(cls, model, names) -> "TreeEnsemble":
        trees = [p[0].nodes for p in model._predictors]
        if any(len(p) != 1 for p in model._predictors):
            raise ValueError("expected one tree per iteration (regression)")
        if any(n["is_categorical"].any() for n in trees):
            raise ValueError("categorical splits are not supported")
        m = max(len(n) for n in trees)
        shape = (len(trees), m)
        feature = np.zeros(shape, np.int32)
        threshold = np.zeros(shape, np.float64)
        left = np.zeros(shape, np.int32)
        right = np.zeros(shape, np.int32)
        leaf = np.ones(shape, bool)
        value = np.zeros(shape, np.float64)
        for i, n in enumerate(trees):
            j = len(n)
            feature[i, :j], threshold[i, :j] = n["feature_idx"], n["num_threshold"]
            left[i, :j], right[i, :j] = n["left"], n["right"]
            leaf[i, :j], value[i, :j] = n["is_leaf"].astype(bool), n["value"]
        depth = int(max(n["depth"].max() for n in trees))
        base = float(np.ravel(model._baseline_prediction)[0])
        return cls(feature, threshold, left, right, leaf, value, base, depth, names)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (rows, features) or (features,). Features never contain NaN here."""
        X = np.atleast_2d(np.asarray(X, np.float64))
        tr = self._trees
        if len(X) == 1:  # the live case: one state per frame
            x, node = X[0], np.zeros(len(tr), np.int32)
            for _ in range(self.depth):
                go_left = x[self.feature[tr, node]] <= self.threshold[tr, node]
                nxt = np.where(go_left, self.left[tr, node], self.right[tr, node])
                node = np.where(self.leaf[tr, node], node, nxt)
            return np.array([self.baseline + self.value[tr, node].sum()])
        out = np.empty(len(X))
        for s in range(0, len(X), 1024):  # all rows x all trees, level by level
            x = X[s : s + 1024]
            rows = np.arange(len(x))[:, None]
            node = np.zeros((len(x), len(tr)), np.int32)
            for _ in range(self.depth):
                go_left = x[rows, self.feature[tr, node]] <= self.threshold[tr, node]
                nxt = np.where(go_left, self.left[tr, node], self.right[tr, node])
                node = np.where(self.leaf[tr, node], node, nxt)
            out[s : s + len(x)] = self.baseline + self.value[tr, node].sum(1)
        return out

    def save(self, path) -> None:
        np.savez_compressed(
            path,
            feature=self.feature,
            threshold=self.threshold,
            left=self.left,
            right=self.right,
            leaf=self.leaf,
            value=self.value,
            baseline=self.baseline,
            depth=self.depth,
            names=np.array(self.names),
        )

    @classmethod
    def load(cls, path) -> "TreeEnsemble":
        z = np.load(path)
        return cls(
            z["feature"],
            z["threshold"],
            z["left"],
            z["right"],
            z["leaf"],
            z["value"],
            float(z["baseline"]),
            int(z["depth"]),
            [str(s) for s in z["names"]],
        )
