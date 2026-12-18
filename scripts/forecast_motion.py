"""Offline pilot: can past frames warn that a tracked person will speed up?

Method and labels: docs/sched/forecast/README.md. Labels use DAVIS GT (person IDs chosen
with YOLO11x). Features at frame t use only frames t-2..t and the YOLO11m-seg INT8 288x512
mask of the previous fixed-cadence keyframe k = 3 * ((t - 1) // 3), never GT or the future.

    $env:PYTHONPATH='.'
    .venv-sched\\Scripts\\python.exe scripts/forecast_motion.py [--out runs/forecast_motion]

Writes summary.json (per split: eligible, positives, pooled AP, precision, recall, alarm
fraction per method) and scores.csv (train rows: grouped out-of-fold; val rows: final fit).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.thumbnail import small_mask, thumbnail
from scripts.sched_live_check import clips

ROOT = "data/DAVIS"
RUNS = Path("runs/davis")
LIVE = "yolo11m-seg_288x512_int8_npu@npu.npz"
HEAVY = "yolo11x-seg.npz"  # person-ID selection for labels only
SCALE = 8.0  # thumbnail px -> original px
FAST, RISE = 8.0, 4.0  # future speed >= FAST and future - past >= RISE (px/frame)
Q, FOLDS, BOOT = 0.9, 4, 20000
STATS = ["diff_mean", "diff_p90", "speed_mean", "speed_p90"]
PAIR = [f"r_{s}" for s in STATS] + ["r_med_dx", "r_med_dy"] + [f"g_{s}" for s in STATS]
FEATURES = PAIR + [f"d_{s}" for s in PAIR] + ["area", "age"]
BASELINES = {"region_p90": "r_speed_p90", "region_p90_change": "d_r_speed_p90"}


# ---------------------------------------------------------------- labels (GT only)
def centroids(ids, pid):
    """(T, 2) x/y centroid of one DAVIS object per frame, NaN where it is absent."""
    out = np.full((len(ids), 2), np.nan)
    for i, frame in enumerate(ids):
        ys, xs = np.nonzero(frame == pid)
        if len(xs):
            out[i] = xs.mean(), ys.mean()
    return out


def labels(ids, person_ids):
    """Per frame t: -1 if no person ID is visible in all of t-2..t+2, else 1 if any such ID
    has mean speed over the next two steps >= FAST and >= past two steps + RISE, else 0."""
    n = len(ids)
    y = np.full(n, -1, np.int8)
    for pid in person_ids:
        step = np.full(n, np.nan)
        step[1:] = np.linalg.norm(np.diff(centroids(ids, pid), axis=0), axis=1)
        for t in range(2, n - 2):
            s = step[t - 1 : t + 3]  # steps ending at t-1, t, t+1, t+2
            if np.isnan(s).any():
                continue
            past, fut = s[:2].mean(), s[2:].mean()
            y[t] = max(y[t], int(fut >= FAST and fut - past >= RISE))
    return y


# ---------------------------------------------------------------- causal features
def anchor_region(masks, t, shape):
    """Dilated thumbnail mask of keyframe 3*((t-1)//3) (full frame if empty), area, age."""
    k = 3 * ((t - 1) // 3)
    m = small_mask(np.asarray(masks[k], np.uint8), shape)
    m = cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0
    area = float(m.mean())
    return (m if m.any() else np.ones(shape, bool)), area, float(t - k)


def pair_stats(a, b, region):
    """Absdiff and Farneback flow (original px) statistics, region then global."""
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 9, 3, 5, 1.1, 0) * SCALE
    speed = np.hypot(flow[..., 0], flow[..., 1])
    diff = cv2.absdiff(a, b).astype(np.float32)

    def stats(m):
        return [diff[m].mean(), np.percentile(diff[m], 90), speed[m].mean(),
                np.percentile(speed[m], 90)]  # fmt: skip

    return stats(region) + list(np.median(flow[region], axis=0)) + stats(np.ones_like(region))


def features(thumbs, masks, t):
    """Feature vector at t from thumbs[t-2..t] and masks[k <= t-1] only."""
    if not 2 <= t < len(thumbs):
        raise ValueError(f"t={t} needs frames t-2..t")
    region, area, age = anchor_region(masks, t, thumbs[t].shape)
    a = pair_stats(thumbs[t - 2], thumbs[t - 1], region)
    b = pair_stats(thumbs[t - 1], thumbs[t], region)
    return np.array(b + [y - x for x, y in zip(a, b)] + [area, age], np.float64)


def clip_inputs(seq):
    """Labels y (-1 = ineligible), grayscale thumbnails and live detector masks of one clip."""
    ids = load_ids(ROOT, seq)
    y = labels(ids, person_gt(ids, MaskCache.load(RUNS / seq / HEAVY).masks).person_ids)
    files = sorted(jpeg_dir(ROOT, seq).glob("*.jpg"))
    # Same BGR -> gray conversion as the live pipeline (IMREAD_GRAYSCALE can differ by 1).
    thumbs = [thumbnail(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY)) for f in files]
    masks = MaskCache.load(RUNS / seq / LIVE).masks
    if not len(ids) == len(thumbs) == len(masks):
        raise ValueError(f"{seq}: frame counts differ")
    return y, thumbs, masks


def load_clip(seq):
    """Features X, labels y and frame indices t for the eligible windows of one clip."""
    y, thumbs, masks = clip_inputs(seq)
    ts = np.flatnonzero(y >= 0)
    X = np.array([features(thumbs, masks, t) for t in ts]).reshape(len(ts), len(FEATURES))
    return X, y[ts].astype(int), ts


# ---------------------------------------------------------------- models and evaluation
def make_models():
    """Learned methods as fresh-model factories; empty if scikit-learn is unavailable."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return {}
    return {
        "logistic": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, random_state=0)
        ),
        "hgb": lambda: HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=40,
            max_leaf_nodes=5,
            min_samples_leaf=25,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=0,
        ),
    }


def fit_score(models, x_tr, y_tr, x_ev):
    """{method: (training scores, evaluation scores)}; baselines are feature columns."""
    out = {
        n: (x_tr[:, FEATURES.index(c)], x_ev[:, FEATURES.index(c)]) for n, c in BASELINES.items()
    }
    for name, make in models.items():
        m = make().fit(x_tr, y_tr)
        out[name] = (m.predict_proba(x_tr)[:, 1], m.predict_proba(x_ev)[:, 1])
    return out


def evaluate(train, val, models, folds=FOLDS):
    """Train rows get clip-grouped out-of-fold scores, val rows a fit on all train rows.
    Each fit's alarm threshold is the Q quantile of its own training scores."""
    if set(train["clip"]) & set(val["clip"]):
        raise ValueError("train and val share clips")
    fold_of = {c: i % folds for i, c in enumerate(sorted(set(train["clip"])))}
    fold = np.array([fold_of[c] for c in train["clip"]])
    score = {"train": {}, "val": {}}
    alarm = {"train": {}, "val": {}}
    for k in range(folds):
        held = fold == k
        for n, (s_tr, s_ev) in fit_score(
            models, train["X"][~held], train["y"][~held], train["X"][held]
        ).items():
            score["train"].setdefault(n, np.full(len(fold), np.nan))[held] = s_ev
            alarm["train"].setdefault(n, np.zeros(len(fold), bool))[held] = s_ev >= np.quantile(
                s_tr, Q
            )
    for n, (s_tr, s_ev) in fit_score(models, train["X"], train["y"], val["X"]).items():
        score["val"][n], alarm["val"][n] = s_ev, s_ev >= np.quantile(s_tr, Q)
    return score, alarm


def average_precision(y, s):
    """Step-wise AP with tied scores grouped (matches sklearn.metrics.average_precision_score)."""
    y, s = np.asarray(y), np.asarray(s, float)
    if not y.sum():
        return None
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(y)[last]
    prec, rec = tp / (np.flatnonzero(last) + 1), tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def summarise(y, score, alarm):
    def r(v):
        return None if v is None else round(float(v), 4)

    out = {"eligible": int(len(y)), "positives": int(y.sum()), "methods": {}}
    for n in score:
        a = alarm[n]
        out["methods"][n] = {
            "ap": r(average_precision(y, score[n])),
            "precision": r(y[a].mean() if a.any() else None),
            "recall": r(a[y == 1].mean() if y.any() else None),
            "alarm_fraction": r(a.mean() if len(a) else None),
        }
    return out


def ap_bootstrap(y, clip, score, base="region_p90", n=None, seed=0):
    """Paired whole-clip bootstrap of each method's AP minus the baseline's (central 95%).
    Resamples without a positive have no AP and are skipped."""
    names = sorted(set(clip))
    idx = [np.flatnonzero(clip == c) for c in names]
    rng = np.random.default_rng(seed)
    diffs = {m: [] for m in score if m != base}
    for _ in range(n or BOOT):
        rows = np.concatenate([idx[i] for i in rng.integers(0, len(names), len(names))])
        ref = average_precision(y[rows], score[base][rows])
        for m in diffs:
            if ref is not None:
                diffs[m].append(average_precision(y[rows], score[m][rows]) - ref)
    return {
        m: [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)] for m, d in diffs.items()
    }


# Opportunity column and number of schedules (passes) each action's IoU changes are spread over.
ACTIONS = {"move_earlier": ("delta_iou_sum", 2), "extra_call_now": ("extra_now_delta", 1)}


def decision_test(train, models, path, names):
    """Two actions at t = k+1, one frame after a regular N=3 keyframe k (docs/sched/forecast):
    move_earlier moves the call at k+3 to k+2 (same calls, two alternating passes), and
    extra_call_now adds a synchronous call on t itself (one more call each; exactly additive).
    Alarms use the final train fit and its train-only threshold. `gain` is the IoU change per
    scored frame; `p_random` is the share of random selections of the same size doing as well."""
    with open(path, newline="") as f:
        opp = [r for r in csv.DictReader(f) if r["clip"] in names]
    seqs = [s for s in names if any(r["clip"] == s for r in opp)]
    if not seqs:
        return None
    X, label, frames, rows = [], [], 0, []
    deltas = {a: [] for a in ACTIONS}
    for seq in seqs:
        y, thumbs, masks = clip_inputs(seq)
        frames += len(thumbs)  # every val frame is scored
        for r in (r for r in opp if r["clip"] == seq):
            t = int(r["t"])
            X.append(features(thumbs, masks, t))
            label.append(int(y[t]))
            rows.append((seq, t, int(r["phase"])))
            for a, (col, _) in ACTIONS.items():
                deltas[a].append(float(r[col]))
    X, label = np.array(X), np.array(label)
    rng = np.random.default_rng(0)

    def gain(d, sel, passes):
        k, total = int(sel.sum()), d[sel].sum()
        null = [d[rng.choice(len(d), k, replace=False)].sum() for _ in range(BOOT)]
        return {
            "selected": k,
            "helped": int((d[sel] > 0).sum()),
            "gain": round(float(total / (passes * frames)), 5),
            "p_random": round(float(np.mean(np.array(null) >= total)), 4)
            if 0 < k < len(d)
            else None,
        }

    alarms = {n: s_ev >= np.quantile(s_tr, Q) for n, (s_tr, s_ev) in fit_score(
        models, train["X"], train["y"], X).items()}  # fmt: skip
    result = {"opportunities": len(label)}
    for a, (_, passes) in ACTIONS.items():
        d = np.array(deltas[a])
        sels = {"always": np.ones(len(d), bool), "hindsight": d > 0, "gt_speedup": label == 1}
        result[a] = {n: gain(d, s, passes) for n, s in {**sels, **alarms}.items()}
    table = [
        (*r, label[i], *(deltas[a][i] for a in ACTIONS), *(int(alarms[n][i]) for n in alarms))
        for i, r in enumerate(rows)
    ]
    return result, ["clip", "t", "phase", "label", *ACTIONS, *alarms], table


def write(out, data, score, alarm, skipped):
    out.mkdir(parents=True, exist_ok=True)
    names = list(score["train"])
    summary = {
        "threshold_quantile": Q,
        "folds": FOLDS,
        "skipped": skipped,
        **{s: summarise(data[s]["y"], score[s], alarm[s]) for s in ("train", "val")},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "t", "split", "label"] + [c for n in names for c in (n, f"{n}_alarm")])
        for s in ("train", "val"):
            d = data[s]
            for i in range(len(d["y"])):
                cols = [v for n in names for v in (f"{score[s][n][i]:.6g}", int(alarm[s][n][i]))]
                w.writerow([d["clip"][i], int(d["t"][i]), s, int(d["y"][i])] + cols)
    return summary


def stack(names):
    rows = [(n, *load_clip(n)) for n in names]
    return {
        "X": np.vstack([r[1] for r in rows]),
        "y": np.concatenate([r[2] for r in rows]),
        "t": np.concatenate([r[3] for r in rows]),
        "clip": np.array([r[0] for r in rows for _ in r[2]]),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("runs/forecast_motion"))
    p.add_argument(
        "--opportunities", type=Path, default=Path("docs/sched/forecast/opportunities.csv")
    )
    args = p.parse_args(argv)
    cv2.setNumThreads(1)
    models = make_models()
    skipped = [] if models else ["logistic", "hgb"]
    train, val = clips()
    data = {"train": stack(train), "val": stack(val)}
    score, alarm = evaluate(data["train"], data["val"], models)
    summary = write(args.out, data, score, alarm, skipped)
    v = data["val"]
    summary["val"]["ap_minus_region_p90_ci95"] = ap_bootstrap(v["y"], v["clip"], score["val"])
    found = args.opportunities.is_file()
    decided = found and decision_test(data["train"], models, args.opportunities, val)
    if decided:
        summary["decision"], header, table = decided
        with open(args.out / "decisions.csv", "w", newline="") as f:
            csv.writer(f).writerows([header, *table])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("val", "decision") if k in summary}, indent=1))


if __name__ == "__main__":
    main()
