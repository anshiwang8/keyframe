"""Learned keyframe triggers vs fixed N at equal detector calls, from schedule tables.

A trigger scores every (keyframe k, gap d) state from cheap features; the chain calls the
detector when the score exceeds a threshold (or the gap reaches `--gmax`). Sweeping the
threshold traces IoU against calls per frame, compared with the uniform (fixed / fractional
N) curve on the same clips. Retries (the shipped rule) are on for both.

Targets (all per state, computed exactly from the tables):
- gainH: IoU gained over frames t..t+H-1 by firing at t instead of continuing from k.
- adv: advantage of firing now under the best continuation with call price lambda (DP).
Either can use DAVIS labels (metric "iou") or agreement with the detector (metric "agree",
label-free, so it could train on any unlabeled video).

Protocol: 6-fold cross-validation grouped by clip over all 36 clips ("cv36") selects the
method; a model trained on the 28 DAVIS-train clips is also scored on the 8 DAVIS-val clips
("val8"). `sched_report.py` compares each curve with uniform N (clip bootstrap).

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/sched_train.py --out runs/sched/train_g12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from keyframe_lab.davis import split  # noqa: E402
from keyframe_lab.schedule import (  # noqa: E402
    FEATURES,
    Table,
    TreeEnsemble,
    dp_advantage,
    gain_targets,
    replay,
)

N_GRID = [1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 4, 4.5, 5, 6, 7, 8, 10, 12, 14, 16]


# ---------------------------------------------------------------------------- data


def load_tables(root):
    return {p.stem: Table.load(p) for p in sorted(Path(root).glob("*.npz"))}


def targets(tab: Table, target: str, metric: str, lam: float, gmax: int) -> np.ndarray:
    if target.startswith("gain"):
        y = gain_targets(tab, int(target[4:]), metric)
    elif target == "adv":
        y = dp_advantage(tab, lam, gmax, metric)
    else:
        raise ValueError(target)
    y[:, gmax:] = np.nan  # d >= gmax: the call is forced, nothing to decide
    return y


def design(tab: Table, cols) -> np.ndarray:
    return tab.feats[..., cols]


def rows(tabs, m, gmax, cols):
    X, y = [], []
    for t in tabs:
        yt = targets(t, m["target"], m["metric"], m.get("lam", 0.0), gmax)
        k, d = np.nonzero(~np.isnan(yt))
        X.append(design(t, cols)[k, d])
        y.append(yt[k, d])
    return np.concatenate(X), np.concatenate(y)


# ---------------------------------------------------------------------------- models


def fit(kind, X, y, cols, monotone=False, seed=0):
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor

        cst = None
        if monotone:  # a later firing can only gain more: the old chain keeps drifting
            cst = [1 if FEATURES[c] == "since_key" else 0 for c in cols]
        m = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            monotonic_cst=cst,
            random_state=seed,
        )
        return m.fit(X, y)
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)
    raise ValueError(kind)


class OneFeature:
    """Threshold on a single raw feature (Stage 7 style heuristic), as a 'model'."""

    def __init__(self, j):
        self.j = j

    def predict(self, X):
        return X[:, self.j]


def state_scores(model, tab: Table, cols, gmax) -> np.ndarray:
    T, G1 = tab.iou.shape
    s = np.full((T, G1), -np.inf)
    k, d = np.nonzero(np.ones((T, G1), bool))
    ok = (d >= 1) & (d < gmax) & (k + d < T)
    k, d = k[ok], d[ok]
    if len(k):
        s[k, d] = model.predict(design(tab, cols)[k, d])
    return s


# ---------------------------------------------------------------------------- stats


def clip_stats(rep):
    return {
        "iou_sum": float(rep.ious.sum()),
        "scored": int(rep.ious.size),
        "calls": rep.calls,
        "frames": rep.frames,
    }


def uniform_stats(tabs):
    out = []
    for t in tabs:
        for n in N_GRID:
            if n <= t.G:
                out.append({"seq": t.seq, "param": n, **clip_stats(replay(t, n))})
    return pd.DataFrame(out)


def trigger_stats(tab_scores, thetas, gmax):
    out = []
    for t, s in tab_scores:
        for th in thetas:
            r = replay(t, n=gmax, trigger=lambda k, d, s=s, th=th: s[k, d] > th)
            out.append({"seq": t.seq, "param": th, **clip_stats(r)})
    return pd.DataFrame(out)


def thetas_for(scores, n=48):
    v = np.concatenate([s[np.isfinite(s)] for s in scores])
    return np.unique(np.quantile(v, np.linspace(0.01, 0.99, n)))


# ---------------------------------------------------------------------------- methods


def method_list(a):
    ms = []
    for metric in a.metrics:
        for tgt in a.targets:
            if tgt == "adv":
                for lam in a.lams:
                    ms.append(
                        dict(name=f"hgb:adv{lam:g}:{metric}", kind="hgb", target="adv", lam=lam)
                    )
                    ms[-1]["metric"] = metric
            else:
                ms.append(dict(name=f"hgb:{tgt}:{metric}", kind="hgb", target=tgt, metric=metric))
    for tgt in a.ridge:
        ms.append(dict(name=f"ridge:{tgt}:iou", kind="ridge", target=tgt, metric="iou"))
    for f in a.feats:
        ms.append(dict(name=f"feat:{f}", kind="feat", feature=f))
    return ms


def train_model(m, train_tabs, a, cols):
    if m["kind"] == "feat":
        return OneFeature(FEATURES.index(m["feature"])), list(range(len(FEATURES)))
    X, y = rows(train_tabs, m, a.gmax, cols)
    return fit(m["kind"], X, y, cols, a.monotone), cols


def scores_for(m, train_tabs, test_tabs, a, cols):
    model, cols_m = train_model(m, train_tabs, a, cols)
    return model, [(t, state_scores(model, t, cols_m, a.gmax)) for t in test_tabs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tables", default="runs/sched/tables")
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--out", default="runs/sched/train")
    p.add_argument("--gmax", type=int, default=12)
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--targets", nargs="*", default=["gain1", "gain3", "gain6", "adv"])
    p.add_argument("--lams", nargs="*", type=float, default=[0.1])
    p.add_argument("--metrics", nargs="*", default=["iou", "agree"])
    p.add_argument("--ridge", nargs="*", default=["gain3"], help="targets for a ridge model")
    p.add_argument("--feats", nargs="*", default=["cum_flow", "gdiff_key", "max_resid_band"])
    p.add_argument("--monotone", action="store_true", help="HGB monotone in since_key")
    p.add_argument("--export", help="method name: also fit on all 36 clips and save it")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    tabs = load_tables(a.tables)
    names = sorted(tabs)
    val = sorted(set(names) & set(split(a.davis, "val")))
    train = sorted(set(names) - set(val))
    cols = list(range(len(FEATURES)))
    perm = list(np.random.default_rng(0).permutation(names))
    folds = [sorted(perm[i :: a.folds]) for i in range(a.folds)]
    methods = method_list(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "folds_seqs": folds}, indent=1))
    uniform_stats([tabs[s] for s in names]).to_csv(out / "uniform_stats.csv", index=False)

    for m in methods:
        tag = m["name"].replace(":", "_")
        sc = []
        for f in range(a.folds):  # each clip scored by a model that never saw it
            tr = [tabs[s] for g in range(a.folds) if g != f for s in folds[g]]
            sc += scores_for(m, tr, [tabs[s] for s in folds[f]], a, cols)[1]
        trigger_stats(sc, thetas_for([s for _, s in sc]), a.gmax).to_csv(
            out / f"stats_cv36_{tag}.csv", index=False
        )
        _, sc = scores_for(m, [tabs[s] for s in train], [tabs[s] for s in val], a, cols)
        trigger_stats(sc, thetas_for([s for _, s in sc]), a.gmax).to_csv(
            out / f"stats_val8_{tag}.csv", index=False
        )
        print(f"done: {m['name']}", flush=True)
        if a.export == m["name"] and m["kind"] == "hgb":
            model, _ = train_model(m, [tabs[s] for s in names], a, cols)
            TreeEnsemble.from_sklearn(model, [FEATURES[c] for c in cols]).save(
                out / f"model_{tag}.npz"
            )

    from sched_report import report

    report(out, a.davis, a.tables, a.n_boot)


if __name__ == "__main__":
    main()
