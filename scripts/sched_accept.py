"""Keyframe acceptance: keep the fixed-N schedule, but decide at each call whether to use the
new detection or keep carrying the current mask. Same detector calls as uniform N.

The oracle (sched_oracle.py, "reject bad detections") showed that at N=3 about +0.015 IoU
comes from refusing detections that are worse than the carried mask. Here a model predicts,
from cheap signals available at the keyframe, whether accepting beats continuing:
- the chain's own trigger features at t (feats[k, d]),
- agreement of the carried output with the new detection (IoU),
- the detection's area, how much snapping moved it, its area relative to the chain's.
Live this needs the chain stepped to t on keyframe frames (one extra warp + refine).

Target: IoU gained over the next h frames by accepting (restarting the chain at t) instead of
continuing from k, from DAVIS labels or, label-free, from agreement with later detections.
The gate accepts when the prediction > theta; theta = 0 is the natural operating point.
Retries are off in both arms (the gate could absorb them). 6-fold CV grouped by clip and
train28 -> val8, as in sched_train.py.

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/sched_accept.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from keyframe_lab.davis import split  # noqa: E402
from keyframe_lab.schedule import FEATURES, Table, score_keys  # noqa: E402
from sched_train import fit, load_tables  # noqa: E402

IX = {f: i for i, f in enumerate(FEATURES)}
EXTRA = ["agree_det", "det_area_frac", "det_snap", "det_vs_chain_area", "det_empty"]


def accept_features(tab: Table, k: int, d: int) -> np.ndarray:
    """Features at a scheduled call t = k + d with the chain from k."""
    t = k + d
    f = tab.feats[k, d]
    nxt = tab.feats[t, 1] if t + 1 < tab.T else None  # the keyframe-level features of t
    det_area = float(nxt[IX["key_area_frac"]]) if nxt is not None else 0.0
    det_snap = float(nxt[IX["key_snap"]]) if nxt is not None else 0.0
    chain_area = float(f[IX["area_ratio"]] * f[IX["key_area_frac"]])
    extra = [
        float(tab.agree[k, d]),
        det_area,
        det_snap,
        det_area / chain_area if chain_area > 0 else (0.0 if det_area == 0 else 10.0),
        float(not tab.key_nonempty[t]),
    ]
    return np.concatenate([f, np.asarray(extra, np.float32)])


def rewards(tab: Table, metric: str):
    T = tab.T
    if metric == "iou":
        rk = np.where(tab.scored, np.nan_to_num(tab.key_iou), 0.0)
        rc = np.where(np.isnan(tab.iou), 0.0, tab.iou)
    else:
        rk = np.ones(T)
        rc = np.where(np.isnan(tab.agree), 0.0, tab.agree)
    rc = rc.copy()
    rc[:, 0] = rk
    return rk, rc


_RC: dict = {}


def gain(tab: Table, k: int, d: int, h: int, metric: str) -> float:
    """IoU over frames t..t+h-1: restart at t minus continue from k (capped at G)."""
    key = (tab.seq, metric)
    if key not in _RC:
        _RC[key] = rewards(tab, metric)[1]
    rc = _RC[key]
    t, g = k + d, 0.0
    for j in range(h):
        if t + j >= tab.T or d + j > tab.G:
            break
        g += rc[t, j] - rc[k, d + j]
    return g


def train_rows(tabs, n, h, metric):
    X, y = [], []
    for tab in tabs:
        for k in range(tab.T):
            for d in range(1, tab.G - n + 1):
                if k + d >= tab.T:
                    break
                X.append(accept_features(tab, k, d))
                y.append(gain(tab, k, d, h, metric))
    return np.asarray(X), np.asarray(y)


def run_gate(tab: Table, n: int, decide) -> tuple[list[int], int]:
    """Fixed-N calls; decide(k, d) -> accept. Forced accept when the chain would run out."""
    keys, k, calls = [0], 0, 1
    for t in range(n, tab.T, n):
        calls += 1
        d = t - k
        if d + n > tab.G or decide(k, d):
            keys.append(t)
            k = t
    return keys, calls


def stats(tabs, n, decide_for):
    rows = []
    for tab in tabs:
        keys, calls = run_gate(tab, n, decide_for(tab))
        r = score_keys(tab, keys)
        rows.append(
            {
                "seq": tab.seq,
                "iou_sum": r.ious.sum(),
                "scored": r.ious.size,
                "calls": calls,
                "accepted": len(keys),
                "frames": tab.T,
            }
        )
    return pd.DataFrame(rows)


def pooled(df):
    return df.iou_sum.sum() / df.scored.sum()


def boot_delta(a: pd.DataFrame, b: pd.DataFrame, n_boot=2000, seed=0):
    a = a.set_index("seq")
    b = b.set_index("seq").loc[a.index]
    sa, na = a.iou_sum.to_numpy(), a.scored.to_numpy()
    sb, nb = b.iou_sum.to_numpy(), b.scored.to_numpy()
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.choice(len(a), len(a)), minlength=len(a)) for _ in range(n_boot)])
    d = (W @ sa) / (W @ na) - (W @ sb) / (W @ nb)
    return np.quantile(d, [0.05, 0.95])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tables", default="runs/sched/tables")
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--out", default="runs/sched/accept")
    p.add_argument("--n", nargs="*", type=int, default=[3, 4, 6])
    p.add_argument("--folds", type=int, default=6)
    a = p.parse_args()
    tabs = load_tables(a.tables)
    names = sorted(tabs)
    val = sorted(set(names) & set(split(a.davis, "val")))
    train = sorted(set(names) - set(val))
    perm = list(np.random.default_rng(0).permutation(names))
    folds = [sorted(perm[i :: a.folds]) for i in range(a.folds)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = list(range(len(FEATURES) + len(EXTRA)))
    res = []
    for n in a.n:
        base_all = stats([tabs[s] for s in names], n, lambda tab: lambda k, d: True)
        # reference: accept iff the GT gain over the next n frames is positive (myopic oracle)
        oracle = stats(
            [tabs[s] for s in names], n, lambda tab: lambda k, d: gain(tab, k, d, n, "iou") > 0
        )
        thetas = (0.0, 0.02, 0.05)
        for metric in ("iou", "agree"):
            cv_models = []
            for f in range(a.folds):
                tr = [tabs[s] for g in range(a.folds) if g != f for s in folds[g]]
                cv_models.append(fit("hgb", *train_rows(tr, n, n, metric), cols))
            val_model = fit("hgb", *train_rows([tabs[s] for s in train], n, n, metric), cols)

            def gate(model, theta):
                def decide_for(tab):
                    return lambda k, d: model.predict(accept_features(tab, k, d)[None])[0] > theta

                return decide_for

            for theta in thetas:
                cv = pd.concat(
                    [
                        stats([tabs[s] for s in folds[f]], n, gate(cv_models[f], theta))
                        for f in range(a.folds)
                    ]
                )
                vs = stats([tabs[s] for s in val], n, gate(val_model, theta))
                bv = base_all[base_all.seq.isin(val)]
                for name, st, b in (("cv36", cv, base_all), ("val8", vs, bv)):
                    lo, hi = boot_delta(st, b)
                    res.append(
                        {
                            "N": n,
                            "target": metric,
                            "theta": theta,
                            "set": name,
                            "gate_iou": pooled(st),
                            "uniform_iou": pooled(b),
                            "delta": pooled(st) - pooled(b),
                            "ci90": f"[{lo:+.4f}, {hi:+.4f}]",
                            "reject_frac": 1 - st.accepted.sum() / st.calls.sum(),
                        }
                    )
                print(res[-2], "\n", res[-1], flush=True)
        ob = oracle[oracle.seq.isin(val)]
        res.append(
            {
                "N": n,
                "target": "oracle_h",
                "theta": 0,
                "set": "all36",
                "gate_iou": pooled(oracle),
                "uniform_iou": pooled(base_all),
                "delta": pooled(oracle) - pooled(base_all),
                "reject_frac": 1 - oracle.accepted.sum() / oracle.calls.sum(),
            }
        )
        res.append(
            {
                "N": n,
                "target": "oracle_h",
                "theta": 0,
                "set": "val8",
                "gate_iou": pooled(ob),
                "uniform_iou": pooled(base_all[base_all.seq.isin(val)]),
                "delta": pooled(ob) - pooled(base_all[base_all.seq.isin(val)]),
                "reject_frac": 1 - ob.accepted.sum() / ob.calls.sum(),
            }
        )
    df = pd.DataFrame(res)
    df.to_csv(out / "results.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
