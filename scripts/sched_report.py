"""Compare trigger curves with fixed N from per-clip stats CSVs (sched_train.py / sched_rate.py).

Each stats CSV has one row per (seq, param) with iou_sum, scored, calls, frames. Pooled
curves are frame-weighted; a clip bootstrap (vectorized) gives 90% intervals for
- the IoU difference at matched calls per frame (interpolated on both Pareto frontiers), and
- the fraction of calls saved at the IoU uniform N reaches (N = 3, 4, 6, 8).

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/sched_report.py runs/sched/train_g16m_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

X_MARKS = [1 / 2, 1 / 3, 1 / 4, 1 / 6, 1 / 8]
N_MARKS = [3, 4, 6, 8]


def matrices(stats: pd.DataFrame, seqs):
    """-> params, and (n_params, n_seqs) arrays of iou_sum, scored, calls, frames."""
    params = np.sort(stats.param.unique())
    out = {}
    for c in ("iou_sum", "scored", "calls", "frames"):
        p = stats.pivot_table(index="param", columns="seq", values=c, aggfunc="sum")
        out[c] = p.reindex(index=params, columns=seqs).to_numpy(float)
    return params, out


def pooled(m, w):
    """w: (B, n_seqs) clip weights -> (B, n_params) call_frac and iou."""
    calls = w @ m["calls"].T
    frames = w @ m["frames"].T
    iou = (w @ m["iou_sum"].T) / np.maximum(w @ m["scored"].T, 1)
    return calls / frames, iou


def frontier(x, y):
    o = np.lexsort((-y, x))
    x, y = x[o], y[o]
    keep = y > np.concatenate([[-np.inf], np.maximum.accumulate(y)[:-1]])
    return x[keep], y[keep]


def at(x, y, x0):
    fx, fy = frontier(x, y)
    return np.interp(x0, fx, fy, left=np.nan, right=np.nan)


def calls_for(x, y, y0):
    fx, fy = frontier(x, y)
    if not (fy.min() <= y0 <= fy.max()):
        return np.nan
    return float(np.interp(y0, fy, fx))


def measure(ux, uy, tx, ty, uparams):
    r = {}
    for x0 in X_MARKS:
        r[f"d@1/{round(1 / x0)}"] = at(tx, ty, x0) - at(ux, uy, x0)
    for n in N_MARKS:
        i = int(np.argmin(np.abs(uparams - n)))
        c = calls_for(tx, ty, uy[i])
        r[f"saved@N{n}"] = 1 - c / ux[i] if c == c else np.nan
    return r


def compare(uni, trig, seqs, n_boot=2000, seed=0):
    up, um = matrices(uni, seqs)
    _, tm = matrices(trig, seqs)
    ones = np.ones((1, len(seqs)))
    ux, uy = pooled(um, ones)
    tx, ty = pooled(tm, ones)
    point = measure(ux[0], uy[0], tx[0], ty[0], up)
    if not n_boot:
        return point
    rng = np.random.default_rng(seed)
    W = np.stack(
        [np.bincount(rng.choice(len(seqs), len(seqs)), minlength=len(seqs)) for _ in range(n_boot)]
    ).astype(float)
    ux, uy = pooled(um, W)
    tx, ty = pooled(tm, W)
    boots = pd.DataFrame([measure(ux[b], uy[b], tx[b], ty[b], up) for b in range(n_boot)])
    out = {}
    for k, v in point.items():
        lo, hi = np.nanquantile(boots[k], [0.05, 0.95]) if boots[k].notna().any() else (np.nan,) * 2
        out[k] = v
        out[k + " ci"] = f"[{lo:+.3f}, {hi:+.3f}]"
    return out


def curve_df(stats: pd.DataFrame) -> pd.DataFrame:
    """Pooled (frame-weighted) curve, one row per param."""
    g = stats.groupby("param")[["iou_sum", "scored", "calls", "frames"]].sum()
    return pd.DataFrame(
        {"call_frac": g.calls / g.frames, "iou": g.iou_sum / g.scored.clip(lower=1)}
    ).reset_index()


SHOW = ("d@1/3", "d@1/6", "saved@N3", "saved@N6", "saved@N8")


def report(run, davis="data/DAVIS", tables="runs/sched/tables", n_boot=2000, show=SHOW):
    """Compare every stats_<set>_<method>.csv in `run` with uniform N on the same clips."""
    from keyframe_lab.davis import split

    run = Path(run)
    if (run / "uniform_stats.csv").exists():
        uni_all = pd.read_csv(run / "uniform_stats.csv")
    else:  # the training run writes it last; recompute from the tables
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from sched_train import load_tables, uniform_stats

        tabs = load_tables(tables)
        uni_all = uniform_stats([tabs[s] for s in sorted(tabs)])
    val = set(split(davis, "val"))
    rows = []
    for f in sorted(run.glob("stats_*.csv")):
        st = pd.read_csv(f)
        name = f.stem.removeprefix("stats_")
        setname, method = name.split("_", 1) if "_" in name else ("?", name)
        seqs = sorted(st.seq.unique())
        if setname == "val8" and not set(seqs) <= val:
            raise ValueError(f"{f.name}: non-val clips in a val8 file")
        r = compare(uni_all[uni_all.seq.isin(seqs)], st, seqs, n_boot)
        rows.append({"set": setname, "method": method, **r})
    res = pd.DataFrame(rows).sort_values(["set", "method"])
    res.to_csv(run / "report.csv", index=False)
    cols = ["set", "method"] + [c for c in res.columns if c.startswith(show)]
    with pd.option_context(
        "display.width", 300, "display.max_columns", 30, "display.max_colwidth", 30
    ):
        print(res[cols].round(4).to_string(index=False))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--tables", default="runs/sched/tables")
    a = p.parse_args()
    report(a.run_dir, a.davis, a.tables, a.n_boot)


if __name__ == "__main__":
    main()
