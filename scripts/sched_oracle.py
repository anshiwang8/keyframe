"""How much could *any* keyframe scheduler gain over a fixed N? Oracle analysis on tables.

All curves are IoU vs DAVIS (frame-weighted over scored frames) against the fraction of
frames with a detector call. Retries count as calls.

- uniform: fixed or fractional N with the shipped retry rule (the baseline family).
- oracle_global: DP with one call price lambda across all clips (calls go to the clips and
  frames where they help most). Uses ground truth, so it is an upper bound.
- oracle_clip_budget: DP with each clip's call count fixed to uniform N's (placement only).
- best_n_per_clip: each clip picks one uniform N (rate adaptation only), lambda across clips.
- oracle_agree: DP that only sees agreement with the detector (no labels) to place calls,
  scored against ground truth: what a label-free target could reach.

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/sched_oracle.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from keyframe_lab.davis import split
from keyframe_lab.schedule import Table, dp_budget, dp_lagrange, pooled, replay, score_keys

N_GRID = [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 10, 12, 16, 20, 24]
LAMBDAS = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
LAMBDAS += [1.5, 2.0, 3.0, 5.0]


def load_tables(root):
    return {p.stem: Table.load(p) for p in sorted(Path(root).glob("*.npz"))}


def frontier(df):
    """Upper-left Pareto frontier (fewer calls, higher IoU), sorted by call_frac."""
    d = df.sort_values(["call_frac", "iou"], ascending=[True, False])
    best, keep = -np.inf, []
    for i, r in d.iterrows():
        if r.iou > best:
            keep.append(i)
            best = r.iou
    return d.loc[keep]


def at_calls(df, x):
    f = frontier(df)
    return float(np.interp(x, f.call_frac, f.iou, left=np.nan, right=np.nan))


def calls_for(df, y):
    f = frontier(df)
    if y > f.iou.max() or y < f.iou.min():
        return np.nan
    return float(np.interp(y, f.iou, f.call_frac))


def curves(tabs, seqs, G):
    sub = [tabs[s] for s in seqs]
    rows = []
    cands = [[replay(t, n) for n in N_GRID if n <= G] for t in sub]
    for n in N_GRID:
        if n > G:
            continue
        rows.append({"method": "uniform", "param": n, **pooled([replay(t, n) for t in sub])})
        rows.append(
            {
                "method": "uniform_noretry",
                "param": n,
                **pooled([replay(t, n, retry_empty=False) for t in sub]),
            }
        )
    for lam in LAMBDAS:
        rep = [score_keys(t, dp_lagrange(t, lam)[0]) for t in sub]
        rows.append({"method": "oracle_global", "param": lam, **pooled(rep)})
        rep = [score_keys(t, dp_lagrange(t, lam, metric="agree")[0]) for t in sub]
        rows.append({"method": "oracle_agree", "param": lam, **pooled(rep)})
        # best uniform N per clip under the same price
        pick = []
        for cs in cands:
            vals = [c.ious.sum() - lam * c.calls for c in cs]
            pick.append(cs[int(np.argmax(vals))])
        rows.append({"method": "best_n_per_clip", "param": lam, **pooled(pick)})
    for n in (2, 3, 4, 6):
        rep = []
        for t in sub:
            b = replay(t, n).calls
            keys, _ = dp_budget(t, b)
            rep.append(score_keys(t, keys))
        rows.append({"method": "oracle_clip_budget", "param": n, **pooled(rep)})
        # acceptance oracle: same calls as uniform N (no retry), but each detection may be
        # rejected and the chain continued instead. Isolates "avoid bad detections".
        rep, calls = [], 0
        for t in sub:
            sched = np.zeros(t.T, bool)
            sched[::n] = True
            keys, _ = dp_lagrange(t, 0.0, allowed=sched)
            r = score_keys(t, keys)
            calls += int(sched.sum())
            rep.append(r)
        row = pooled(rep)
        row.update(calls=calls, call_frac=calls / row["frames"])
        rows.append({"method": "oracle_accept", "param": n, **row})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tables", default="runs/sched/tables")
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--out", default="runs/sched/oracle")
    p.add_argument("--plot", default="docs/sched/oracle.png")
    a = p.parse_args()
    tabs = load_tables(a.tables)
    G = next(iter(tabs.values())).G
    val = sorted(set(tabs) & set(split(a.davis, "val")))
    train = sorted(set(tabs) - set(val))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allc = []
    for name, seqs in (("val", val), ("train", train), ("all", sorted(tabs))):
        c = curves(tabs, seqs, G)
        c.insert(0, "set", name)
        allc.append(c)
    df = pd.concat(allc, ignore_index=True)
    df.to_csv(out / "curves.csv", index=False)

    lines = []
    for name in ("val", "train", "all"):
        d = df[df.set == name]
        u = d[d.method == "uniform"]
        u3 = u[u.param == 3].iloc[0]
        lines.append(
            f"\n== {name}: uniform N=3 (with retry): IoU {u3.iou:.4f}, calls {u3.call_frac:.3f}"
        )
        for x in (1 / 2, 1 / 3, 1 / 4, 1 / 6, 1 / 8):
            row = f"  calls {x:.3f}: uniform {at_calls(u, x):.4f}"
            for m in ("oracle_global", "oracle_agree", "best_n_per_clip"):
                row += f" | {m} {at_calls(d[d.method == m], x):.4f}"
            lines.append(row)
        for m in ("oracle_global", "oracle_agree", "best_n_per_clip"):
            x = calls_for(d[d.method == m], u3.iou)
            lines.append(
                f"  {m}: calls to match uniform N=3 IoU: {x:.3f} "
                f"({100 * (1 - x / u3.call_frac):.0f}% fewer)"
            )
        cb = d[d.method == "oracle_clip_budget"]
        for _, r in cb.iterrows():
            ur = u[u.param == r.param].iloc[0]
            lines.append(
                f"  same calls per clip as N={r.param:g}: oracle {r.iou:.4f} vs uniform "
                f"{ur.iou:.4f} ({r.iou - ur.iou:+.4f}), p10 {r.p10:.3f} vs {ur.p10:.3f}"
            )
        un = d[d.method == "uniform_noretry"]
        for _, r in d[d.method == "oracle_accept"].iterrows():
            ur = un[un.param == r.param].iloc[0]
            lines.append(
                f"  uniform N={r.param:g} calls, reject bad detections (oracle): {r.iou:.4f} vs "
                f"{ur.iou:.4f} ({r.iou - ur.iou:+.4f}); no retries in either"
            )
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    style = {
        "uniform": ("k", "o", "fixed / fractional N (shipped rule)"),
        "best_n_per_clip": ("tab:green", "s", "oracle: best fixed N per clip"),
        "oracle_agree": ("tab:orange", "^", "oracle: placement from detector agreement"),
        "oracle_global": ("tab:red", "D", "oracle: placement from ground truth"),
    }
    for ax, name in zip(axes, ("val", "all")):
        d = df[df.set == name]
        for m, (c, mk, lab) in style.items():
            f = frontier(d[d.method == m])
            f = f[(f.call_frac >= 0.04) & (f.call_frac <= 0.6)]
            ax.plot(f.call_frac, f.iou, color=c, marker=mk, ms=4, lw=1.4, label=lab)
        u3 = d[(d.method == "uniform") & (d.param == 3)].iloc[0]
        ax.axvline(u3.call_frac, color="0.7", lw=0.8, ls="--")
        ax.set_xlabel("detector calls / frame")
        ax.set_title(f"{name} clips ({len(val) if name == 'val' else len(tabs)})")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean IoU vs DAVIS (frame-weighted)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Headroom for keyframe scheduling (dashed: shipped N=3)")
    fig.tight_layout()
    Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.plot, dpi=130)


if __name__ == "__main__":
    main()
