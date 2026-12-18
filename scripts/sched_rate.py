"""Label-free keyframe rate control: let each scene's observed drift set the next gap.

At every keyframe k the chain from the previous keyframe k' is compared with the fresh
detection: e = 1 - IoU(chain output at k, detection at k), the drift accumulated over
g = k - k' frames. A per-frame rate r = e / g^p is smoothed across segments (EMA, weight
beta on the old estimate) and the next keyframe fires when d^p * r >= tau. tau sets the
budget. Nothing is trained and no labels are used: it only needs the detector's own masks,
so it would run on any video. Live, it costs one extra warp on keyframe frames (the chain is
stepped to t before comparing).

Hyperparameters (beta, p, first gap) are chosen on the 28 DAVIS-train clips by calls saved
at uniform N=3's IoU, then reported on the 8 DAVIS-val clips and on all 36.

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/sched_rate.py
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from keyframe_lab.davis import split  # noqa: E402
from keyframe_lab.schedule import Table, replay  # noqa: E402
from sched_report import compare, curve_df  # noqa: E402
from sched_train import clip_stats, load_tables, uniform_stats  # noqa: E402

TAUS = [0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3]
TAUS += [0.4, 0.5]


class DriftRate:
    """trigger(k, d, keys) for `replay(..., history=True)`."""

    def __init__(self, tab: Table, tau, beta=0.5, p=1.0, first_gap=3, floor=1e-4):
        self.tab, self.tau, self.beta, self.p = tab, tau, beta, p
        self.first_gap, self.floor = first_gap, floor
        self._n, self._r = 0, None  # number of keys already folded into the estimate

    def _update(self, keys):
        for i in range(max(1, self._n), len(keys)):
            a, b = keys[i - 1], keys[i]
            g = b - a
            if g > self.tab.G:
                continue
            e = 1.0 - float(self.tab.agree[a, g])
            r = max(e, 0.0) / g**self.p
            self._r = r if self._r is None else self.beta * self._r + (1 - self.beta) * r
        self._n = len(keys)

    def __call__(self, k, d, keys):
        if len(keys) != self._n:
            self._update(keys)
        if self._r is None:
            return d >= self.first_gap
        return d**self.p * max(self._r, self.floor) >= self.tau


def rate_stats(tabs, gmax, **kw):
    out = []
    for t in tabs:
        for tau in TAUS:
            r = replay(t, n=gmax, trigger=DriftRate(t, tau, **kw), history=True)
            out.append({"seq": t.seq, "param": tau, **clip_stats(r)})
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tables", default="runs/sched/tables")
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--out", default="runs/sched/rate")
    p.add_argument("--gmax", type=int, default=12)
    a = p.parse_args()
    tabs = load_tables(a.tables)
    names = sorted(tabs)
    val = sorted(set(names) & set(split(a.davis, "val")))
    train = sorted(set(names) - set(val))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    uni = uniform_stats([tabs[s] for s in names])

    grid = list(itertools.product([0.0, 0.3, 0.5, 0.7, 0.85], [1.0, 1.5], [2, 3, 4]))
    sel = []
    for beta, pw, fg in grid:
        st = rate_stats([tabs[s] for s in train], a.gmax, beta=beta, p=pw, first_gap=fg)
        r = compare(uni[uni.seq.isin(train)], st, train, n_boot=0)
        sel.append({"beta": beta, "p": pw, "first_gap": fg, **r})
        print(
            f"train beta={beta} p={pw} fg={fg}: saved@N3 {r['saved@N3']:.3f} "
            f"d@1/3 {r['d@1/3']:+.4f} d@1/4 {r['d@1/4']:+.4f}",
            flush=True,
        )
    sel = pd.DataFrame(sel)
    sel.to_csv(out / "selection_train.csv", index=False)
    best = sel.sort_values("saved@N3", ascending=False).iloc[0]
    kw = dict(beta=float(best.beta), p=float(best.p), first_gap=int(best.first_gap))
    print(f"selected on train: {kw}")
    rows = []
    for name, seqs in (("val8", val), ("all36", names), ("train28", train)):
        st = rate_stats([tabs[s] for s in seqs], a.gmax, **kw)
        st.to_csv(out / f"stats_{name}.csv", index=False)
        r = compare(uni[uni.seq.isin(seqs)], st, seqs)
        rows.append({"set": name, **kw, **r})
        curve_df(st).to_csv(out / f"curve_{name}.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    show = ["set", "d@1/3", "d@1/3 ci", "d@1/6", "d@1/6 ci", "saved@N3", "saved@N3 ci"]
    show += ["saved@N6", "saved@N6 ci"]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(res[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
