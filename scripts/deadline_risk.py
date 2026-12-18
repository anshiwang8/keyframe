"""Fit a single compact model to decide both whether to refresh and whether to wait.

The regression target is IoU(fresh) - IoU(old chain) **on this frame**.
The call threshold sets cadence; the second, higher one reserves synchronous
calls for a budget of high-risk frames. Compare against raw motion urgency.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from keyframe_lab.schedule import Table, TreeEnsemble
from keyframe_lab.thumbnail import NAMES
from scripts.deadline_train import closest, observations, scored, simulate, sweep, train
from scripts.sched_live_check import clips


def evaluate(data, tau, variant, threshold):
    runs = [simulate(tab, x, y, tau, variant, threshold, risks=y) for tab, x, y in data]
    scores = np.concatenate([r[2] for r in runs])
    return dict(
        urgent=float(threshold),
        blocks=sum(r[3] for r in runs),
        iou=float(scores.mean()),
        p10=float(np.quantile(scores, 0.1)),
    )


def calibrate(data, variant, rate):
    row = closest(sweep(data, variant), rate)
    tau = row["tau"]
    triggered = []
    for t, x, y in data:
        keys, *_ = simulate(t, x, y, tau, variant)
        triggered.extend(y[i, j - i] for i, j in zip(keys, keys[1:]))
    # Fraction of *all* frames on which a synchronous call is affordable.
    settings = []
    for q in np.unique(np.quantile(triggered, np.linspace(0, 1, 81))):
        settings.append(evaluate(data, tau, variant, q))
    for percent in (7, 12, 18):
        budget = row["frames"] * percent / 100
        row[f"risk{percent}"] = min(settings, key=lambda r: abs(r["blocks"] - budget))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/deadline/v3"))
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    names, _ = clips()
    data = []
    for seq in names:
        tab = Table.load(Path("runs/sched/tables") / f"{seq}.npz")
        data.append((tab, observations(tab, Path("runs/deadline/thumbnails"))))
    cv = []
    folds = np.random.default_rng(0).permutation(len(data)) % 4
    for i in range(4):
        model = train([r for j, r in enumerate(data) if folds[j] != i], "risk")
        cv.extend(scored(model, [r for j, r in enumerate(data) if folds[j] == i]))
    model = train(data, "risk")
    TreeEnsemble.from_sklearn(model, NAMES).save(a.out / "risk.npz")
    fit = list(scored(model, data, verify=True))
    candidates = []
    for variant, rate in (("guarded", 0.30), ("anticipate", 0.34), ("anticipate", 0.365)):
        row = dict(
            kind="risk",
            variant=variant,
            rate=rate,
            cv=calibrate(cv, variant, rate),
            fit=calibrate(fit, variant, rate),
        )
        print(row, flush=True)
        candidates.append(row)
    (a.out / "training.json").write_text(
        json.dumps(dict(train=names, gap=12, folds=folds.tolist(), candidates=candidates), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
