"""Train compact pre-warp schedulers, compare on grouped train folds and freeze thresholds."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir
from keyframe_lab.schedule import Table, TreeEnsemble, dp_advantage, gain_targets
from keyframe_lab.thumbnail import NAMES, Scene, motion, should_fire, small_mask, thumbnail
from keyframe_lab.video import load_frames
from scripts.sched_live_check import clips

GAP = 12
HEAVY = "yolo11m-seg_288x512_int8_npu@npu"
LEAN_RATE = 0.25
PRICE_HI = 2.0
PRICE_ITERS = 24


def observations(tab, root):
    path = root / f"{tab.seq}.npy"
    if path.exists():
        return np.load(path)
    raw = MaskCache.load(Path("runs/davis") / tab.seq / f"{HEAVY}.npz").masks
    imgs = [
        thumbnail(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        for f in load_frames(str(jpeg_dir("data/DAVIS", tab.seq)))
    ]
    assert len(imgs) == len(raw) == tab.T
    x = np.zeros((tab.T, GAP + 1, len(NAMES)), np.float32)
    for k, img in enumerate(imgs):
        fx = Scene(img, small_mask(raw[k].astype(np.uint8), img.shape))
        for d in range(1, min(GAP + 1, tab.T - k)):
            x[k, d] = fx.features(imgs[k + d], imgs[k + d - 1], d)
    np.save(path, x)
    return x


def delayed_advantage(tab, price=0.10):
    """Advantage of starting a one-frame-late detection now.

    Both choices emit the old chain on this frame. A fire changes the next
    frame's anchor to t, while a wait advances the age of the old chain.
    """
    value = np.zeros((tab.T + 1, GAP + 1))
    y = np.full_like(tab.iou, np.nan)
    for t in reversed(range(1, tab.T)):
        for d in range(1, min(t, GAP) + 1):
            fire = value[t + 1, 1] - price
            if d == GAP:
                future = fire
            else:
                wait = value[t + 1, d + 1]
                y[t - d, d] = fire - wait
                future = max(fire, wait)
            value[t, d] = tab.iou[t - d, d] + future
    return y


def oracle_calls(tab, price):
    """Frames on which the `delayed_advantage` oracle calls the detector at this price.

    Frame 0 always calls. Afterwards it fires on a strictly positive advantage or at
    age GAP. No retries and no guards: those enter when the score threshold is fitted.
    """
    adv = delayed_advantage(tab, price)
    keys = [0]
    for t in range(1, tab.T):
        d = t - keys[-1]
        if d >= GAP or adv[keys[-1], d] > 0:
            keys.append(t)
    return keys


def fit_oracle_price(tabs, target=LEAN_RATE):
    """Bisect the price of one call until the oracle spends `target` calls per frame.

    The rate falls in steps as the price rises, so keep the visited price with the
    smallest error rather than the last midpoint. Returns (price, rate).
    """
    frames = sum(t.T for t in tabs)
    lo, hi = 0.0, PRICE_HI
    seen = []
    for _ in range(PRICE_ITERS):
        mid = (lo + hi) / 2
        rate = sum(len(oracle_calls(t, mid)) for t in tabs) / frames
        seen.append((mid, rate))
        if rate > target:
            lo = mid
        else:
            hi = mid
    return min(seen, key=lambda p: abs(p[1] - target))


def train(data, kind, price=None):
    xx, yy = [], []
    for tab, x in data:
        if kind == "agree":
            y = dp_advantage(tab, 0.2, GAP, "agree")
        elif kind == "iou":
            y = dp_advantage(tab, 0.12, GAP, "iou")
        elif kind == "delayed":
            y = delayed_advantage(tab, 0.10 if price is None else price)
        elif kind == "risk":
            # The current-frame advantage of blocking rather than deferring.
            y = gain_targets(tab, 1, "iou")
        else:
            y = gain_targets(tab, 3, "agree")
        y = y[:, :GAP]
        ok = np.isfinite(y)
        xx.append(x[:, :GAP][ok])
        yy.append(y[ok])
    model = HistGradientBoostingRegressor(
        max_iter=24,
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=60,
        learning_rate=0.15,
        l2_regularization=0.5,
        early_stopping=False,
        monotonic_cst=[1] + [0] * (len(NAMES) - 1),
        random_state=0,
    )
    model.fit(np.concatenate(xx), np.concatenate(yy))
    return model


def scored(model, data, verify=False):
    tree = TreeEnsemble.from_sklearn(model, NAMES)
    for t, x in data:
        flat = x.reshape(-1, len(NAMES))
        y = model.predict(flat)
        if verify:
            np.testing.assert_allclose(y, tree.predict(flat), atol=1e-12, rtol=0)
        yield t, x, y.reshape(x.shape[:2])


def simulate(tab, x, scores, tau, variant, urgent=None, risks=None, gap=GAP):
    """Synchronous and one-frame-deferred scores for exactly the same calls.

    A pre-warp refresh observes the previous mask, not the current frame's warp.
    On a deferred call the *old chain* produces this output and the new detection
    is the anchor for the next frame. First/lost-mask/retry calls block.
    """
    keys, sync, late = [], [], []
    last = due = 0
    retry = False
    blocks = 0
    for t in range(tab.T):
        d = t - last
        asked = not retry and t < due
        fire = not asked or should_fire(x[last, d], scores[last, d], tau, variant)
        if fire:
            prev = t > 0 and tab.nonempty[last, d - 1]
            signal = motion(x[last, d]) if risks is None else risks[last, d]
            block = retry or not prev or (asked and urgent is not None and signal >= urgent)
            blocks += int(block)
            keys.append(t)
            late.append(tab.key_iou[t] if block else tab.iou[last, d])
            sync.append(tab.key_iou[t])
            last = t
            if not retry:
                due = t + gap
            retry = bool(not retry and prev and not tab.key_nonempty[t])
        else:
            sync.append(tab.iou[last, d])
            late.append(tab.iou[last, d])
    return keys, sync, late, blocks


def summary(data, tau, variant, urgent=None):
    return pooled([simulate(*row, tau, variant, urgent) for row in data], tau)


def pooled(runs, tau):
    s, a = (np.concatenate([r[i] for r in runs]) for i in (1, 2))
    return dict(
        tau=None if tau is None else float(tau),
        calls=sum(len(r[0]) for r in runs),
        frames=len(s),
        blocks=sum(r[3] for r in runs),
        sync=float(s.mean()),
        deferred=float(a.mean()),
        sync_p10=float(np.quantile(s, 0.1)),
        deferred_p10=float(np.quantile(a, 0.1)),
    )


def sweep(data, variant):
    scores = np.concatenate([s[x[:, :, 0] > 0] for _, x, s in data])
    grid = np.unique(np.quantile(scores, np.linspace(0, 1, 81)))
    return [summary(data, q, variant) for q in grid]


def closest(rows, rate):
    return min(rows, key=lambda r: abs(r["calls"] / r["frames"] - rate))


def refine(rows, data, variant, rate):
    """Densify the threshold grid around the closest point until the rate is within 1 pp.

    Calls are not monotonic in tau (a different decision resets the chain), so a
    denser grid is searched directly rather than interpolated or bisected.
    """
    best = closest(rows, rate)
    for _ in range(3):
        if abs(best["calls"] / best["frames"] - rate) <= 0.01:
            break
        step = (rows[-1]["tau"] - rows[0]["tau"]) / len(rows)
        grid = np.linspace(best["tau"] - step, best["tau"] + step, 21)
        rows = sorted(rows + [summary(data, q, variant) for q in grid], key=lambda r: r["tau"])
        best = closest(rows, rate)
    return best


def fit_lean(data, folds, out, rate=LEAN_RATE, variant="guarded"):
    """Delay-aware model at a lean budget, plus the undelayed target as a CV control.

    Nested CV: the call price, the model and the threshold of each fold use only that
    fold's training clips; its held-out clips are then replayed once at that threshold.
    So the held-out call rate may miss `rate`, as it can in deployment.
    """
    rows = []
    for kind in ("delayed", "iou"):
        runs, fitted_folds = [], []
        for i in range(4):
            part = [r for j, r in enumerate(data) if folds[j] != i]
            hold = [r for j, r in enumerate(data) if folds[j] == i]
            price = fit_oracle_price([t for t, _ in part])[0] if kind == "delayed" else None
            model = train(part, kind, price)
            fitted = list(scored(model, part))
            tau = refine(sweep(fitted, variant), fitted, variant, rate)["tau"]
            runs += [simulate(*row, tau, variant) for row in scored(model, hold)]
            fitted_folds.append(dict(price=price, tau=tau))
        row = dict(kind=kind, variant=variant, rate=rate, cv=pooled(runs, None))
        row["cv_folds"] = fitted_folds
        print(kind, "nested CV", row["cv"], flush=True)
        rows.append(row)
    price, oracle_rate = fit_oracle_price([t for t, _ in data])
    model = train(data, "delayed", price)
    TreeEnsemble.from_sklearn(model, NAMES).save(out / "delayed.npz")
    fitted = list(scored(model, data, verify=True))
    fit = refine(sweep(fitted, variant), fitted, variant, rate)
    rows[0].update(price=price, oracle_rate=oracle_rate, fit=fit)
    print("price", round(price, 5), "oracle rate", round(oracle_rate, 5), "fit", fit, flush=True)
    return rows


def fit_candidates(data, folds, out, anticipate):
    """Original v1/v2 sweep: every kind, variant and target rate on the fixed grid."""
    rates = (0.30, 0.33, 0.36) if anticipate else (0.21, 0.25, 0.30)
    kinds = ("delayed", "iou") if anticipate else ("agree", "iou", "gain3")
    rows = []
    for kind in kinds:
        cv = []
        for i in range(4):
            model = train([r for j, r in enumerate(data) if folds[j] != i], kind)
            cv.extend(scored(model, [r for j, r in enumerate(data) if folds[j] == i]))
        model = train(data, kind)
        TreeEnsemble.from_sklearn(model, NAMES).save(out / f"{kind}.npz")
        fitted = list(scored(model, data, verify=True))
        variants = ("guarded", "anticipate") if anticipate else ("tree", "guarded")
        for variant in variants:
            cross = sweep(cv, variant)
            fit = sweep(fitted, variant)
            for rate in rates:
                row = dict(
                    kind=kind,
                    variant=variant,
                    rate=rate,
                    cv=closest(cross, rate),
                    fit=closest(fit, rate),
                )
                rows.append(row)
                print(
                    kind,
                    variant,
                    rate,
                    {k: round(v, 5) for k, v in row["cv"].items()},
                    "fit",
                    row["fit"]["calls"],
                    flush=True,
                )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--anticipate", action="store_true", help="test delay-aware schedules")
    ap.add_argument(
        "--lean",
        action="store_true",
        help="fit the 25%%-call delayed/guarded model against a DP-calibrated oracle price",
    )
    args = ap.parse_args()
    if args.lean and args.anticipate:
        ap.error("--lean and --anticipate are mutually exclusive")
    out = args.out or Path("runs/deadline/lean25" if args.lean else "runs/deadline/v1")
    out.mkdir(exist_ok=True, parents=True)
    if (out / "training.json").exists():
        ap.error("choose a new run directory")
    cv2.setNumThreads(1)
    root = Path("runs/deadline/thumbnails")
    root.mkdir(exist_ok=True, parents=True)
    train_names, _ = clips()
    data = []
    for seq in train_names:
        tab = Table.load(Path("runs/sched/tables") / f"{seq}.npz")
        assert tab.seq == seq and tab.G >= GAP and tab.scored.all()
        data.append((tab, observations(tab, root)))
    print("Training clips", len(data), flush=True)
    folds = np.random.default_rng(0).permutation(len(data)) % 4
    if args.lean:
        rows = fit_lean(data, folds, out)
    else:
        rows = fit_candidates(data, folds, out, args.anticipate)
    (out / "training.json").write_text(
        json.dumps(
            dict(gap=GAP, train=train_names, folds=folds.tolist(), candidates=rows), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
