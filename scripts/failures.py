"""Stage 4 failure breakdown: where does warping lose?

    python scripts/failures.py data/DAVIS --n 8

Every non-key frame of every kept person clip is put in one bucket, relative to its keyframe
k = t - t mod N, using DAVIS hand labels and DIS flow:
  entering   a labeled person present at t was absent at k, or person area grew > 1.5x
  occlusion  person area shrank below 0.67x of the keyframe's (occluded or leaving frame)
  fast       mean flow magnitude inside the person (px/frame) in the top quarter of all frames
  normal     everything else
Then IoU vs DAVIS per bucket for each strategy at that N. Also scores the DAVIS `soccerball`
clip with ball caches (runs/davis_ball/) as a small-fast-object case, if present.
Writes runs/davis/failures.csv and docs/stage4/failures.png.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.evaluate import CostModel, evaluate
from keyframe_lab.flow import DISFlow
from keyframe_lab.strategies import (
    FlowStore,
    HoldLast,
    Oracle,
    TinyEveryFrame,
    WarpChained,
    WarpStraight,
)
from keyframe_lab.video import load_frames


def features(job):
    seq, a = job
    cv2.setNumThreads(1)
    heavy = MaskCache.load(Path(a.run_root) / seq / "yolo11x-seg.npz").masks
    ids = load_ids(a.davis_root, seq)
    g = person_gt(ids, heavy)
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    dis = DISFlow("medium")
    rows = []
    for t in range(len(frames)):
        k = t - t % a.n
        m = g.mask[t]
        mag = np.nan
        if t > 0 and m.any():
            f = dis(frames[t], frames[t - 1]).flow
            mag = float(np.sqrt((f[m] ** 2).sum(-1)).mean())
        present = lambda i: {o for o in g.person_ids if (ids[i] == o).any()}  # noqa: E731
        rows.append(
            {
                "seq": seq,
                "t": t,
                "since_key": t - k,
                "motion": mag,
                "area_ratio": m.sum() / max(g.mask[k].sum(), 1),
                "new_person": bool(present(t) - present(k)),
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--ball-root", default="runs/davis_ball")
    p.add_argument("--ball-davis", default="data/DAVIS_ball")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-fig", default="docs/stage4/failures.png")
    a = p.parse_args()
    seqs = pd.read_csv(Path(a.run_root) / "sequences.csv")
    seqs = sorted(seqs[seqs.kept].seq)
    with Pool(a.workers) as pool:
        feats = pd.DataFrame(
            [r for rows in pool.map(features, [(s, a) for s in seqs]) for r in rows]
        )
    fast = feats.motion.quantile(0.75)
    feats["bucket"] = np.select(
        [
            feats.since_key == 0,
            feats.new_person | (feats.area_ratio > 1.5),
            feats.area_ratio < 0.67,
            feats.motion >= fast,
        ],
        ["keyframe", "entering", "occlusion", "fast"],
        "normal",
    )

    pf = pd.read_csv(Path(a.run_root) / "per_frame.csv.gz")
    pf["flow"] = pf["flow"].fillna("")
    sel = (
        ((pf.strategy.isin(["hold_last"])) & (pf.N == a.n))
        | (
            (pf.strategy.isin(["warp_chained", "warp_straight"]))
            & (pf.N == a.n)
            & (pf.flow == "medium")
        )
        | (pf.strategy == "tiny")
    )
    pf = pf[sel & ~pf.gt_empty_davis].merge(
        feats[["seq", "t", "bucket", "motion"]], on=["seq", "t"]
    )
    pf = pf[pf.bucket != "keyframe"]
    tab = pf.pivot_table(index="bucket", columns="strategy", values="iou_davis", aggfunc="mean")
    tab["frames"] = pf[pf.strategy == "tiny"].groupby("bucket").size()

    # soccer ball: small, fast, low texture
    ball = Path(a.ball_root) / "soccerball"
    if (ball / "yolo11x-seg.npz").exists():
        h = MaskCache.load(ball / "yolo11x-seg.npz")
        tn = MaskCache.load(ball / "yolo11n-seg.npz")
        gt = load_ids(a.ball_davis, "soccerball") > 0
        frames = load_frames(str(jpeg_dir(a.ball_davis, "soccerball")))
        store = FlowStore(frames, DISFlow("medium"))
        row = {}
        for s in (HoldLast(a.n), WarpChained(a.n), WarpStraight(a.n), TinyEveryFrame()):
            _, q = evaluate(
                s,
                Oracle(h.masks, tn.masks, frames, store),
                h.masks,
                CostModel(0),
                24,
                extra_gt={"davis": gt},
            )
            q = q[(q.since_key > 0) | (s.name == "tiny")]
            row[s.name] = q[~q.gt_empty_davis].iou_davis.mean()
        _, q = evaluate(
            HoldLast(1), Oracle(h.masks), h.masks, CostModel(0), 24, extra_gt={"davis": gt}
        )
        row["heavy_vs_davis"] = q[~q.gt_empty_davis].iou_davis.mean()
        row["frames"] = int((~q.gt_empty_davis).sum())
        tab.loc["soccer ball (separate clip)"] = pd.Series(row)
    tab = tab.reindex(
        [
            b
            for b in ["normal", "fast", "entering", "occlusion", "soccer ball (separate clip)"]
            if b in tab.index
        ]
    )
    tab.to_csv(Path(a.run_root) / "failures.csv")
    print(f"fast = mean person flow >= {fast:.1f} px/frame (top quarter)")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(tab)

    cols = [c for c in ["hold_last", "warp_chained", "warp_straight", "tiny"] if c in tab]
    colors = {
        "hold_last": "tab:red",
        "warp_chained": "tab:green",
        "warp_straight": "tab:olive",
        "tiny": "tab:blue",
    }
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(tab))
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(
            x + i * w - 0.4 + w / 2,
            tab[c],
            w,
            color=colors[c],
            label=c.replace("_", " ") + (f" N={a.n}" if c != "tiny" else ""),
        )
    ax.set_xticks(x, [f"{b}\n({int(n)} frames)" for b, n in zip(tab.index, tab.frames)], fontsize=8)
    ax.set_ylabel("IoU vs DAVIS hand labels")
    ax.set_title(
        f"Where warping fails (non-key frames, N={a.n}, fast = top-quarter motion >= {fast:.0f} px/frame)"
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    Path(a.out_fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out_fig, dpi=150)
    print("wrote", a.out_fig)


if __name__ == "__main__":
    main()
