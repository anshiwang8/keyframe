"""Where does DIS lose fast-moving people, and does the motion rescue help there?

All motion groups come from DAVIS person masks, never from an estimated shift or mask.

1. Every consecutive frame pair, all 36 clips (`<out>.csv`, `<out>_bins.csv`):
   - shift: centroid displacement of the person mask (px); change: 1 - IoU of the masks.
   - outside: share of the person at t outside `roi_box(mask at t-1, 0.15, 16)`, the box the
     chain warps in. The real box grows from the chain's own mask, so this is an idealized
     proxy, not a bound on the pipeline's output.
   - warp_loss: detection IoU at t minus the IoU of one chained step from t-1.
2. `compact` (motion_rescue.FAST) minus `plain` DIS on the same propagated frames of the
   fixed N=3 chain (`<out>_stress.csv`, `<out>_clips.csv`), from the CSVs written by
   scripts/motion_rescue_check.py. Their `t` indexes the subsampled clip, so a step runs
   from original frame off + (t-1)*stride to off + t*stride; its motion is measured on
   exactly that pair. Offsets of one stride are pooled.

fast: shift >= 12 px or change >= 0.40. slow: shift <= 3 px and change <= 0.10.

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/motion_diagnosis.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import load_ids, person_gt
from keyframe_lab.lean import roi_box
from keyframe_lab.schedule import Table
from scripts.sched_live_check import clips

BINS = [0, 3, 6, 12, 24, np.inf]
FRAME = ["seq", "stride", "off", "t"]


def measure(a, b):
    """(shift, change, outside) from person mask a to person mask b; NaN if either is empty."""
    if not (a.any() and b.any()):
        return (np.nan,) * 3
    move = [np.mean(q) - np.mean(p) for p, q in zip(np.nonzero(a), np.nonzero(b), strict=True)]
    y0, y1, x0, x1 = roi_box(a, 0.15, 16)
    return (
        float(np.hypot(*move)),
        1 - (a & b).sum() / (a | b).sum(),
        1 - b[y0:y1, x0:x1].sum() / b.sum(),
    )


def group(shift, change):
    fast = (shift >= 12) | (change >= 0.40)
    slow = (shift <= 3) & (change <= 0.10)
    return np.select([shift.isna(), fast, slow], ["unknown", "fast", "slow"], "other")


def load_pairs(path, seqs):
    """One row per propagated frame with the plain and compact IoU side by side."""
    d = pd.read_csv(path)
    d = d[d.method.isin(["plain", "compact"]) & ~d.key]
    if d.duplicated([*FRAME, "method"]).any():
        raise ValueError(f"{path}: repeated rows for one frame and method")
    if set(d.seq) != set(seqs):
        raise ValueError(f"{path}: clips differ from this split: {set(d.seq) ^ set(seqs)}")
    d = d.pivot(index=FRAME, columns="method", values="iou").reset_index()
    if d[["plain", "compact"]].isna().any(axis=None):
        raise ValueError(f"{path}: some frames lack one of the two methods")
    d["end"] = d.off + d.t * d.stride
    d["start"] = d.end - d.stride
    return d.assign(gain=d.compact - d.plain)


def add_motion(pairs, gt):
    """Measure each distinct (clip, start, end) pair once. gt: clip name -> masks."""
    key = ["seq", "start", "end"]
    u = pairs[key].drop_duplicates()
    rows = [measure(gt[s][a], gt[s][b]) for s, a, b in u.itertuples(index=False)]
    u[["shift", "change", "outside"]] = np.array(rows, float).reshape(-1, 3)
    out = pairs.merge(u, on=key, validate="many_to_one")
    return out.assign(group=group(out["shift"], out["change"]))


def means(d, by):
    agg = d.groupby(by, observed=True).agg(
        n=("gain", "size"), clips=("seq", "nunique"), plain=("plain", "mean"),
        compact=("compact", "mean"), gain=("gain", "mean"),
    )  # fmt: skip
    return agg.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rescue", type=Path, default=Path("runs/rescue/compact_w15"))
    ap.add_argument("--out", type=Path, default=Path("runs/rescue/diagnosis.csv"))
    a = ap.parse_args()
    splits = dict(zip(("train", "val"), clips(), strict=True))
    gt, steps = {}, []
    for split, seqs in splits.items():
        for s in seqs:
            ref = MaskCache.load(Path("runs/davis") / s / "yolo11x-seg.npz").masks
            gt[s] = person_gt(load_ids("data/DAVIS", s), ref, 0.5).mask
            tab = Table.load(Path("runs/sched/tables") / f"{s}.npz")
            end = np.arange(1, tab.T)
            loss = tab.key_iou[1:] - tab.iou[:-1, 1]
            steps.append(
                pd.DataFrame(dict(split=split, seq=s, start=end - 1, end=end, warp_loss=loss))
            )
    steps = add_motion(pd.concat(steps, ignore_index=True), gt)
    steps["bin"] = pd.cut(steps["shift"], BINS, right=False)
    parts = [("all 36", steps), ("val 8", steps[steps.split == "val"])]
    bins = pd.concat(
        part.groupby("bin", observed=True)
        .agg(
            n=("shift", "size"),
            outside=("outside", "mean"),
            outside_p90=("outside", lambda x: x.quantile(0.9)),
            warp_loss=("warp_loss", "mean"),
        )
        .reset_index()
        .assign(clips=name)
        for name, part in parts
    )
    frames = [
        load_pairs(a.rescue / f"frames_{split}_n3.csv", seqs).assign(split=split)
        for split, seqs in splits.items()
    ]
    frames = add_motion(pd.concat(frames, ignore_index=True), gt)
    stress = pd.concat(
        [means(frames, ["split", "stride"]).assign(group="all"),
         means(frames, ["split", "stride", "group"])]
    ).sort_values(["split", "stride", "group"])  # fmt: skip
    per_clip = means(frames, ["split", "stride", "seq"])
    fast = means(frames[frames.group == "fast"], ["split", "stride", "seq"])
    per_clip = per_clip.merge(
        fast[["split", "stride", "seq", "n", "gain"]],
        on=["split", "stride", "seq"], how="left", suffixes=("", "_fast"),
    )  # fmt: skip
    for name, table in (("", steps), ("_bins", bins), ("_stress", stress), ("_clips", per_clip)):
        table.round(6).to_csv(a.out.with_name(f"{a.out.stem}{name}.csv"), index=False)
    print(bins.round(4).to_string(index=False), "\n")
    print(stress.round(4).to_string(index=False), "\n")
    ranked = per_clip[per_clip.stride == 3].sort_values("gain").round(4)
    print(pd.concat([ranked.head(5), ranked.tail(5)]).to_string(index=False))
    rho = steps[["shift", "warp_loss"]].corr("spearman").iloc[0, 1]
    print("\nSpearman(shift, warp_loss):", round(rho, 3))


if __name__ == "__main__":
    main()
