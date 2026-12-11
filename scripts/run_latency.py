"""Stage 3: what happens when the heavy result is d frames late.

    python scripts/run_latency.py data/DAVIS --bench runs/bench.json

For d in --ds, heavy runs every N = d frames (one background worker, always busy) and each
result lands d frames after its input. Compares late hold-last (show the stale mask), catch-up
chained, catch-up straight, and tiny, all scored on frames t >= d only. Writes
runs/davis/latency.csv and docs/stage3/latency.png.
"""

import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.evaluate import CostModel, evaluate
from keyframe_lab.flow import DISFlow
from keyframe_lab.latency import CatchUpChained, CatchUpStraight, LateHoldLast
from keyframe_lab.strategies import FlowStore, Oracle, TinyEveryFrame
from keyframe_lab.video import load_frames


def run_seq(job):
    seq, a = job
    cv2.setNumThreads(1)
    run = Path(a.run_root) / seq
    heavy = MaskCache.load(run / "yolo11x-seg.npz")
    tiny = MaskCache.load(run / "yolo11n-seg.npz")
    gt = person_gt(load_ids(a.davis_root, seq), heavy.masks).mask
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    store = FlowStore(frames, DISFlow(a.flow), max_items=600)
    rows = []
    _, tpf = evaluate(
        TinyEveryFrame(),
        Oracle(heavy.masks, tiny.masks),
        heavy.masks,
        CostModel(0),
        24,
        extra_gt={"davis": gt},
    )
    for d in a.ds:
        if d >= len(frames) - 5:
            continue
        t = tpf[tpf.t >= d]
        rows.append(
            {
                "seq": seq,
                "d": d,
                "strategy": "tiny",
                "frames": len(t),
                "iou": t.iou.mean(),
                "iou_davis": t[~t.gt_empty_davis].iou_davis.mean(),
                "flow_calls": 0,
                "warp_calls": 0,
                "heavy_calls": 0,
                "tiny_calls": len(t),
            }
        )
        for s in (LateHoldLast(d, d), CatchUpChained(d, d), CatchUpStraight(d, d)):
            summ, pf = evaluate(
                s,
                Oracle(heavy.masks, tiny.masks, frames, store),
                heavy.masks,
                CostModel(0),
                24,
                extra_gt={"davis": gt},
            )
            rows.append(
                {
                    "seq": seq,
                    "d": d,
                    "strategy": s.name,
                    "frames": len(pf),
                    "iou": pf.iou.mean(),
                    "iou_davis": pf[~pf.gt_empty_davis].iou_davis.mean(),
                    "flow_calls": summ["flow_calls"],
                    "warp_calls": summ["warp_calls"],
                    "heavy_calls": summ["heavy_calls"],
                    "tiny_calls": 0,
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--flow", default="medium")
    p.add_argument("--ds", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16, 20])
    p.add_argument("--bench", default="runs/bench.json")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-fig", default="docs/stage3/latency.png")
    a = p.parse_args()
    seqs = pd.read_csv(Path(a.run_root) / "sequences.csv")
    seqs = sorted(seqs[seqs.kept].seq)
    with Pool(a.workers) as pool:
        res = pool.map(run_seq, [(s, a) for s in seqs], chunksize=1)
    df = pd.DataFrame([r for rows in res for r in rows])
    # frame-weighted pooling across sequences
    g = df.assign(wi=df.iou * df.frames, wd=df.iou_davis * df.frames).groupby(["strategy", "d"])
    out = g[["frames", "wi", "wd", "flow_calls", "warp_calls", "heavy_calls", "tiny_calls"]].sum()
    out["mean_iou"] = out.wi / out.frames
    out["mean_iou_davis"] = out.wd / out.frames
    out = out.drop(columns=["wi", "wd"]).reset_index()
    b = json.loads(Path(a.bench).read_text())
    for fps in (24, 30):
        out.attrs[f"d_real_{fps}"] = math.ceil(b["heavy_ms"] / (1000 / fps))
    out.to_csv(Path(a.run_root) / "latency.csv", index=False)
    print(out.to_string(index=False))
    print(
        "measured heavy latency on this machine =",
        b["heavy_ms"],
        "ms ->",
        {k: v for k, v in out.attrs.items()},
        "frames",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    style = {
        "tiny": ("tab:blue", "small model every frame"),
        "late_hold_last": ("tab:red", "big model alone (stale)"),
        "catchup_chained": ("tab:green", "catch-up warp, chained"),
        "catchup_straight": ("tab:olive", "catch-up warp, straight"),
    }
    for ax, col, lab in (
        (axes[0], "mean_iou_davis", "IoU vs DAVIS hand labels"),
        (axes[1], "mean_iou", "IoU vs big model on the current frame"),
    ):
        for s, (c, name) in style.items():
            q = out[out.strategy == s].sort_values("d")
            ax.plot(q.d, q[col], marker="o", ms=4, color=c, label=name)
        for fps, ls in ((24, ":"), (30, "--")):
            d = out.attrs[f"d_real_{fps}"]
            ax.axvline(d, color="grey", ls=ls, lw=1)
            ax.text(
                d,
                0.02,
                f" measured d @{fps} fps",
                rotation=90,
                fontsize=7,
                color="grey",
                va="bottom",
                transform=ax.get_xaxis_transform(),
            )
        ax.set_xlabel("big-model latency d (frames late); big model runs every d frames")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Late big-model results, {len(seqs)} DAVIS person clips (frames t >= d)")
    fig.tight_layout()
    Path(a.out_fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out_fig, dpi=150)
    print("wrote", a.out_fig)


if __name__ == "__main__":
    main()
