"""Offline check of keyframe_lab.motion_rescue vs plain DIS at the same fixed cadence.

Same chain as scripts/sched_tables.py: cached yolo11m INT8 NPU keyframes, DIS ultrafast in
the mask box, guided-filter snap r=8 eps=1e-3 on keyframes and warps, RefinerLite m288snap
(FP32 ONNX, CPU) on chained frames. Fixed keyframe every n-th (sub-sampled) frame, no
retries. --strides time-subsamples each clip (stride 3 = every third frame) as a controlled
large-motion stress test. Settings are chosen on the train clips (--split train).

    $env:PYTHONPATH='.'; $env:OMP_NUM_THREADS='1'
    .venv-sched\\Scripts\\python.exe scripts/motion_rescue_check.py data/DAVIS --split train
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.eff import Dis, EffChained
from keyframe_lab.masks import iou
from keyframe_lab.motion_rescue import FAST, RescueParams, rescue_step
from keyframe_lab.refiner_lite import RefinerLite
from keyframe_lab.video import load_frames

REF = "yolo11x-seg"
HEAVY = "yolo11m-seg_288x512_int8_npu@npu"
SPEC = dict(snap=1e-3, snap_r=8, snap_key=True)
REFINER = "models/refiner_lite_m288snap.onnx"
VAL = {
    "bike-packing", "horsejump-high", "lab-coat", "loading",
    "motocross-jump", "paragliding-launch", "parkour", "shooting",
}  # fmt: skip
METHODS = {
    "plain": None,
    "rescue4": RescueParams(min_shift=4.0),
    "rescue8": RescueParams(min_shift=8.0),
    "rescue8_lite": RescueParams(min_shift=8.0, max_pts=40, win=15, levels=3),
    "rescue8_i70": RescueParams(min_shift=8.0, min_inlier=0.7),
    "compact": FAST,
    "compact_w21": RescueParams(compact=True, motion_gate=18.0, max_pts=48, levels=3),
    "compact30": RescueParams(compact=True, motion_gate=30, max_pts=48, levels=3),
    "compact60": RescueParams(compact=True, motion_gate=18, max_pts=60, levels=4, min_inlier=0.65),
}


def chain(frames, heavy, cfg, refiner, n, params):
    """Yield (mask, keyframe, rescued, step_ms) for a fixed cadence of n."""
    soft = anchor = None
    for t, frame in enumerate(frames):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if t % n == 0:
            soft = cfg._snap_full(heavy[t].astype(np.float32), g)
            anchor = g
            yield soft > 0.5, True, False, 0.0
            continue
        t0 = time.perf_counter()
        if params is None:
            soft, st = cfg._step(soft, g, anchor)
        else:
            soft, st = rescue_step(cfg, soft, g, anchor, params)
        ms = (time.perf_counter() - t0) * 1e3
        anchor = g
        out = refiner(frame, soft) if refiner is not None else soft
        yield out > 0.5, False, bool(st.get("rescue", False)), ms


def run_clip(job):
    seq, a = job
    cv2.setNumThreads(1)
    run = Path(a.run_root) / seq
    ref = MaskCache.load(run / f"{REF}.npz")
    gt = person_gt(load_ids(a.davis_root, seq), ref.masks, 0.5).mask
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    heavy = MaskCache.load(run / f"{HEAVY}.npz").masks
    refiner = RefinerLite.load(a.refiner, onnx=True) if a.refiner else None
    rows = []
    for s in a.strides:
        for off in range(s if a.all_offsets else 1):
            fr, hv, gg = frames[off::s], heavy[off::s], gt[off::s]
            for name in a.methods:
                cfg = EffChained(a.n, **SPEC)
                cfg.flow = Dis(cfg.preset, cfg.scale, cfg.vr, cfg.ocl)
                for t, (m, key, resc, ms) in enumerate(
                    chain(fr, hv, cfg, refiner, a.n, METHODS[name])
                ):
                    if not gg[t].any():
                        continue
                    rows.append(
                        dict(seq=seq, stride=s, off=off, method=name, t=t, key=key,
                             rescued=resc, ms=ms, iou=iou(m, gg[t]))
                    )  # fmt: skip
    print(f"{seq} done", flush=True)
    return rows


def summarize(df):
    out = []
    for (s, name), d in df.groupby(["stride", "method"]):
        ch = d[~d.key]
        clip = d.groupby("seq").iou.mean()
        out.append(
            dict(
                stride=s,
                method=name,
                frames=len(d),
                iou_pooled=d.iou.mean(),
                iou_chained=ch.iou.mean(),
                iou_clip=clip.mean(),
                p10=np.percentile(d.iou, 10),
                rescued_frac=ch.rescued.mean(),
                step_ms=ch.ms.mean(),
            )
        )
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--split", choices=["train", "val", "all"], default="train")
    p.add_argument("--seqs", nargs="*")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--strides", type=int, nargs="*", default=[1, 3])
    p.add_argument("--all-offsets", action="store_true")
    p.add_argument("--methods", nargs="*", default=list(METHODS))
    p.add_argument("--refiner", default=REFINER)
    p.add_argument("--out", default="runs/rescue")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    seqs = a.seqs or sorted(pd.read_csv("docs/stage2/sequences.csv").query("kept").seq)
    if not a.seqs and a.split != "all":
        seqs = [s for s in seqs if (s in VAL) == (a.split == "val")]
    t0 = time.perf_counter()
    with Pool(min(a.workers, 3)) as pool:
        res = pool.map(run_clip, [(s, a) for s in seqs], chunksize=1)
    df = pd.DataFrame([r for rows in res for r in rows])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"frames_{a.split}_n{a.n}.csv", index=False)
    sm = summarize(df)
    sm.to_csv(out / f"summary_{a.split}_n{a.n}.csv", index=False)
    pc = df[~df.key].pivot_table(index=["stride", "seq"], columns="method", values="iou")
    pc.to_csv(out / f"perclip_{a.split}_n{a.n}.csv")
    pd.set_option("display.width", 200)
    print(sm.round(4).to_string(index=False))
    if "plain" in pc:
        d = pc.drop(columns="plain").sub(pc["plain"], axis=0)
        print("\nchained-frame IoU gain vs plain, worst/best clips per stride:")
        for s, ds in d.groupby(level=0):
            print(f"stride {s}:\n{ds.describe().loc[['mean', 'min', 'max']].round(4)}")
    print(f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
