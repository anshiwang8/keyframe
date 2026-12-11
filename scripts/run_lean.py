"""Lean pipeline sweep: cheaper flow, ROI flow, cheaper keyframe model, drift reset, refiner.
No small model anywhere in the pipeline; it only appears as a reference row.

    # accuracy, all kept DAVIS person clips, parallel
    python scripts/run_lean.py data/DAVIS --grid flow --workers 4
    # cheap-path timing, serial on an idle machine (per-frame ms is measured in the loop)
    python scripts/run_lean.py data/DAVIS --grid flow --timing --seqs <a few clips>

Grids:
  flow    heavy x@640, N in {4, 8, 12, 16}, DIS {ultrafast, fast, medium} x scale {1, .5, .25} x ROI on/off
  heavy   chained fast@0.5+roi (or --flow), N in {1, 2, 4, 8, 12, 16}, every cached keyframe model
  reset   chosen flow, heavy x and --heavy, every-N vs drift-triggered early keyframes
  refine  chosen flow, with and without --refiner, DAVIS val clips only

Writes runs/lean/<grid>[_timing]/{rows.csv, per_frame.csv.gz}. GT person selection always
uses yolo11x-seg@640, so every keyframe model is scored against the same DAVIS pixels.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt, split
from keyframe_lab.evaluate import CostModel, evaluate
from keyframe_lab.lean import LeanChained
from keyframe_lab.strategies import HeavyEveryFrame, HoldLast, Oracle, TinyEveryFrame
from keyframe_lab.video import load_frames

REF = "yolo11x-seg"


def parse_flow(spec):
    roi = spec.endswith("+roi")
    preset, _, scale = spec.removesuffix("+roi").partition("@")
    return dict(preset=preset, scale=float(scale or 1), roi=roi)


def plan(a, heavies):
    """-> list of (heavy model name, strategy)."""
    out = []
    if a.grid == "flow":
        out += [(REF, HeavyEveryFrame())] + [(REF, HoldLast(n)) for n in a.ns]
        for preset in ("ultrafast", "fast", "medium"):
            for scale in (1, 0.5, 0.25):
                for roi in (False, True):
                    out += [(REF, LeanChained(n, preset, scale, roi)) for n in a.ns]
        if a.tiny:
            out.append((REF, TinyEveryFrame()))
    elif a.grid == "heavy":
        for h in heavies:
            out += [(h, HeavyEveryFrame())]
            out += [(h, LeanChained(n, **parse_flow(a.flow))) for n in a.ns if n > 1]
    elif a.grid == "reset":
        for h in a.heavy:
            f = parse_flow(a.flow)
            out += [(h, LeanChained(n, **f)) for n in a.ns]
            out += [(h, LeanChained(n, **f, reset_tau=tau)) for n in (16, 24, 32) for tau in a.taus]
    elif a.grid == "refine":
        from keyframe_lab.refiner_lite import RefinerLite

        r = RefinerLite.load(a.refiner, onnx=True)  # ONNX Runtime, 1 thread: the deployable path
        for h in a.heavy:
            f = parse_flow(a.flow)
            out += [(h, LeanChained(n, **f)) for n in a.ns]
            out += [(h, LeanChained(n, **f, refiner=r)) for n in a.ns]
    return out


def run_seq(job):
    seq, a = job
    cv2.setNumThreads(a.cv_threads)
    run = Path(a.run_root) / seq
    ref = MaskCache.load(run / f"{REF}.npz")
    gt = person_gt(load_ids(a.davis_root, seq), ref.masks, 0.5).mask
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    heavies = sorted(
        p.stem for p in run.glob("yolo11*-seg*.npz") if not p.stem.startswith("yolo11n")
    )
    caches = {REF: ref}
    tiny = MaskCache.load(run / "yolo11n-seg.npz").masks if a.tiny else None
    rows, pfs = [], []
    for h, s in plan(a, heavies):
        if h not in caches:
            caches[h] = MaskCache.load(run / f"{h}.npz")
        o = Oracle(caches[h].masks, tiny, frames)
        summary, pf = evaluate(s, o, ref.masks, CostModel(0), ref.meta.fps, extra_gt={"davis": gt})
        summary.pop("compute_ms_per_s")
        tag = {
            "heavy": h,
            "flow": s.params.get("flow", ""),
            "refined": s.params.get("refined", False),
            "reset_tau": s.params.get("reset_tau", np.nan),
        }
        rows.append({"seq": seq, **summary, **tag, "frames": len(pf)})
        keep = [
            c
            for c in (
                "t",
                "iou",
                "iou_davis",
                "gt_empty_davis",
                "keyframe",
                "since_key",
                "cheap_ms",
                "resid",
            )
            if c in pf
        ]
        pfs.append(pf[keep].assign(seq=seq, strategy=s.name, N=s.params.get("N", np.nan), **tag))
    return rows, pd.concat(pfs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--grid", required=True, choices=["flow", "heavy", "reset", "refine"])
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--seqs", nargs="*")
    p.add_argument("--split", choices=["train", "val"])
    p.add_argument("--ns", type=int, nargs="+", default=None)
    p.add_argument("--flow", default="fast@0.5+roi")
    p.add_argument("--heavy", nargs="+", default=[REF])
    p.add_argument("--taus", type=float, nargs="+", default=[8, 10, 12, 15, 20])
    p.add_argument("--refiner", default="models/refiner_lite.pt")
    p.add_argument("--tiny", action="store_true", help="add the small model as a reference row")
    p.add_argument(
        "--timing", action="store_true", help="serial, default OpenCV threads: trust cheap_ms"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="runs/lean")
    a = p.parse_args()
    if a.ns is None:
        a.ns = {
            "flow": [4, 8, 12, 16],
            "heavy": [1, 2, 4, 8, 12, 16],
            "reset": [8, 12, 16],
            "refine": [8, 12, 16],
        }[a.grid]
    seqs = (
        pd.read_csv(Path(a.run_root) / "sequences.csv")
        if (Path(a.run_root) / "sequences.csv").exists()
        else None
    )
    if a.seqs:
        todo = a.seqs
    elif seqs is not None:
        todo = sorted(seqs[seqs.kept].seq)
    else:
        todo = sorted(d.name for d in Path(a.run_root).iterdir() if (d / f"{REF}.npz").exists())
    if a.split:
        todo = sorted(set(todo) & set(split(a.davis_root, a.split)))
    a.cv_threads = -1 if a.timing else 1
    jobs = [(s, a) for s in todo]
    if a.timing:
        res = [run_seq(j) for j in jobs]
    else:
        with Pool(a.workers) as pool:
            res = pool.map(run_seq, jobs, chunksize=1)
    out = Path(a.out) / (a.grid + ("_timing" if a.timing else ""))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r for rows, _ in res for r in rows]).to_csv(out / "rows.csv", index=False)
    pd.concat([pf for _, pf in res]).to_csv(out / "per_frame.csv.gz", index=False)
    print(len(todo), "clips ->", out)


if __name__ == "__main__":
    main()
