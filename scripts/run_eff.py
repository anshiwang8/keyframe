"""Stage 7 efficiency sweep: every cheap-path idea (keyframe_lab/eff.py) on the 36 kept DAVIS
person clips, keyframes from the cached NPU model (m INT8 288x512, the live config).

    # accuracy, all clips, parallel (cheap_ms is not trustworthy here)
    python scripts/run_eff.py data/DAVIS --grid main --workers 8
    # cheap-path timing: serial, OpenCV 1 thread, 6 clips, idle machine
    python scripts/run_eff.py data/DAVIS --grid main --timing --seqs parkour tennis stroller hike breakdance-flare motocross-jump
    # drone ego-motion clips made by scripts/ego.py
    python scripts/run_eff.py data/DAVIS --grid ego --ego runs/ego/strong --workers 8

Writes runs/eff/<grid>[_timing]/rows.csv: one row per (clip, variant) with sums, so results
pool frame-weighted over clips (same scoring as run_npu_async.py: IoU vs DAVIS person pixels,
frames with an empty person GT skipped).
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.eff import EffChained
from keyframe_lab.masks import iou
from keyframe_lab.strategies import HeavyEveryFrame, HoldLast, Oracle, TinyEveryFrame
from keyframe_lab.video import load_frames

REF = "yolo11x-seg"
HEAVY = "yolo11m-seg_288x512_int8_npu@npu"
TINY = "yolo11n-seg"


class TinySnap:
    """Reference row only: the small model every frame with the same guided-filter edge snap."""

    name, params = "tiny", {"label": "tiny+snap r=8 N=1"}

    def run(self, oracle):
        e = EffChained(1, snap=1e-3, snap_r=8)
        for t in range(oracle.num_frames):
            g = cv2.cvtColor(oracle.frame(t), cv2.COLOR_BGR2GRAY)
            yield e._snap_full(oracle.tiny(t).astype(np.float32), g) > 0.5, {"keyframe": False}


def plan(grid):
    E = EffChained
    out = [HeavyEveryFrame(), HoldLast(2), TinyEveryFrame()]
    if grid in ("main", "timing"):
        out += [E(n) for n in (2, 3, 4, 6, 8, 12)]
        for n in (2, 4, 8):  # A. flow quality
            out += [
                E(n, vr=5),
                E(n, "fast"),
                E(n, "medium"),
                E(n, fb=True),
                E(n, snap=1e-3),
                E(n, snap=1e-2),
                E(n, fb=True, snap=1e-3),
                E(n, "medium", fb=True, snap=1e-3),
            ]
        for n in (2, 4, 8):  # B. cheaper in-between frames
            out += [E(n, gate=g) for g in (1.0, 2.0, 3.0, 5.0)]
            out += [E(n, scale=0.5), E(n, scale=0.25)]
            out += [E(n, snap=1e-3, snap_r=r) for r in (2, 8)] + [E(n, snap=1e-4)]
        out.append(E(2, ocl=True))  # DIS through OpenCL on the iGPU
        for n in (8, 12):  # C. adaptive spacing (n = longest gap)
            out += [E(n, fb=True, trigger="fb", tau=t) for t in (0.3, 0.35, 0.4, 0.45)]
            out += [E(n, trigger="resid", tau=t) for t in (14, 18, 24, 30)]
            out += [E(n, trigger="motion", tau=t) for t in (2, 4, 8, 16)]
            out += [E(n, trigger="area", tau=t) for t in (0.03, 0.05, 0.1)]
    elif grid == "combo":  # guided-filter snap variants, stacked with the other levers
        out += [E(1, snap=1e-3, snap_key=True)]
        for n in (2, 3, 4, 6, 8):
            out += [
                E(n),
                E(n, snap=1e-3),
                E(n, snap=1e-3, snap_r=2),
                E(n, snap=1e-3, snap_r=8),
                E(n, snap=1e-3, snap_key=True),
                E(n, "medium", snap=1e-3),
                E(n, snap=1e-3, gate=2.0),
            ]
    elif grid == "snap2":  # edge snap radius / strength, keyframes snapped too
        out.append(TinySnap())
        for n in (1, 2, 3, 4, 6, 8):
            for r in (8, 12, 16):
                for eps in (1e-3, 4e-3):
                    out.append(E(n, snap=eps, snap_r=r, snap_key=True))
            if n > 1:
                out.append(E(n, "medium", snap=1e-3, snap_r=8, snap_key=True))
    elif grid == "refine":  # DAVIS val clips only (the refiners trained on the train clips)
        from keyframe_lab.refiner_lite import RefinerLite

        old = RefinerLite.load("models/refiner_lite.pt", onnx=True)
        new = RefinerLite.load("models/refiner_lite_m288.pt", onnx=True)
        nsnap = RefinerLite.load("models/refiner_lite_m288snap.pt", onnx=True)
        sk = dict(snap=1e-3, snap_r=8, snap_key=True)
        out = [HeavyEveryFrame(), TinyEveryFrame(), E(1, **sk)]
        for n in (2, 3, 4, 8):
            out += [
                E(n),
                E(n, **sk),
                E(n, refiner=old, refiner_tag="week5"),
                E(n, refiner=new, refiner_tag="m288davis"),
                E(n, refiner=new, refiner_tag="m288davis", **sk),
                E(n, refiner=nsnap, refiner_tag="m288snap", **sk),
            ]
    elif (
        grid == "final"
    ):  # the variants that go in the ranked table; run with --timing for cheap-path ms
        from keyframe_lab.refiner_lite import RefinerLite

        sk = dict(snap=1e-3, snap_r=8, snap_key=True)
        ref = RefinerLite.load("models/refiner_lite_m288.pt", onnx=True)
        rsn = RefinerLite.load("models/refiner_lite_m288snap.pt", onnx=True)
        out = [HeavyEveryFrame(), TinyEveryFrame(), TinySnap(), E(1, **sk)]
        for n in (2, 3, 4, 6, 8):
            out += [
                E(n),
                E(n, **sk),
                E(n, "medium"),
                E(n, fb=True),
                E(n, scale=0.5),
                E(n, scale=0.25),
                E(n, vr=5),
                E(n, gate=2.0),
                E(n, gate=2.0, **sk),
                E(n, refiner=ref, refiner_tag="m288davis"),
                E(n, "medium", **sk),
                E(n, refiner=rsn, refiner_tag="m288snap", **sk),
            ]
        out += [
            E(12, trigger="motion", tau=8),
            E(12, trigger="area", tau=0.05),
            E(12, trigger="resid", tau=18),
            E(12, fb=True, trigger="fb", tau=0.4),
        ]
    elif grid == "ego":
        out = [
            HeavyEveryFrame(),
            TinyEveryFrame(),
            TinySnap(),
            E(1, snap=1e-3, snap_r=8, snap_key=True),
        ]
        sk = dict(snap=1e-3, snap_r=8, snap_key=True)
        for n in (2, 3, 4, 8):
            out += [
                E(n),
                E(n, ego="klt"),
                E(n, ego="gyro"),
                E(n, "medium"),
                E(n, "medium", ego="gyro"),
                E(n, **sk),
                E(n, ego="gyro", **sk),
                E(n, ego="klt", **sk),
            ]
    return out


def run_seq(job):
    seq, a = job
    cv2.setNumThreads(1)
    run = Path(a.run_root) / seq
    ref = MaskCache.load(run / f"{REF}.npz")
    if a.ego:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ego import load, load_masks

        frames, gt, homs, _ = load(a.davis_root, seq, Path(a.ego).name, a.run_root)
        heavy = load_masks(Path(a.ego) / f"{seq}_{a.heavy_tag}.npz")
        tp = Path(a.ego) / f"{seq}_tiny.npz"
        tiny = load_masks(tp) if tp.exists() else None
    else:
        gt = person_gt(load_ids(a.davis_root, seq), ref.masks, 0.5).mask
        frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
        heavy = MaskCache.load(run / f"{HEAVY}.npz").masks
        tiny = MaskCache.load(run / f"{TINY}.npz").masks
        homs = None
    ne = np.array([g.any() for g in gt])
    rows = []
    for s in plan(a.grid):
        if isinstance(s, (TinyEveryFrame, TinySnap)) and tiny is None:
            continue
        o = Oracle(heavy, tiny, frames)
        o.homs = homs
        ious, keys, cheap, flowed = [], 0, [], 0
        for t, (m, info) in enumerate(s.run(o)):
            if ne[t]:
                ious.append(iou(m, gt[t]))
            keys += bool(info.get("keyframe", True)) if s.name != "tiny" else 0
            if "cheap_ms" in info and not info["keyframe"]:
                cheap.append(info["cheap_ms"])
            flowed += bool(info.get("flowed", False))
        label = s.params.get("label") or f"{s.name} N={s.params.get('N', 1)}"
        rows.append(
            {
                "seq": seq,
                "label": label,
                "strategy": s.name,
                "N": s.params.get("N", 1),
                "frames": len(gt),
                "scored": len(ious),
                "iou_sum": float(np.sum(ious)),
                "iou_p10": float(np.quantile(ious, 0.1)) if ious else np.nan,
                "heavy_calls": o.counts.heavy,
                "tiny_calls": o.counts.tiny,
                "flow_calls": o.counts.flow,
                "flowed_frames": flowed,
                "cheap_ms_sum": float(np.sum(cheap)),
                "cheap_frames": len(cheap),
                "cheap_ms_p50": float(np.median(cheap)) if cheap else 0.0,
            }
        )
    print(seq, flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument(
        "--grid", required=True, choices=["main", "combo", "snap2", "refine", "final", "ego"]
    )
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--seqs", nargs="*")
    p.add_argument("--ego", help="dir of ego-motion clips from scripts/ego.py")
    p.add_argument("--heavy-tag", default="m288npu")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="runs/eff")
    a = p.parse_args()
    seqs = a.seqs or sorted(pd.read_csv("docs/stage2/sequences.csv").query("kept").seq)
    if a.grid == "refine" and not a.seqs:
        from keyframe_lab.davis import split

        seqs = sorted(set(seqs) & set(split(a.davis_root, "val")))
    jobs = [(s, a) for s in seqs]
    if a.timing or a.workers == 1:
        res = [run_seq(j) for j in jobs]
    else:
        with Pool(a.workers) as pool:
            res = pool.map(run_seq, jobs, chunksize=1)
    tag = a.grid + ("_" + Path(a.ego).name if a.ego else "") + ("_timing" if a.timing else "")
    out = Path(a.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(out / "rows.csv", index=False)
    print(summarize(df).to_string())


def summarize(df):
    g = df.groupby("label", sort=False).sum(numeric_only=True)
    s = pd.DataFrame(
        {
            "iou": g.iou_sum / g.scored,
            "key_frac": g.heavy_calls / g.frames,
            "flow_frac": g.flowed_frames / g.frames,
            "cheap_ms_mean": g.cheap_ms_sum / g.cheap_frames.clip(lower=1),
            "cheap_cpu_ms_per_frame": g.cheap_ms_sum / g.frames,
        }
    )
    return s.round(4)


if __name__ == "__main__":
    main()
