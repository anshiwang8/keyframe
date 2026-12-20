"""Build keyframe-scheduling tables (keyframe_lab/schedule.py) for the kept DAVIS person clips.

For every clip, every keyframe k and every gap d <= G: the Keyframe chain's output IoU (vs
DAVIS and vs the detector), whether the chain is nonempty, and the trigger features. The
chain is the shipped spec (docs/validation/specs.json[0]): cached YOLO11m INT8 288x512 NPU
keyframes, DIS ultrafast in the mask box, guided-filter snap r=8 eps=1e-3 on keyframes and
warps, RefinerLite m288snap (FP32 ONNX on the CPU, as in the offline sweeps).

Parity: each clip is also run through `EffChained.run` directly for a few N with retries,
and the table replay must reproduce every call and every frame's IoU.

    $env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/sched_tables.py data/DAVIS --workers 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.eff import EffChained
from keyframe_lab.masks import iou
from keyframe_lab.refiner_lite import RefinerLite
from keyframe_lab.schedule import FEATURES, build_table, replay
from keyframe_lab.strategies import Oracle
from keyframe_lab.video import load_frames

REF = "yolo11x-seg"
HEAVY = "yolo11m-seg_288x512_int8_npu@npu"
SPEC = dict(snap=1e-3, snap_r=8, snap_key=True)
REFINER = "models/refiner_lite_m288snap.onnx"
PARITY_N = (2, 3, 5)


def run_clip(job):
    seq, a = job
    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    run = Path(a.run_root) / seq
    ref = MaskCache.load(run / f"{REF}.npz")
    gt = person_gt(load_ids(a.davis_root, seq), ref.masks, 0.5).mask
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    heavy = MaskCache.load(run / f"{HEAVY}.npz").masks
    refiner = RefinerLite.load(a.refiner, onnx=True) if a.refiner else None
    tab = build_table(seq, frames, heavy, gt, EffChained(3, **SPEC), refiner, a.G)
    out = Path(a.out)
    tab.save(out / f"{seq}.npz")
    parity = []
    if not a.no_parity:
        scored = gt.reshape(len(gt), -1).any(1)
        for n in PARITY_N:
            cfg = EffChained(n, retry_empty=True, refiner=refiner, **SPEC)
            o = Oracle(heavy, None, frames)
            direct, keys = [], []
            for t, (m, info) in enumerate(cfg.run(o)):
                if info["keyframe"]:
                    keys.append(t)
                if scored[t]:
                    direct.append(iou(m, gt[t]))
            r = replay(tab, n=n, retry_empty=True)
            parity.append(
                {
                    "seq": seq,
                    "n": n,
                    "same_keys": keys == r.keys,
                    "max_abs_diff": float(np.max(np.abs(np.asarray(direct) - r.ious)))
                    if len(direct) == len(r.ious)
                    else float("inf"),
                    "calls": len(keys),
                }
            )
    print(f"{seq}: T={tab.T} {time.perf_counter() - t0:.0f}s", flush=True)
    return parity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--seqs", nargs="*")
    p.add_argument("--G", type=int, default=24, help="longest gap tabulated")
    p.add_argument("--refiner", default=REFINER, help="'' for no refiner")
    p.add_argument("--out", default="runs/sched/tables")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-parity", action="store_true")
    a = p.parse_args()
    seqs = a.seqs or sorted(pd.read_csv("docs/stage2/sequences.csv").query("kept").seq)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    jobs = [(s, a) for s in seqs]
    if a.workers == 1:
        res = [run_clip(j) for j in jobs]
    else:
        with Pool(a.workers) as pool:
            res = pool.map(run_clip, jobs, chunksize=1)
    par = pd.DataFrame([r for rows in res for r in rows])
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    meta = {
        "commit": commit,
        "heavy": HEAVY,
        "spec": SPEC,
        "refiner": a.refiner,
        "G": a.G,
        "features": FEATURES,
        "seqs": seqs,
        "opencv": cv2.__version__,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (Path(a.out) / "meta.json").write_text(json.dumps(meta, indent=1))
    if len(par):
        par.to_csv(Path(a.out) / "parity.csv", index=False)
        bad = par[~par.same_keys | (par.max_abs_diff > 1e-9)]
        print(f"parity: {len(par) - len(bad)}/{len(par)} clip x N runs identical")
        if len(bad):
            print(bad.to_string())
    print(f"done in {meta['seconds']} s")


if __name__ == "__main__":
    main()
