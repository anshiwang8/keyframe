"""Stage 2: evaluate every strategy on DAVIS person sequences, against heavy pseudo-GT and
against DAVIS hand labels.

    python scripts/run_davis.py data/DAVIS --bench runs/bench.json --workers 2

Needs runs/davis/<seq>/{yolo11x-seg,yolo11n-seg}.npz from cache_davis.py. Writes to
runs/davis/: summary.csv (one row per strategy/N, all sequences pooled), per_seq.csv,
per_frame.csv.gz, sequences.csv (which sequences were kept and why).
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt, sequences
from keyframe_lab.evaluate import CostModel, evaluate
from keyframe_lab.flow import DISFlow
from keyframe_lab.strategies import (
    FlowStore,
    HeavyEveryFrame,
    HoldLast,
    Oracle,
    TinyEveryFrame,
    WarpChained,
    WarpStraight,
)
from keyframe_lab.video import load_frames

HEAVY, TINY = "yolo11x-seg", "yolo11n-seg"


def parse_flow(spec: str) -> DISFlow:
    preset, _, scale = spec.partition("@")
    return DISFlow(preset, float(scale or 1))


def run_seq(job):
    seq, a = job
    cv2.setNumThreads(1)
    run = Path(a.run_root) / seq
    heavy, tiny = MaskCache.load(run / f"{HEAVY}.npz"), MaskCache.load(run / f"{TINY}.npz")
    gt = person_gt(load_ids(a.davis_root, seq), heavy.masks, a.min_cover)
    info = {
        "seq": seq,
        "frames": len(heavy.masks),
        "fps": heavy.meta.fps,
        "persons": len(gt.person_ids),
        "other_objects": len(gt.other_ids),
        "unlabeled_person_frac": gt.unlabeled_person_frac,
        "heavy_ms_cache": heavy.median_ms,
        "tiny_ms_cache": tiny.median_ms,
    }
    if not gt.person_ids:
        return info, [], None, {}
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    ns = range(1, a.max_n + 1)
    plan = [(None, HeavyEveryFrame()), (None, TinyEveryFrame())] + [(None, HoldLast(n)) for n in ns]
    for spec in a.flows:
        plan += [(spec, WarpChained(n)) for n in ns if n > 1] + [
            (spec, WarpStraight(n)) for n in ns if n > 1
        ]
    stores = {spec: FlowStore(frames, parse_flow(spec), max_items=a.memo) for spec in a.flows}
    rows, pfs = [], []
    zero = CostModel(0)  # cost is computed after pooling, from counts
    for spec, s in plan:
        o = Oracle(heavy.masks, tiny.masks, frames, stores.get(spec))
        summary, pf = evaluate(s, o, heavy.masks, zero, heavy.meta.fps, extra_gt={"davis": gt.mask})
        tag = {"flow": spec or ""}
        rows.append({"seq": seq, **summary, **tag, "frames": len(pf)})
        pfs.append(pf.assign(seq=seq, strategy=s.name, N=s.params.get("N", np.nan), **tag))
    flow_ms = {spec: st.ms for spec, st in stores.items()}
    return info, rows, pd.concat(pfs), flow_ms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--seqs", nargs="*")
    p.add_argument(
        "--flows",
        nargs="+",
        default=["medium", "fast@0.5"],
        help="DIS configs: preset[@scale]; the first is the headline one",
    )
    p.add_argument("--max-n", type=int, default=16)
    p.add_argument("--min-cover", type=float, default=0.5)
    p.add_argument(
        "--max-unlabeled",
        type=float,
        default=0.25,
        help="drop sequences where this much of the heavy person mask is people DAVIS didn't label",
    )
    p.add_argument(
        "--bench", help="bench.json from bench_latency.py; otherwise medians from the caches"
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--reaggregate", action="store_true", help="reuse raw_results.pkl from the last run"
    )
    p.add_argument("--memo", type=int, default=300, help="flows kept in memory per sequence")
    a = p.parse_args()

    seqs = a.seqs or [
        s for s in sequences(a.davis_root) if (Path(a.run_root) / s / f"{HEAVY}.npz").exists()
    ]
    raw = Path(a.run_root) / "raw_results.pkl"
    if a.reaggregate:
        results = pd.read_pickle(raw)
    else:
        with Pool(a.workers) as pool:
            results = pool.map(run_seq, [(s, a) for s in seqs], chunksize=1)
        pd.to_pickle(results, raw)

    out = Path(a.run_root)
    seq_df = pd.DataFrame([r[0] for r in results])
    seq_df["kept"] = (seq_df.persons > 0) & (seq_df.unlabeled_person_frac <= a.max_unlabeled)
    seq_df.to_csv(out / "sequences.csv", index=False)
    kept = set(seq_df[seq_df.kept].seq)
    print(f"{len(kept)}/{len(seqs)} sequences kept")

    flow_ms = {spec: [] for spec in a.flows}
    for _, _, _, fm in results:
        for k, v in fm.items():
            flow_ms[k] += v
    if a.bench:
        b = json.loads(Path(a.bench).read_text())
        cost = {
            "heavy": b["heavy_ms"],
            "tiny": b["tiny_ms"],
            "warp": b["warp_ms"],
            **{f"flow:{k}": b["flow_ms"][k] for k in a.flows},
        }
    else:
        k = seq_df[seq_df.kept]
        cost = {
            "heavy": float(k.heavy_ms_cache.median()),
            "tiny": float(k.tiny_ms_cache.median()),
            "warp": 0.0,
            **{f"flow:{k}": float(np.median(v)) for k, v in flow_ms.items()},
        }
    (out / "cost_model.json").write_text(json.dumps(cost, indent=2))
    print("cost model (ms/call):", cost)

    per_seq = pd.DataFrame([r for _, rows, _, _ in results for r in rows])
    per_seq = per_seq[per_seq.seq.isin(kept)]
    per_seq["compute_ms"] = (
        per_seq.heavy_calls * cost["heavy"]
        + per_seq.tiny_calls * cost["tiny"]
        + per_seq.warp_calls * cost["warp"]
        + per_seq.apply(lambda r: r.flow_calls * cost.get(f"flow:{r.flow}", 0), axis=1)
    )
    per_seq.drop(columns=["compute_ms_per_s"]).to_csv(out / "per_seq.csv", index=False)
    pf = pd.concat([r[2] for r in results if r[2] is not None])
    pf = pf[pf.seq.isin(kept)]
    pf.to_csv(out / "per_frame.csv.gz", index=False)

    keys = ["strategy", "N", "flow"]
    per_seq["N"] = per_seq["N"].fillna(-1) if "N" in per_seq else -1
    pf["N"] = pf["N"].fillna(-1)
    seconds = (seq_df[seq_df.kept].frames / seq_df[seq_df.kept].fps).sum()
    g = per_seq.groupby(keys)
    summ = g[["heavy_calls", "tiny_calls", "flow_calls", "warp_calls", "compute_ms"]].sum()
    summ["compute_ms_per_s"] = summ.compute_ms / seconds
    fps = seq_df[seq_df.kept].fps.iloc[0]
    summ["ms_per_frame"] = summ.compute_ms / (seconds * fps)
    summ["speedup_vs_heavy"] = cost["heavy"] / summ.ms_per_frame
    summ["seq_mean_iou_davis"] = g.mean_iou_nonempty_davis.mean()  # every clip counts equally
    fg = pf.groupby(keys)
    summ["mean_iou"] = fg.iou.mean()
    summ["p10_iou"] = fg.iou.quantile(0.10)
    ne = pf[~pf.gt_empty_davis].groupby(keys)
    summ["mean_iou_davis"] = ne.iou_davis.mean()
    summ["p10_iou_davis"] = ne.iou_davis.quantile(0.10)
    summ = summ.reset_index()
    summ["N"] = summ["N"].replace(-1, np.nan)
    summ.to_csv(out / "summary.csv", index=False)
    with pd.option_context(
        "display.width", 200, "display.max_rows", 200, "display.float_format", "{:.3f}".format
    ):
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
