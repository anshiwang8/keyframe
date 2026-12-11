"""Evaluate a strategy against pseudo ground truth, with a cost model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .masks import iou
from .strategies import Oracle, Strategy


@dataclass
class CostModel:
    """Per-call latency in ms, single-stream batch 1 on this machine (median of cached runs).

    Compute is reported as "model-ms per second of video": wall-clock ms the strategy spends
    (at the cache's fixed torch thread count) to process 1 s of footage. Under 1000 means it
    keeps up in real time on this machine. Assumption: costs add up (no overlap), true for a
    single sequential CPU pipeline; Stage 3's async version overlaps heavy and cheap work.
    """

    heavy_ms: float
    tiny_ms: float = 0.0
    flow_ms: float = 0.0
    warp_ms: float = 0.0
    refine_ms: float = 0.0

    def total_ms(self, counts) -> float:
        return (
            counts.heavy * self.heavy_ms
            + counts.tiny * self.tiny_ms
            + counts.flow * self.flow_ms
            + counts.warp * self.warp_ms
            + counts.refine * self.refine_ms
        )


def evaluate(
    strategy: Strategy,
    oracle: Oracle,
    gt: np.ndarray,
    cost: CostModel,
    fps: float,
    extra_gt: dict[str, np.ndarray] | None = None,
):
    """Score one strategy. `gt` is the primary reference (heavy pseudo-GT); each entry of
    `extra_gt` (e.g. {"davis": hand labels}) adds iou_<name> columns from the same run."""
    extra_gt = extra_gt or {}
    rows = []
    for t, (mask, info) in enumerate(strategy.run(oracle)):
        if mask is None:  # latency strategies before their first heavy result arrives
            continue
        row = {"t": t, "iou": iou(mask, gt[t]), "gt_empty": not gt[t].any(), **info}
        for k, g in extra_gt.items():
            row[f"iou_{k}"] = iou(mask, g[t])
            row[f"gt_empty_{k}"] = not g[t].any()
        rows.append(row)
    if t != len(gt) - 1:
        raise RuntimeError(f"{strategy.name} yielded {t + 1} frames for {len(gt)}")
    per_frame = pd.DataFrame(rows)
    seconds = len(gt) / fps
    nonempty = per_frame[~per_frame.gt_empty]
    summary = {
        "strategy": strategy.name,
        "frames_scored": len(per_frame),
        **strategy.params,
        "mean_iou": per_frame.iou.mean(),
        "mean_iou_nonempty": nonempty.iou.mean() if len(nonempty) else np.nan,
        "p10_iou": per_frame.iou.quantile(0.10),  # the bad frames matter more than the mean
        "heavy_calls": oracle.counts.heavy,
        "tiny_calls": oracle.counts.tiny,
        "flow_calls": oracle.counts.flow,
        "warp_calls": oracle.counts.warp,
        "refine_calls": oracle.counts.refine,
        "compute_ms_per_s": cost.total_ms(oracle.counts) / seconds,
    }
    for k in extra_gt:
        ne = per_frame[~per_frame[f"gt_empty_{k}"]]
        summary[f"mean_iou_{k}"] = per_frame[f"iou_{k}"].mean()
        summary[f"mean_iou_nonempty_{k}"] = ne[f"iou_{k}"].mean() if len(ne) else np.nan
    return summary, per_frame
