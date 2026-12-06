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
    single sequential CPU pipeline; week 3's async version overlaps heavy and cheap work.
    """

    heavy_ms: float
    tiny_ms: float = 0.0
    flow_ms: float = 0.0

    def total_ms(self, counts) -> float:
        return counts.heavy * self.heavy_ms + counts.tiny * self.tiny_ms + counts.flow * self.flow_ms


def evaluate(strategy: Strategy, oracle: Oracle, gt: np.ndarray, cost: CostModel, fps: float):
    rows = []
    for t, (mask, info) in enumerate(strategy.run(oracle)):
        rows.append({"t": t, "iou": iou(mask, gt[t]), "gt_empty": not gt[t].any(), **info})
    if len(rows) != len(gt):
        raise RuntimeError(f"{strategy.name} yielded {len(rows)} masks for {len(gt)} frames")
    per_frame = pd.DataFrame(rows)
    seconds = len(gt) / fps
    nonempty = per_frame[~per_frame.gt_empty]
    summary = {
        "strategy": strategy.name,
        **strategy.params,
        "mean_iou": per_frame.iou.mean(),
        "mean_iou_nonempty": nonempty.iou.mean() if len(nonempty) else np.nan,
        "p10_iou": per_frame.iou.quantile(0.10),  # the bad frames matter more than the mean
        "heavy_calls": oracle.counts.heavy,
        "tiny_calls": oracle.counts.tiny,
        "flow_calls": oracle.counts.flow,
        "compute_ms_per_s": cost.total_ms(oracle.counts) / seconds,
    }
    return summary, per_frame
