"""Evaluate Stage 1 baselines from cached masks and write summary + per-frame CSVs.

python scripts/run_baselines.py runs/vtest
"""

import argparse
from pathlib import Path

import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.evaluate import CostModel, evaluate
from keyframe_lab.strategies import HeavyEveryFrame, HoldLast, Oracle, TinyEveryFrame

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--heavy", default="yolo11x-seg")
p.add_argument("--tiny", default="yolo11n-seg")
p.add_argument("--max-n", type=int, default=16)
a = p.parse_args()
run = Path(a.run_dir)

heavy = MaskCache.load(run / f"{a.heavy}.npz")
tiny = MaskCache.load(run / f"{a.tiny}.npz")
assert heavy.masks.shape == tiny.masks.shape, "heavy and tiny caches must cover the same frames"
gt = heavy.masks  # pseudo ground truth = heavy model on every frame
cost = CostModel(heavy_ms=heavy.median_ms, tiny_ms=tiny.median_ms)
fps = heavy.meta.fps
print(
    f"{len(gt)} frames @ {fps:g} fps | heavy {cost.heavy_ms:.0f} ms, tiny {cost.tiny_ms:.0f} ms (median)"
)

strategies = [HeavyEveryFrame(), TinyEveryFrame()] + [HoldLast(n) for n in range(1, a.max_n + 1)]
summaries, frames = [], []
for s in strategies:
    summary, per_frame = evaluate(s, Oracle(heavy.masks, tiny.masks), gt, cost, fps)
    summaries.append(summary)
    frames.append(per_frame.assign(strategy=s.name, **s.params))

df = pd.DataFrame(summaries)
df.to_csv(run / "summary.csv", index=False)
pd.concat(frames).to_csv(run / "per_frame.csv.gz", index=False)
with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
    print(df.to_string(index=False))
