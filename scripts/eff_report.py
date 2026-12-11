"""Stage 7 summary tables from the run_eff.py / run_npu_async.py outputs -> docs/eff/*.csv.

python scripts/eff_report.py
"""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from keyframe_lab.davis import split  # noqa: E402
from run_eff import summarize  # noqa: E402

OUT = ROOT / "docs/eff"
OUT.mkdir(parents=True, exist_ok=True)
val = set(split(ROOT / "data/DAVIS", "val"))

acc = pd.read_csv(ROOT / "runs/eff/final/rows.csv")
s = summarize(acc)
s["iou_val8"] = summarize(acc[acc.seq.isin(val)]).iou
tim = pd.read_csv(ROOT / "runs/eff/final_timing/rows.csv")
t = summarize(tim)
s["cheap_ms_per_inbetween_frame_1core"] = t.cheap_ms_mean
s.drop(columns=["cheap_ms_mean", "cheap_cpu_ms_per_frame"]).round(4).to_csv(OUT / "offline.csv")

for lvl in ("strong", "mild"):
    e = summarize(pd.read_csv(ROOT / f"runs/eff/ego_{lvl}/rows.csv"))
    if lvl == "strong":
        e["cheap_ms_per_inbetween_frame_1core"] = summarize(
            pd.read_csv(ROOT / "runs/eff/ego_strong_timing/rows.csv")
        ).cheap_ms_mean
    e.drop(columns=["cheap_ms_mean", "cheap_cpu_ms_per_frame"]).round(4).to_csv(
        OUT / f"ego_{lvl}.csv"
    )

for f in ("live.jsonl", "refiner_npu.json", "npu_float_cost.jsonl"):
    shutil.copy(ROOT / "runs/eff" / f, OUT / f)
for r in s.index:
    pass
print(open(OUT / "offline.csv").read())
rows = [json.loads(line) for line in open(OUT / "live.jsonl")]
print(
    pd.DataFrame(rows)[
        [
            "label",
            "iou_davis",
            "p10_iou_davis",
            "ms_per_frame",
            "step_ms_mean",
            "latency_ms_p50",
            "cpu_cores_busy",
            "peak_ws_mb",
        ]
    ]
    .round(3)
    .to_string()
)
