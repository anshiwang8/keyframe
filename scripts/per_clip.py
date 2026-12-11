"""Per-clip IoU vs DAVIS labels for every-frame models, from the mask caches.

Shows where the NPU model's lead over the small model comes from (a few hard clips) and
where the small model ties or wins (easy clips).

    python scripts/per_clip.py data/DAVIS --run-root runs/davis --out docs/npu/per_clip.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import load_ids, person_gt
from keyframe_lab.masks import iou

MODELS = {
    "small_n_cpu": "yolo11n-seg",
    "m_npu_288x512": "yolo11m-seg_288x512_int8_npu@npu",
    "m_npu_384x640": "yolo11m-seg_384x640_int8_npu@npu",
    "big_x_cpu": "yolo11x-seg",
}

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("davis_root")
ap.add_argument("--run-root", default="runs/davis")
ap.add_argument("--out", default="docs/npu/per_clip.csv")
a = ap.parse_args()

rows = []
for d in sorted(Path(a.run_root).iterdir()):
    if not all((d / f"{m}.npz").exists() for m in MODELS.values()):
        continue
    ref = MaskCache.load(d / "yolo11x-seg.npz").masks
    gt = person_gt(load_ids(a.davis_root, d.name), ref, 0.5).mask
    scored = [t for t in range(len(gt)) if gt[t].any()]
    row = {"seq": d.name, "frames": len(scored)}
    for col, name in MODELS.items():
        m = MaskCache.load(d / f"{name}.npz").masks
        row[col] = round(float(np.mean([iou(m[t], gt[t]) for t in scored])), 3)
    row["npu288_minus_small"] = round(row["m_npu_288x512"] - row["small_n_cpu"], 3)
    rows.append(row)
rows.sort(key=lambda r: r["npu288_minus_small"])
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
d = np.array([r["npu288_minus_small"] for r in rows])
print(
    f"{len(rows)} clips: NPU 288x512 ahead on {(d > 0).sum()}, behind on {(d < 0).sum()}, "
    f"median {np.median(d):+.3f}, mean {d.mean():+.3f}"
)
