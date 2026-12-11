"""Contact sheet: one frame per DAVIS sequence, DAVIS person GT (green fill) vs heavy model
(red outline), to sanity-check the automatic person selection and the unlabeled-people filter.

    python scripts/davis_spot_check.py data/DAVIS runs/davis --out docs/stage2/davis_spot_check.jpg
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt

p = argparse.ArgumentParser()
p.add_argument("davis_root")
p.add_argument("run_root")
p.add_argument("--out", required=True)
p.add_argument("--cols", type=int, default=6)
p.add_argument("--width", type=int, default=320)
a = p.parse_args()

seq_csv = Path(a.run_root) / "sequences.csv"
kept = dict(pd.read_csv(seq_csv)[["seq", "kept"]].values) if seq_csv.exists() else {}
tiles = []
for run in sorted(Path(a.run_root).iterdir()):
    hp = run / "yolo11x-seg.npz"
    if not hp.exists():
        continue
    heavy = MaskCache.load(hp).masks
    gt = person_gt(load_ids(a.davis_root, run.name), heavy)
    t = len(heavy) // 2
    img = cv2.imread(str(sorted(jpeg_dir(a.davis_root, run.name).glob("*.jpg"))[t]))
    over = img.copy()
    over[gt.mask[t]] = (0.5 * over[gt.mask[t]] + (0, 127, 0)).astype(np.uint8)
    cs, _ = cv2.findContours(heavy[t].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(over, cs, -1, (0, 0, 255), 3)
    s = a.width / over.shape[1]
    over = cv2.resize(over, (a.width, int(over.shape[0] * s)))
    over = cv2.resize(over, (a.width, a.width * 9 // 16))
    tag = {True: "kept", False: "dropped"}.get(kept.get(run.name), "")
    label = f"{run.name} unl={gt.unlabeled_person_frac:.2f} {tag}"
    cv2.rectangle(over, (0, 0), (a.width, 18), (0, 0, 0), -1)
    cv2.putText(
        over, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA
    )
    tiles.append(over)
while len(tiles) % a.cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i : i + a.cols]) for i in range(0, len(tiles), a.cols)]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", a.out)
