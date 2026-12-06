"""Contact sheet for eyeballing pseudo-GT: heavy mask (green) and tiny mask (red) over frames.

    python scripts/spot_check.py data/vtest.avi runs/vtest --every 80
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab.cache import MaskCache
from keyframe_lab.video import read_frames

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("run_dir")
p.add_argument("--every", type=int, default=60)
p.add_argument("--cols", type=int, default=3)
a = p.parse_args()
run = Path(a.run_dir)
heavy = MaskCache.load(run / "yolo11x-seg.npz")
tiny_path = run / "yolo11n-seg.npz"
tiny = MaskCache.load(tiny_path) if tiny_path.exists() else None

tiles = []
for t, f in enumerate(read_frames(a.video, heavy.meta.num_frames, heavy.meta.long_side)):
    if t % a.every:
        continue
    out = f.copy()
    for cache, color in ((heavy, (0, 255, 0)), (tiny, (0, 0, 255))):
        if cache is None:
            continue
        m = cache.masks[t].astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 2)
    out[heavy.masks[t]] = (0.6 * out[heavy.masks[t]] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.putText(out, f"t={t}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    tiles.append(cv2.resize(out, (out.shape[1] // 2, out.shape[0] // 2)))

while len(tiles) % a.cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i : i + a.cols]) for i in range(0, len(tiles), a.cols)]
cv2.imwrite(str(run / "spot_check.jpg"), np.vstack(rows))
print("wrote", run / "spot_check.jpg", "(green fill+outline = heavy, red outline = tiny)")
