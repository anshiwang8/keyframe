"""Cache keyframe-model masks on the synthetic drone ego-motion clips (keyframe_lab/ego.py).

    # NPU keyframe model (.venv-npu)
    python scripts/ego.py data/DAVIS --level strong --model weights/yolo11m-seg_288x512_int8_npu.onnx --device npu --tag m288npu
    # small model reference (torch)
    python scripts/ego.py data/DAVIS --level strong --model weights/yolo11n-seg.pt --tag tiny
    # how much the camera moves: mean |true homography flow| per frame, px
    python scripts/ego.py data/DAVIS --level strong --stats

Masks go to runs/ego/<level>/<seq>_<tag>.npz (bit-packed). Frames are re-rendered on load.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keyframe_lab.cache import MaskCache  # noqa: E402
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt  # noqa: E402
from keyframe_lab.ego import render  # noqa: E402
from keyframe_lab.video import load_frames  # noqa: E402


def load(davis_root, seq, level, run_root="runs/davis"):
    ref = MaskCache.load(Path(run_root) / seq / "yolo11x-seg.npz")
    gt = person_gt(load_ids(davis_root, seq), ref.masks, 0.5).mask
    frames = load_frames(str(jpeg_dir(davis_root, seq)))
    return render(seq, level, frames, gt)


def save_masks(path, masks):
    np.savez_compressed(
        path, bits=np.packbits(np.asarray(masks, bool), axis=-1), shape=np.array(masks.shape)
    )


def load_masks(path):
    d = np.load(path)
    T, h, w = d["shape"]
    return np.unpackbits(d["bits"], axis=-1, count=int(w)).astype(bool).reshape(T, h, w)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--level", default="strong")
    p.add_argument("--model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tag")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--seqs", nargs="*")
    p.add_argument("--out", default="runs/ego")
    a = p.parse_args()
    seqs = a.seqs or sorted(
        r["seq"]
        for r in csv.DictReader(open(ROOT / "docs/stage2/sequences.csv"))
        if r["kept"] == "True"
    )
    out = Path(a.out) / a.level
    out.mkdir(parents=True, exist_ok=True)
    if a.stats:
        mot = []
        for s in seqs:
            f, _, _, ht = load(a.davis_root, s, a.level)
            h, w = f.shape[1:3]
            ys, xs = np.mgrid[0:h:16, 0:w:16]
            pts = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
            for H in ht[1:]:
                q = H @ pts
                q = q[:2] / q[2]
                mot.append(np.hypot(*(q - pts[:2])).mean())
        print(
            f"{a.level}: camera motion px/frame mean {np.mean(mot):.1f} p90 {np.percentile(mot, 90):.1f} max {np.max(mot):.1f}"
        )
        return
    if a.model.endswith(".onnx"):
        from keyframe_lab.ort_seg import OrtSegmenter

        seg = OrtSegmenter(a.model, a.device, threads=4)
    else:
        from keyframe_lab.models import YoloPersonSegmenter

        seg = YoloPersonSegmenter(a.model)
    for s in seqs:
        dst = out / f"{s}_{a.tag}.npz"
        if dst.exists():
            continue
        t0 = time.perf_counter()
        frames = load(a.davis_root, s, a.level)[0]
        masks = np.stack([seg(f).mask for f in frames])
        save_masks(dst, masks)
        print(s, len(frames), f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
