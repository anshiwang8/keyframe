"""Reproduce the missed-keyframe checks using the Stage 7 caches, without measuring time.

    python scripts/check_recovery.py data/DAVIS --out runs/recovery.csv
    python scripts/check_recovery.py data/DAVIS --audit-backgrounds --out runs/backgrounds.csv

The NPU keyframe masks are cached. The refiner runs from its FP32 ONNX file on CPU.
Use run_npu_async.py --details for the separate end-to-end INT8 results.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keyframe_lab.cache import MaskCache  # noqa: E402
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt, split  # noqa: E402
from keyframe_lab.eff import EffChained  # noqa: E402
from keyframe_lab.masks import iou  # noqa: E402
from keyframe_lab.refiner_lite import RefinerLite  # noqa: E402
from keyframe_lab.strategies import Oracle  # noqa: E402
from keyframe_lab.video import load_frames  # noqa: E402


def replay(frames, masks, refiner, retry=False, n=3):
    oracle = Oracle(masks, frames=frames)
    cfg = EffChained(n, snap=1e-3, snap_r=8, snap_key=True, refiner=refiner, retry_empty=retry)
    out, info = zip(*cfg.run(oracle))
    return out, [i for i, x in enumerate(info) if x["retry"]], oracle.counts.heavy


def compare(frames, masks, gt, refiner):
    base, _, regular = replay(frames, masks, refiner)
    recovered, retries, calls = replay(frames, masks, refiner, retry=True)
    assert calls == regular + len(retries)
    # Counterfactual: also propagate through a missed keyframe. Start the replay
    # at the most recent detector call, which itself might have been a retry.
    bridge = list(recovered)
    misses = [retry - 1 for retry in retries]
    last = len(frames) - 1
    if last >= 3 and last % 3 == 0 and not recovered[last].any():
        # There is no following frame to log a retry on. If the chain was
        # already empty this extra warp will also produce an empty mask.
        misses.append(last)
    for t in misses:
        window = slice(t - 2 if t - 2 in retries else t - 3, t + 1)
        bridge[t] = replay(frames[window], masks[window], refiner, n=4)[0][-1]

    def score(out):
        return sum(iou(m, y) for m, y in zip(out, gt) if y.any())

    return (
        int(gt.any(axis=(1, 2)).sum()),
        regular,
        len(retries),
        score(base),
        score(recovered),
        score(bridge),
    )


def cuts(frames, masks, backgrounds, refiner):
    """Hard cuts on a scheduled keyframe with a controlled true-negative detector.

    The background images change the flow input. The detector output on them
    is fixed to empty, isolating any ghost introduced by propagation itself.
    """
    h, w = frames.shape[1:3]
    for name, background in backgrounds.items():
        tail = [cv2.resize(f, (w, h)) for f in background]
        x = np.concatenate([frames[:3], tail])
        y = np.concatenate([masks[:3], np.zeros((len(tail), h, w), bool)])
        out, retries, _ = replay(x, y, refiner, retry=True)
        retry_nonempty = sum(bool(m.any()) for m in out[3:])
        assert retry_nonempty == 0
        assert retries in ([], [4])
        # Extending the first keyframe by one extra step simulates the proposed fallback.
        bridge = replay(x[:4], y[:4], refiner, n=4)[0][-1]
        pixels = int(bridge.sum()) if retries else 0
        yield name, len(tail), len(retries), retry_nonempty, int(pixels > 0), pixels, h * w


def audit_backgrounds(root, seqs, backgrounds, out):
    """Check the detector actually returns empty masks on each resized background."""
    from keyframe_lab.ort_seg import OrtSegmenter

    model = OrtSegmenter("weights/yolo11m-seg_288x512_int8_npu.onnx", "npu", threads=4)
    if model.providers[0] != "VitisAIExecutionProvider":
        raise RuntimeError(model.providers)
    sizes = {load_frames(str(jpeg_dir(root, s)), max_frames=1).shape[1:3] for s in seqs}
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seq", "width", "frames", "person_detections", "pixels"])
        for name, frames in backgrounds.items():
            for h, w in sorted(sizes):
                pixels = [model(cv2.resize(frame, (w, h))).mask.sum() for frame in frames]
                writer.writerow([name, w, len(frames), np.count_nonzero(pixels), sum(pixels)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("davis_root", type=Path)
    p.add_argument("--run-root", type=Path, default=Path("runs/davis"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit-backgrounds", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(4)
    backgrounds = {
        name: load_frames(str(jpeg_dir(a.davis_root, name)), max_frames=6)
        for name in ("bear", "blackswan", "goat", "gold-fish")
    }
    with (ROOT / "docs/stage2/sequences.csv").open() as f:
        seqs = [r["seq"] for r in csv.DictReader(f) if r["kept"] == "True"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.audit_backgrounds:
        return audit_backgrounds(a.davis_root, seqs, backgrounds, a.out)
    val = set(split(a.davis_root, "val"))
    refiner = RefinerLite.load(ROOT / "models/refiner_lite_m288snap.onnx", onnx=True)
    with (
        a.out.open("w", newline="") as f,
        a.out.with_suffix(".cuts.csv").open("w", newline="") as g,
    ):
        scores, negatives = csv.writer(f), csv.writer(g)
        scores.writerow(
            "seq val scenario scored regular_calls retries base_sum retry_sum bridge_sum".split()
        )
        negatives.writerow(
            "seq background tail_frames retried retry_nonempty_frames bridge_nonempty bridge_pixels frame_pixels".split()
        )
        for s in seqs:
            root = a.run_root / s
            frames = load_frames(str(jpeg_dir(a.davis_root, s)))
            ref = MaskCache.load(root / "yolo11x-seg.npz").masks
            gt = person_gt(load_ids(a.davis_root, s), ref).mask
            masks = MaskCache.load(root / "yolo11m-seg_288x512_int8_npu@npu.npz").masks
            for offset in range(3):
                result = compare(frames[offset:], masks[offset:], gt[offset:], refiner)
                scores.writerow([s, int(s in val), f"offset{offset}", *result])
            # A deterministic failure injection, independent of the mask quality.
            dropped = masks.copy()
            dropped[3::15] = False
            result = compare(frames, dropped, gt, refiner)
            scores.writerow([s, int(s in val), "injected", *result])
            for row in cuts(frames, masks, backgrounds, refiner):
                negatives.writerow([s, *row])
            print(s, flush=True)


if __name__ == "__main__":
    main()
