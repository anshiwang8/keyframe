"""Mask accuracy on videos this project never used (keyframe_lab/ytvos.py, mots.py), and on DAVIS.

Runs the pipelines of deadline_bench.py unchanged, with their NPU networks. Detections of whole
frames come from the caches of unseen_cache.py, detections of crops are computed when a pipeline
asks for one. Nothing here depends on timing. Labels are used for scoring only.

    $env:PYTHONPATH='.'
    $py = '.venv-npu\\Scripts\\python.exe'
    & $py scripts/unseen_study.py run --part dev --out runs/unseen/dev.jsonl
    & $py scripts/unseen_study.py run --part test --out runs/unseen/test.jsonl     # once, at the end
    & $py scripts/unseen_study.py report --out runs/unseen/test.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np

from keyframe_lab import mots, ytvos
from keyframe_lab.masks import unpack

BIG = "yolo11m-seg_288x512_int8_npu_lean@npu"
SMALL = "yolo11n-seg_384x640_int8_npu_lean@npu"
WEIGHTS = {k: f"weights/{k.removesuffix('@npu')}.onnx" for k in (BIG, SMALL)}
RHYTHMS = ("Keyframe 2", "Keyframe 2 fast", "Every 6th frame")  # every 3rd, 4th and 6th frame


def methods():
    """name -> (detector, spec of deadline_bench or the name of a detector for every frame)"""
    from scripts.deadline_bench import lean_configs

    c = lean_configs()
    new = c["kf2"]

    def but(**changes):
        return dict(new, settings=dict(new["settings"], **changes))

    return {
        "YOLO11n every frame": (SMALL, None),
        "YOLO11m every frame": (BIG, None),
        "Balanced": (BIG, c["kf_balanced"]),
        "Fast": (BIG, c["kf_fast"]),
        "Keyframe 2": (BIG, new),
        "Keyframe 2 fast": (BIG, c["kf2_fast"]),
        "Keyframe 2 live": (BIG, c["kf2_live"]),
        # what each part contributes
        "Keyframe 2 without edge network": (BIG, dict(new, edges=None)),
        "Keyframe 2 without memory": (BIG, but(looks=0)),
        "Keyframe 2 without zoom": (BIG, but(zoom=False)),
        # calls timed by the change of the picture, and a sparser fixed rhythm to compare with
        "Timed calls": (BIG, but(budget=64, every=8)),
        "Every 6th frame": (BIG, but(every=6)),
        # the every-frame references with the same help
        "YOLO11n every frame, with memory and zoom": (SMALL, but(every=1)),
        "YOLO11m every frame, with memory and zoom": (BIG, but(every=1)),
    }


class Detector:
    """Stands in for ort_seg.OrtSegmenter on one clip. Finds a frame by its content, so that a
    copy handed to a background thread works too."""

    def __init__(self, seg):
        self.seg, self.in_hw, self.providers = seg, seg.in_hw, seg.providers

    def bind(self, frames, masks):
        self.masks = {f[::7, ::5].tobytes(): m for f, m in zip(frames, masks, strict=True)}
        if len(self.masks) != len(frames):  # a still picture: identical frames, identical masks
            self.masks = {f[::7, ::5].tobytes(): m for f, m in zip(frames, masks)}

    def __call__(self, frame):
        from keyframe_lab.models import SegResult

        return SegResult(self.masks[frame[::7, ::5].tobytes()], 0.0)

    def mask(self, frame, region):
        return self.seg.mask(frame, region)


def load(part, name):
    """-> frames, {detector: masks}, {frame: label}, {frame: pixels to ignore} or None"""
    if part in ("dev", "test", "mots"):
        root = Path("runs/mots" if part == "mots" else "runs/ytvos") / name
        masks = {}
        for k in (BIG, SMALL):
            with np.load(root / f"{k}.npz") as z:
                masks[k] = unpack(z["masks"], int(z["width"]))
        if part == "mots":
            return mots.load_frames(name), masks, *mots.load_labels(name)
        return ytvos.load_frames(name), masks, ytvos.load_labels(name), None
    from keyframe_lab.cache import MaskCache
    from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
    from keyframe_lab.video import load_frames

    root = Path("runs/davis") / name
    masks = {k: MaskCache.load(root / f"{k}.npz").masks for k in (BIG, SMALL)}
    who = MaskCache.load(root / "yolo11x-seg.npz").masks  # which labelled objects are people
    label = person_gt(load_ids("data/DAVIS", name), who, 0.5).mask
    return load_frames(str(jpeg_dir("data/DAVIS", name))), masks, dict(enumerate(label)), None


def clips(part):
    if part in ("train", "val"):
        from scripts.sched_live_check import clips as davis

        return davis()[part == "val"]
    if part == "mots":
        return mots.videos()
    kept = json.loads(Path("runs/ytvos/kept.json").read_text())
    return [v for v in ytvos.videos(part) if v in kept]


def score(outputs, labels, ignore=None):
    """outputs: (mask, called, waited for the call) per frame. ignore: pixels of a frame that
    count neither for nor against a mask."""
    iou, stray = {}, {}
    for t, y in labels.items():
        m = outputs[t][0]
        if ignore is not None:
            m, y = m & ~ignore[t], y & ~ignore[t]
        if y.any():
            iou[t] = round(float(np.logical_and(m, y).sum() / np.logical_or(m, y).sum()), 5)
        else:
            stray[t] = round(float(m.mean()), 5)
    return dict(
        iou=iou,
        stray=stray,  # share of the frame marked although no labelled person is in it
        calls=[t for t, o in enumerate(outputs) if o[1]],
        waits=[t for t, o in enumerate(outputs) if o[2]],
    )


def run(a):
    import cv2

    from keyframe_lab.ort_seg import OrtSegmenter
    from scripts.run_npu_async import build

    cv2.setNumThreads(1)
    seg = {k: Detector(OrtSegmenter(w, "npu", threads=1)) for k, w in WEIGHTS.items()}
    if any(s.providers[0] != "VitisAIExecutionProvider" for s in seg.values()):
        raise RuntimeError("the NPU is not available")
    use = {k: v for k, v in methods().items() if not a.only or k in a.only}
    pipes = {k: build(s, 1, detector=seg[d])[0] for k, (d, s) in use.items() if s}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {json.loads(x)["clip"] for x in a.out.read_text().splitlines()}
    todo = [c for c in clips(a.part) if c not in done]
    for i, name in enumerate(todo):
        frames, masks, labels, ignore = load(a.part, name)
        for k, s in seg.items():
            s.bind(frames, masks[k])
        row = dict(part=a.part, clip=name, frames=len(frames), methods={})
        for k, (d, spec) in use.items():
            if spec is None:
                out = [(m, True, True) for m in masks[d]]
            else:
                out = [
                    (m, i["keyframe"], i["keyframe"] and not i.get("deferred", False))
                    for m, i in pipes[k].run(frames)
                ]
            row["methods"][k] = score(out, labels, ignore)
        with a.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{i + 1}/{len(todo)} {name}", flush=True)
    for p in pipes.values():
        p.close()


def pooled(rows, name):
    """Per clip: sum of IoU, labelled frames, calls, frames, frames that waited for a call."""
    m = [r["methods"][name] for r in rows]
    return np.array(
        [
            (sum(x["iou"].values()), len(x["iou"]), len(x["calls"]), r["frames"], len(x["waits"]))
            for x, r in zip(m, rows)
        ],
        float,
    )


def weights(n, draws=10_000, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws)])


def difference(rows, a, b, draws=10_000):
    """Pooled IoU of a minus b, 95% range over resampled clips, clips better and worse."""
    x, y = pooled(rows, a), pooled(rows, b)
    d, w = x[:, 0] - y[:, 0], weights(len(rows), draws)
    lo, hi = np.percentile((w @ d) / (w @ x[:, 1]), [2.5, 97.5])
    each = d / np.maximum(x[:, 1], 1)
    return (
        float(d.sum() / x[:, 1].sum()),
        float(lo),
        float(hi),
        int((each > 0.005).sum()),
        int((each < -0.005).sum()),
    )


def matched(rows, name, fixed, draws=10_000):
    """`name` against fixed cadences interpolated at its own number of calls, resampled together."""
    w = np.vstack([np.ones(len(rows)), weights(len(rows), draws)])

    def curve(k):
        p = pooled(rows, k)
        return (w @ p[:, 2]) / (w @ p[:, 3]), (w @ p[:, 0]) / (w @ p[:, 1])

    x, y = curve(name)
    grid = [curve(k) for k in fixed]
    d = np.empty(len(w))
    for i in range(len(w)):
        gx, gy = (np.array([g[j][i] for g in grid]) for j in (0, 1))
        o = np.argsort(gx)
        d[i] = y[i] - np.interp(x[i], gx[o], gy[o], left=np.nan, right=np.nan)
    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
    return float(d[0]), float(lo), float(hi)


def report(a):
    rows = [json.loads(x) for x in a.out.read_text().splitlines()]
    names = list(rows[0]["methods"])
    print(f"{len(rows)} clips, {sum(r['frames'] for r in rows)} frames")
    for k in names:
        p = pooled(rows, k)
        q = np.concatenate([list(r["methods"][k]["iou"].values()) for r in rows])
        s = [v for r in rows for v in r["methods"][k]["stray"].values()]
        print(
            f"{k:42s} IoU {p[:, 0].sum() / p[:, 1].sum():.4f}  per clip {np.mean(p[:, 0] / p[:, 1]):.4f}"
            f"  worst tenth {np.quantile(q, 0.1):.3f}  calls/frame {p[:, 2].sum() / p[:, 3].sum():.3f}"
            f"  waits {100 * p[:, 4].sum() / p[:, 3].sum():.1f}%  stray {100 * np.mean(s or [0]):.2f}%"
        )
    refs = ("YOLO11n every frame", "YOLO11m every frame", "Balanced", "Keyframe 2")
    for b in refs:
        print("minus", b)
        for k in names:
            if k != b and b in names and (b != "Keyframe 2" or k.startswith("Keyframe 2 ")):
                d, lo, hi, u, v = difference(rows, k, b)
                print(f"  {k:42s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  better {u}, worse {v}")
    if "Timed calls" in names:
        print(
            "Timed calls minus a fixed rhythm with as many calls: %+.4f [%+.4f, %+.4f]"
            % matched(rows, "Timed calls", RHYTHMS)
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("action", choices=["run", "report"])
    p.add_argument("--part", choices=["dev", "test", "mots", "train", "val"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    if a.action == "run" and not a.part:
        p.error("run needs --part")
    run(a) if a.action == "run" else report(a)


if __name__ == "__main__":
    main()
