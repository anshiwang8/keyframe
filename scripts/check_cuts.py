"""Does anybody stay on screen when the video cuts to a scene without people? (docs/unseen)

1. Artificial cuts. Each of the 36 DAVIS person clips is cut after 9 to 12 frames, so at every
   phase of the rhythm, to four DAVIS clips in which YOLO11m finds nobody
   (docs/validation/backgrounds.csv). Counts the frames after the cut that still show somebody.
2. The rule itself, keyframe2.is_cut, on footage that took no part in choosing it: the 81 test
   clips, the eight DAVIS validation clips and two crowd videos. 20,000 pairs of frames from
   different clips, and every pair of neighbouring frames. Labels are not read.

Detections come from the caches of docs/unseen, the small networks run on the CPU.

    $env:PYTHONPATH='.'
    .venv-sched\\Scripts\\python.exe scripts/check_cuts.py --out runs/unseen/cuts.json
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab import mots, ytvos
from keyframe_lab.davis import jpeg_dir
from keyframe_lab.keyframe2 import Keyframe2, is_cut, thumbnail
from keyframe_lab.video import load_frames

BACKGROUNDS = ("bear", "blackswan", "goat", "gold-fish")
AFTER = 14  # frames after the cut
CROWDS = ("MOTS20-09", "MOTS20-11")


class Cached:
    """A detector that looks its masks up by the content of the frame."""

    def __init__(self, frames, masks):
        self.by = {f[::7, ::5].tobytes(): m for f, m in zip(frames, masks, strict=True)}

    def __call__(self, frame):
        from keyframe_lab.models import SegResult

        return SegResult(self.by[frame[::7, ::5].tobytes()], 0.0)

    def mask(self, frame, region):
        x0, y0, x1, y1 = region
        out = np.zeros(frame.shape[:2], bool)
        out[y0:y1, x0:x1] = self(frame).mask[y0:y1, x0:x1]
        return out


def balanced():
    """The earlier pipeline with the settings of deadline_bench.kf_balanced -> callable(frame)"""
    from keyframe_lab.eff import EffChained, EffPipeline
    from keyframe_lab.refiner_lite import RefinerLite

    ref = RefinerLite.load("models/refiner_lite_m288snap.onnx", onnx=True)
    cfg = dict(snap=1e-3, snap_r=8, snap_key=True, snap_scale=4, margin=(0.08, 8))
    return lambda heavy: EffPipeline(heavy, EffChained(3, retry_empty=True, **cfg), ref)


def ghosts(clip):
    """-> {setting: [frames after the cut that show somebody, one number per cut]}"""
    from keyframe_lab.cache import MaskCache
    from keyframe_lab.edge_net import EdgeNet
    from scripts.unseen_study import BIG

    cv2.setNumThreads(1)
    frames = load_frames(str(jpeg_dir("data/DAVIS", clip)))
    masks = MaskCache.load(Path("runs/davis") / clip / f"{BIG}.npz").masks
    edges, older = EdgeNet.load("models/edge_net.onnx"), balanced()
    specs = json.loads(Path("docs/unseen/specs.json").read_text())
    h, w = frames.shape[1:3]
    out = {"Keyframe balanced": []} | {s["label"]: [] for s in specs}
    for name in BACKGROUNDS:
        scene = load_frames(str(jpeg_dir("data/DAVIS", name)), max_frames=AFTER)
        scene = [cv2.resize(f, (w, h)) for f in scene]
        for before in (9, 10, 11, 12):
            if not masks[before - 1].any():
                continue  # nobody to show
            x = [*frames[:before], *scene]
            y = [*masks[:before], *np.zeros((AFTER, h, w), bool)]
            heavy = Cached(x, y)
            pipe = older(heavy)
            shown = [pipe.step(f)[0].any() for f in x]
            out["Keyframe balanced"].append(int(sum(shown[before:])))
            for s in specs:
                pipe = Keyframe2(heavy, edges, **s["settings"])
                shown = [m.any() for m, _ in pipe.run(x)]
                pipe.close()
                out[s["label"]].append(int(sum(shown[before:])))
    return out


def rule(job):
    """-> frames flagged as cuts, neighbouring pairs, a few thumbnails with their predecessors"""
    kind, name = job
    cv2.setNumThreads(1)
    if kind == "davis":
        frames = load_frames(str(jpeg_dir("data/DAVIS", name)))
    else:
        frames = (mots if kind == "mots" else ytvos).load_frames(name)
    t = [thumbnail(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames]
    flagged, past = [], t[:1]
    for i in range(1, len(t)):
        cut = is_cut(t[i], past)
        flagged += [i] * cut
        past = [t[i], *([] if cut else past[:2])]
    some = np.linspace(0, len(t) - 1, 4).astype(int)
    return flagged, len(t) - 1, [t[max(0, i - 2) : i + 1][::-1] for i in some]


def main():
    from scripts.unseen_study import clips

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    jobs = [("davis", c) for c in clips("val")] + [("mots", c) for c in CROWDS]
    jobs += [("ytvos", c) for c in clips("test")]
    with Pool(a.workers) as pool:
        parts = pool.map(ghosts, clips("train") + clips("val"), chunksize=1)
        seen = pool.map(rule, jobs, chunksize=1)
    shown = {k: sum((r[k] for r in parts), []) for k in parts[0]}
    rng, noticed, pairs = np.random.default_rng(1), 0, 0
    while pairs < 20_000:
        i, j = rng.integers(len(seen), size=2)
        past, new = seen[i][2][rng.integers(4)], seen[j][2][rng.integers(4)][0]
        if i != j and new.shape == past[0].shape:
            noticed += is_cut(new, past)
            pairs += 1
    flagged = {name: r[0] for (_, name), r in zip(jobs, seen) if r[0]}
    result = dict(
        shown=shown,
        rule=dict(cuts=pairs, noticed=noticed, ordinary=sum(r[1] for r in seen), flagged=flagged),
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result) + "\n")
    for k, v in shown.items():
        print(
            f"{k:18s} {len(v)} cuts, frames showing somebody: mean {np.mean(v):.2f}, max {max(v)}"
        )
    print(result["rule"])


if __name__ == "__main__":
    main()
