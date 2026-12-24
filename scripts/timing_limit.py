"""How much could smarter timing of the detector calls gain over a fixed rhythm? (docs/unseen)

Measures what a mask loses for every frame it is carried: Keyframe 2 with a call on every 8th
frame, started at several phases, against a call on every frame. From these curves follows how
well any rhythm would do on each clip, and therefore the best rhythm per clip in hindsight, which
no rule that has to decide in advance can beat clip by clip. Tuning footage only.

    $env:PYTHONPATH='.'
    .venv-npu\\Scripts\\python.exe scripts/timing_limit.py run --out runs/unseen/timing.json
    .venv-npu\\Scripts\\python.exe scripts/timing_limit.py report --out runs/unseen/timing.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

LONGEST = 8
PHASES = (0, 2, 4, 6)
MOTS = ("MOTS20-02", "MOTS20-05")  # the other two are kept for checking the final pipeline


def losses(run, frames, labels, ignore):
    """-> [first half, second half of the clip][age - 1] = (summed loss of IoU, frames)"""
    from scripts.unseen_study import score

    def ious(start, every):
        shift = {t - start: y for t, y in labels.items() if t >= start}
        skip = ignore and {t - start: y for t, y in ignore.items() if t >= start}
        s = score(run(frames[start:], every), shift, skip)
        calls = np.array(s["calls"])
        return {t + start: (v, t - calls[calls <= t].max()) for t, v in s["iou"].items()}

    fresh = ious(0, 1)
    out = np.zeros((2, LONGEST - 1, 2))
    middle = np.median(list(fresh)) if fresh else 0
    for start in PHASES:
        for t, (v, age) in ious(start, LONGEST).items():
            if age:
                out[int(t >= middle), age - 1] += fresh[t][0] - v, 1
    return out


def run(a):
    import cv2

    from keyframe_lab.ort_seg import OrtSegmenter
    from scripts.run_npu_async import build
    from scripts.unseen_study import BIG, WEIGHTS, Detector, clips, load, methods

    cv2.setNumThreads(1)
    seg = Detector(OrtSegmenter(WEIGHTS[BIG], "npu", threads=1))
    spec = methods()["Keyframe 2"][1]
    pipes = {
        n: build(dict(spec, settings=dict(spec["settings"], every=n, zoom=False)), 1, seg)[0]
        for n in (1, LONGEST)
    }

    def play(frames, every):
        return [(m, i["keyframe"], True) for m, i in pipes[every].run(frames)]

    res = {}
    for part, names in (("mots", MOTS), ("dev", clips("dev")), ("train", clips("train"))):
        for name in names:
            frames, masks, labels, ignore = load(part, name)
            seg.bind(frames, masks[BIG])
            table = losses(play, frames, labels, ignore)
            res[f"{part}:{name}"] = [[[round(s, 4), int(n)] for s, n in half] for half in table]
            print(part, name, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        "{\n" + ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in res.items()) + "\n}\n"
    )


def rhythm_loss(table):
    """(ages, 2) sums and counts -> mean loss of a call on every N-th frame, N = 1 .. LONGEST."""
    s, n = table.T
    ages = np.arange(1, LONGEST)
    by_age = np.interp(np.arange(LONGEST), [0, *ages[n > 0]], [0, *(s[n > 0] / n[n > 0])])
    return np.cumsum(by_age) / np.arange(1, LONGEST + 1)


def limits(res, targets=(1 / 4, 1 / 3)):
    """-> (loss by age for each kind of footage, loss of the fixed rhythms, {calls per frame:
    (gain of the best rhythm per clip in hindsight, gain if it is chosen on one half of each clip
    and used on the other)}). The kinds of footage count equally."""
    # clips with labels in both halves at every age, so that both choices can be made
    res = {k: np.array(v, float) for k, v in res.items()}
    res = {k: v for k, v in res.items() if (v[..., 1] > 0).all()}
    names = list(res)
    kind = np.array([k.split(":")[0] for k in names])
    size = np.array([res[k][..., 1].sum() for k in names])
    w = np.zeros(len(names))
    for k in np.unique(kind):
        w[kind == k] = size[kind == k] / size[kind == k].sum() / len(np.unique(kind))
    whole, first, second = (
        np.array([rhythm_loss(pick(res[k])) for k in names])
        for pick in (lambda v: v.sum(0), lambda v: v[0], lambda v: v[1])
    )
    calls = 1 / np.arange(1, LONGEST + 1)
    fixed = w @ whole
    rows = np.arange(len(names))

    def gain(choose, use, target):
        """The best rhythm per clip for a price per call, at the price that gives `target` calls."""
        best = None
        for price in np.geomspace(1e-4, 1, 600):
            pick = np.argmin(choose + price * calls, 1)
            x, y = w @ calls[pick], w @ use[rows, pick]
            if best is None or abs(x - target) < abs(best[0] - target):
                best = x, y
        return float(np.interp(best[0], calls[::-1], fixed[::-1]) - best[1])

    by_age = {
        k: np.divide(*sum(res[n].sum(0) for n in names if n.startswith(k)).T)
        for k in ("dev", "train", "mots")
    }
    out = {}
    for t in targets:
        halves = gain(first, second, t), gain(second, first, t)
        out[t] = gain(whole, whole, t), sum(halves) / 2
    return by_age, fixed, out


def report(a):
    res = json.loads(a.out.read_text())
    by_age, fixed, gains = limits(res)
    print("loss of IoU after carrying a mask for 1, 2, ... frames")
    for k, v in by_age.items():
        print(f"  {k:6s}", " ".join(f"{x:+.4f}" for x in v))
    print("fixed rhythm, call on every N-th frame:", " ".join(f"{x:.4f}" for x in fixed))
    for t, (best, honest) in gains.items():
        print(f"{t:.2f} calls per frame: best rhythm per clip in hindsight {best:+.4f},", end=" ")
        print(f"chosen on the other half of the clip {honest:+.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("action", choices=["run", "report"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args) if args.action == "run" else report(args)
