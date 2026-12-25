"""Following a person on a slower computer, on the recorded drone flights of UAV123.

A camera takes 30 pictures per second, whatever the computer does. At every one of them, the newest
estimate that the computer has finished is compared with where the person is now. Detections are
real, the time they take is simulated (keyframe_lab/onboard.py, costs from drone_loop.py).

    $env:PYTHONPATH='.'
    .venv-npu\\Scripts\\python.exe scripts/follow_slow.py run --part dev --out runs/follow/slow_dev
    .venv-npu\\Scripts\\python.exe scripts/follow_slow.py report runs/follow/slow_dev --base wait

Columns, averaged over clips (each clip counts once):
  now      share of camera pictures in which the newest estimate lies on the person
  then     the same against where the person was when the picture for it was taken
  lost     share of pictures at which the follower reports the person as lost
  calls    detector calls per second; used: share of pictures that the computer took on
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from drone_loop import COSTS, detectors, parse
from keyframe_lab.follow import LOST, Follower, LiveFollower
from keyframe_lab.onboard import Cost, Onboard
from keyframe_lab.uav123 import clips, split

ROOT, FPS = "data/UAV123", 30.0
COLUMNS = ("now", "then", "lost", "calls", "used")


def on_target(out, box):
    x, y = out.center
    return out.state != LOST and box[0] <= x <= box[2] and box[1] <= y <= box[3]


def follow(a, clip):
    """All pipelines and computers on one clip, so that it is read only once."""
    import cv2

    cv2.setNumThreads(1)
    segs, costs = detectors(a.pipelines), json.loads(COSTS.read_text())
    gt, runs = clip.boxes(), {}
    for name in a.pipelines:
        weights, live, cfg = parse(name)
        for slow in a.slow:
            follower = (LiveFollower if live else Follower)(segs[weights], cfg)
            runs[name, slow] = Onboard(follower, Cost(*costs[name.partition("+")[0]]), slow)
    log = {k: dict(now=[], then=[], lost=[], calls=0, used=0) for k in runs}
    known = {}
    for i, frame in enumerate(clip.frames()):
        t, seen = i / FPS, not np.isnan(gt[i]).any()
        for k, computer in runs.items():
            if i == 0:
                known[k] = [(0.0, computer.start(frame, gt[0]))]
                continue
            got, r = computer.offer(frame, t), log[k]
            if got:
                known[k].append((got[1], got[0]))
                r["calls"] += got[0].called
                r["used"] += 1
                if seen:
                    r["then"].append(on_target(got[0], gt[i]))
            if seen:
                while len(known[k]) > 1 and known[k][1][0] <= t + 1e-9:
                    known[k].pop(0)
                r["now"].append(on_target(known[k][0][1], gt[i]))
                r["lost"].append(known[k][0][1].state == LOST)
    seconds = (len(clip) - 1) / FPS
    rows = []
    for (name, slow), r in log.items():
        row = dict(clip=clip.name, scene=clip.scene, pipeline=name, slow=slow)
        row |= {c: round(float(np.mean(r[c])), 4) for c in ("now", "then", "lost")}
        rows.append(
            row
            | dict(calls=round(r["calls"] / seconds, 2), used=round(r["used"] / seconds / FPS, 4))
        )
    out = a.out / f"{clip.name}.jsonl"
    part = out.with_suffix(".part")
    part.write_text("".join(json.dumps(r) + "\n" for r in rows))
    part.replace(out)


def run(a):
    chosen = split(clips(ROOT))[a.part == "test"]
    if a.clip:
        return follow(a, next(c for c in chosen if c.name == a.clip))
    a.out.mkdir(parents=True, exist_ok=True)
    todo = sorted((c for c in chosen if not (a.out / f"{c.name}.jsonl").exists()), key=len)[::-1]

    def launch(clip):
        for _ in range(4):  # the NPU driver sometimes gives up on one process
            t0 = time.time()
            p = subprocess.run(
                [sys.executable, *sys.argv, "--clip", clip.name], capture_output=True, text=True
            )
            if p.returncode == 0:
                return print(f"{clip.name}: {time.time() - t0:.0f} s", flush=True)
            print(f"{clip.name}: failed, trying again\n{p.stderr[-600:]}", flush=True)

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(launch, todo))
    report(argparse.Namespace(run=a.out, base=None))


def load(path):
    """A folder of results, or an archive of them in one file."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    return [json.loads(line) for f in files for line in f.open()]


def report(a):
    rows = load(a.run)
    names = list(dict.fromkeys(r["pipeline"] for r in rows))
    print(f"{len({r['clip'] for r in rows})} clips")
    print(f"{'computer':10s}{'pipeline':24s}" + "".join(f"{c:>8s}" for c in COLUMNS))
    for slow in sorted({r["slow"] for r in rows}):
        for n in names:
            some = [r for r in rows if r["slow"] == slow and r["pipeline"] == n]
            m = {c: np.mean([r[c] for r in some]) for c in COLUMNS}
            cells = "".join(
                f"{m[c]:8.1f}" if c == "calls" else f"{100 * m[c]:7.1f}%" for c in COLUMNS
            )
            print(f"{f'{slow:g}x':10s}{n:24s}{cells}")
            if a.base and n != a.base:
                mean, lo, hi, up, down = difference(rows, slow, n, a.base)
                print(
                    f"{'':10s}  {100 * mean:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}] "
                    f"against {a.base}, better in {up} clips, worse in {down}"
                )


def difference(rows, slow, one, other, key="now", n=20000):
    """Mean difference with a 95% interval from resampling flights, not frames or clips."""
    by = {}
    for r in rows:
        if r["slow"] == slow and r["pipeline"] in (one, other):
            by.setdefault((r["scene"], r["clip"]), {})[r["pipeline"]] = r[key]
    d = [(scene, v[one] - v[other]) for (scene, _), v in by.items()]
    scenes = sorted({s for s, _ in d})
    total = np.array([sum(x for s, x in d if s == w) for w in scenes])
    size = np.array([sum(s == w for s, _ in d) for w in scenes])
    pick = np.random.default_rng(0).integers(0, len(scenes), (n, len(scenes)))
    lo, hi = np.percentile(total[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])
    x = np.array([v for _, v in d])
    return x.mean(), lo, hi, int((x > 0.01).sum()), int((x < -0.01).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("run")
    q.add_argument("pipelines", nargs="*", default=["n", "n-zoom", "m-zoom", "wait", "live"])
    q.add_argument("--part", choices=("dev", "test"), required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--slow", type=float, nargs="*", default=[1, 2, 4, 8])
    q.add_argument("--jobs", type=int, default=4)
    q.add_argument("--clip", help=argparse.SUPPRESS)
    q = sub.add_parser("report")
    q.add_argument("run", type=Path)
    q.add_argument("--base")
    a = p.parse_args()
    {"run": run, "report": report}[a.action](a)


if __name__ == "__main__":
    main()
