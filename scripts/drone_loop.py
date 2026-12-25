"""Trackers steer a virtual 1280x720 camera through 4K drone recordings (Okutama-Action).

Every pipeline gets its own camera and its own simulated computer, starts on the same person in the
same frame, and then sees only what it points its camera at (keyframe_lab/virtual_camera.py). All
use the same guide, the same camera and the same matching rules.

    $env:PYTHONPATH='.'
    .venv-npu\\Scripts\\python.exe scripts/drone_loop.py cost                 # nothing else running!
    .venv-npu\\Scripts\\python.exe scripts/drone_loop.py run --part train --out runs/drone/dev
    .venv-npu\\Scripts\\python.exe scripts/drone_loop.py report runs/drone/dev

One JSON line per episode, pipeline and computer; finished videos are skipped, so an interrupted
run can be resumed. Columns of the report, averaged over episodes:

  view     share of the time the person is in the picture
  framed   ... in its middle: within a third of the width and of the height
  off      distance from the middle of the picture, px (median over an episode)
  >1 s     episodes in which the person was out of the picture for more than a second at a time
  right    share of the time the tracker is on the person; wrong: on somebody else. Judged on the
           picture that it used, however old; what the delay does shows in the other columns
  calls    detector calls per second
  busy     share of the time the onboard computer works. Above 100%: `live` looks and follows at
           the same time, for which a computer needs two units, such as a CPU and an accelerator.

The main table counts people on their feet, whom one would ask a drone to follow. --everybody adds
those who sit or lie down.

`run labels` puts the labels in the place of a tracker: what is then still lost, the camera, the
guide and the delay of the link lose.
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from keyframe_lab import okutama
from keyframe_lab.follow import LOCKED, LOST, Follow, FollowConfig, Follower, LiveFollower
from keyframe_lab.guide import GuideConfig
from keyframe_lab.onboard import Cost, Onboard
from keyframe_lab.virtual_camera import Flight

N = "weights/yolo11n-seg_384x640_int8_npu_lean.onnx"
M = "weights/yolo11m-seg_288x512_int8_npu_lean.onnx"
PIPELINES = {  # weights, live, follower settings
    "n": (N, False, dict(every=1, zoom=False)),
    "n-zoom": (N, False, dict(every=1)),
    "m": (M, False, dict(every=1, zoom=False)),
    "m-zoom": (M, False, dict(every=1)),
    "wait": (M, False, dict(every=3)),
    "live": (M, True, dict(every=3)),
}
LABELS = "labels"
COSTS = Path("runs/drone/cost.json")
VIEW = 1280, 720
RIGHT, WRONG, NOBODY, GONE = "rwn-"


def parse(name):
    """`live` or `live+every=6+max_change=0.7` -> (weights, live, FollowConfig)"""
    base, *extra = name.split("+")
    weights, live, over = PIPELINES[base]
    more = {k: json.loads(v) for k, v in (e.split("=") for e in extra)}
    return weights, live, FollowConfig(**{**over, **more})


def detectors(names):
    from keyframe_lab.ort_seg import OrtSegmenter

    weights = {parse(n)[0] for n in names if n != LABELS}
    return {w: OrtSegmenter(w, "npu", threads=1) for w in weights}


class Labels:
    """In place of an onboard computer: knows the label of every picture at once."""

    live = False

    def __init__(self, boxes, first, speed):
        self.boxes, self.first, self.speed = boxes, first, speed
        self.camera = None  # the camera it looks through, once there is one

    def start(self, frame, box):
        return Follow(LOCKED, box, 1.0, False)

    def offer(self, frame, t, hint=None):
        x0, y0, x1, y1 = self.boxes[self.first + round(t * okutama.FPS * self.speed)]
        x, y = self.camera.corner
        if not (x0 < x + VIEW[0] and x1 > x and y0 < y + VIEW[1] and y1 > y):  # or no label: nan
            return Follow(LOST, (0.0, 0.0, 1.0, 1.0), 0.0, False), t
        return Follow(LOCKED, (x0 - x, y0 - y, x1 - x, y1 - y), 1.0, False), t


# ---------------------------------------------------------------------- one episode
class Episode:
    def __init__(self, video, who, start, stop, feet, boxes, flights):
        self.key = dict(video=video, person=who, start=start, stop=stop, feet=feet)
        self.start, self.stop, self.who, self.boxes = start, stop, who, boxes
        self.flights, self.logs = flights, {k: [] for k in flights}
        self.now = {k: (RIGHT, []) for k in flights}  # verdict known now, those on their way
        self.calls, self.busy = dict.fromkeys(flights, 0), dict.fromkeys(flights, 0.0)

    def verdict(self, out, corner, i):
        if out.state == LOST:
            return GONE
        x, y = out.center[0] + corner[0], out.center[1] + corner[1]
        inside = [
            k for k, b in self.boxes.items() if b[i, 0] <= x <= b[i, 2] and b[i, 1] <= y <= b[i, 3]
        ]
        return RIGHT if self.who in inside else WRONG if inside else NOBODY

    def frame(self, i, picture, speed):
        t = (i - self.start) / speed / okutama.FPS
        x0, y0, x1, y1 = self.boxes[self.who][i]
        for k, f in self.flights.items():
            seen = f.see(picture, t)
            corner, (known, coming) = f.camera.corner, self.now[k]
            if seen is not None:
                out, when = seen
                coming.append((when, self.verdict(out, corner, i)))
                self.calls[k] += out.called
                background = f.computer.call if out.called and f.computer.live else 0.0
                self.busy[k] += when - f.link - t + background
            while coming and coming[0][0] <= t + 1e-9:
                known = coming.pop(0)[1]
            self.now[k] = known, coming
            dx = (x0 + x1) / 2 - corner[0] - VIEW[0] / 2
            dy = (y0 + y1) / 2 - corner[1] - VIEW[1] / 2
            self.logs[k].append((dx, dy, known))

    def rows(self):
        for k, log in self.logs.items():
            seconds = len(log) / okutama.FPS
            row = dict(self.key, pipeline=k[0], slow=k[1], seconds=round(seconds, 2))
            row |= summary(log)
            row |= dict(
                calls=round(self.calls[k] / seconds, 2), busy=round(self.busy[k] / seconds, 3)
            )
            yield row


def summary(log, rate=okutama.FPS):
    xy = np.array([r[:2] for r in log], float)
    known = np.array([r[2] for r in log])
    there = ~np.isnan(xy[:, 0])  # the person is in the recording
    d = np.abs(xy[there]) / (VIEW[0] / 2, VIEW[1] / 2)
    view, known = (d <= 1).all(1), known[there]
    edges = np.flatnonzero(np.diff(np.r_[False, ~view, False].astype(int)))
    out = dict(
        view=view.mean(),
        framed=(d <= 1 / 3).all(1).mean(),
        off=np.median(np.hypot(*xy[there].T)),
        off95=np.percentile(np.hypot(*xy[there].T), 95),
        away=max((edges[1::2] - edges[::2]) / rate, default=0.0),  # s, longest time out of view
        end=float(view[-1]),
        right=np.mean(known == RIGHT),
        wrong=np.mean(known == WRONG),
        lost=np.mean(known == GONE),
    )
    return {k: round(float(v), 4) for k, v in out.items()}


def fly(a, video):
    """All episodes of one video at once, so that it is decoded only once."""
    import cv2

    cv2.setNumThreads(1)
    count = okutama.length(a.part, video)
    boxes = okutama.tracks(a.part, video, count)
    todo = okutama.episodes(boxes, count, most=a.most)
    segs, costs = detectors(a.pipelines), json.loads(COSTS.read_text())
    guide = {k: json.loads(v) for k, v in (e.split("=") for e in a.guide)}
    active, lines, t0 = [], [], time.time()
    for i, picture in okutama.frames(a.part, video, todo[0][1], max(e[2] for e in todo)):
        for who, start, stop in todo:
            if start != i:
                continue
            flights = {}
            for name, slow in ((n, s) for n in a.pipelines for s in a.slow):
                if name == LABELS:
                    computer = Labels(boxes[who], start, a.speed)
                else:
                    weights, live, cfg = parse(name)
                    follower = (LiveFollower if live else Follower)(segs[weights], cfg)
                    computer = Onboard(follower, Cost(*costs[name.partition("+")[0]]), slow)
                f = flights[name, slow] = Flight.begin(
                    computer,
                    picture,
                    boxes[who][i],
                    VIEW,
                    GuideConfig(distance=None, **guide),
                    a.link,
                )
                if name == LABELS:
                    computer.camera = f.camera
            feet = okutama.on_feet(a.part, video, who, start, stop)
            active.append(Episode(video, who, start, stop, feet, boxes, flights))
        for e in active:
            if i > e.start and (i - e.start) % a.speed == 0:
                e.frame(i, picture, a.speed)
        for e in [e for e in active if e.stop == i + 1]:
            active.remove(e)
            lines += e.rows()
    for e in active:  # some files hold a few pictures less than they promise
        lines += e.rows()
    out = a.out / f"{video}.jsonl"
    part = out.with_suffix(".part")
    part.write_text("".join(json.dumps(r) + "\n" for r in lines))
    part.replace(out)
    print(f"{video}: {len(todo)} episodes, {time.time() - t0:.0f} s", flush=True)


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    if a.video:
        return fly(a, a.video)
    names = [v for v in okutama.videos(a.part) if not a.only or v in a.only]
    if a.part == "train":
        names = [v for v in names if v not in okutama.UNSURE]
    names = [v for v in names if not (a.out / f"{v}.jsonl").exists()]
    settings = {k: str(v) for k, v in vars(a).items() if k not in ("jobs", "video", "only")}
    (a.out / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")

    def launch(video):
        for _ in range(4):  # the NPU driver sometimes gives up on one process
            p = subprocess.run(
                [sys.executable, *sys.argv, "--video", video], capture_output=True, text=True
            )
            if p.returncode == 0:
                return print(p.stdout.strip().splitlines()[-1], flush=True)
            print(f"{video}: failed, trying again\n{p.stderr[-800:]}", flush=True)

    names.sort(key=lambda v: -okutama.length(a.part, v))
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(launch, names))
    report(argparse.Namespace(runs=[a.out], base=None, everybody=False))


# ---------------------------------------------------------------------- what a step costs
def cost(a):
    """What a step of every pipeline takes, median over windows of tuning videos; the pipelines take
    turns. These are the numbers that the simulated computers multiply:
    [step without a detection, step with one], and for a live follower
    [step, detection in the background, catching up through one more picture]."""
    import cv2

    cv2.setNumThreads(1)
    names, segs = a.pipelines, detectors(a.pipelines)
    times = {n: ([], [], []) for n in names}
    clips = [_windows(v) for v in a.only or ("1.2.7", "2.1.3", "2.2.9")]
    for turn in range(a.passes):
        for frames, moves, box in clips:
            live = {}
            for n in names:
                weights, is_live, cfg = parse(n)
                live[n] = (LiveFollower if is_live else Follower)(segs[weights], cfg)
                live[n].start(frames[0], box)
            for block in range(1, len(frames), 40):
                for n in names if (block // 40 + turn) % 2 else names[::-1]:
                    for k in range(block, min(block + 40, len(frames))):
                        _one_step(live[n], frames[k], moves[k], times[n])
    result = {}
    for n in names:
        result[n] = [round(float(np.median(v)), 2) if v else 0.0 for v in times[n]]
        if not parse(n)[1]:
            result[n].pop()
        print(f"{n:8s}" + "".join(f"{v:8.2f} ms" for v in result[n]))
    COSTS.parent.mkdir(parents=True, exist_ok=True)
    COSTS.write_text(json.dumps(result, indent=1) + "\n")


def _windows(video, most=240):
    """A camera kept on the first person of a video: pictures, camera motion, first box."""
    count = okutama.length("train", video)
    boxes = okutama.tracks("train", video, count)
    who, start, stop = okutama.episodes(boxes, count)[0]
    frames, moves, last = [], [], None
    for i, f in okutama.frames("train", video, start, min(start + most, stop)):
        b = boxes[who][i]
        if np.isnan(b[0]):
            break
        x = int(np.clip((b[0] + b[2] - VIEW[0]) / 2, 0, f.shape[1] - VIEW[0]))
        y = int(np.clip((b[1] + b[3] - VIEW[1]) / 2, 0, f.shape[0] - VIEW[1]))
        if last is None:
            last, box = (x, y), tuple(b - (x, y, x, y))
        H = np.eye(3)
        H[:2, 2] = last[0] - x, last[1] - y
        last = x, y
        frames.append(f[y : y + VIEW[1], x : x + VIEW[0]].copy())
        moves.append(H)
    return frames, moves, box


def _one_step(follower, frame, move, times):
    out = follower.step(frame, hint=move)
    if not hasattr(follower, "worker"):
        times[out.called].append(out.ms)
        return
    times[0].append(out.ms)
    if out.called:
        # Time the detection by itself: it shares the detector with the other pipelines.
        follower.worker.job.exception()
        t0 = time.perf_counter()
        follower.seg.instances(frame, out.region, follower.cfg.conf)
        times[1].append((time.perf_counter() - t0) * 1e3)
        if follower.patch is not None:
            state = dict(vars(follower))
            t0 = time.perf_counter()
            follower._move(follower.gray, None, 1.0)
            times[2].append((time.perf_counter() - t0) * 1e3)
            vars(follower).update(state)
    time.sleep(0.002)


# ---------------------------------------------------------------------- report
COLUMNS = ("view", "framed", "off", "gone", "right", "wrong", "lost", "calls", "busy")


def load(path):
    """A folder of results, or an archive of them in one file."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows = [json.loads(v) for p in files for v in p.open()]
    for r in rows:
        r["gone"] = float(r["away"] > 1)
    return rows


def report(a):
    rows = [r for f in a.runs for r in load(f) if r["feet"] or a.everybody]
    names = list(dict.fromkeys(r["pipeline"] for r in rows))
    print(f"{len({(r['video'], r['person'], r['start']) for r in rows})} episodes")
    print(f"{'computer':10s}{'pipeline':28s}" + "".join(f"{c:>8s}" for c in COLUMNS))
    for slow in sorted({r["slow"] for r in rows}):
        for n in names:
            some = [r for r in rows if r["slow"] == slow and r["pipeline"] == n]
            if some:
                m = {c: np.mean([r[c] for r in some]) for c in COLUMNS}
                cells = "".join(
                    f"{m[c]:8.1f}" if c in ("off", "calls") else f"{100 * m[c]:7.1f}%"
                    for c in COLUMNS
                )
                print(f"{f'{slow:g}x':10s}{n:28s}{cells}")
        if a.base:
            for n in names:
                if n != a.base:
                    print(f"          {n} minus {a.base}: " + difference(rows, slow, n, a.base))


def difference(rows, slow, one, other, keys=("view", "framed", "right"), n=20000):
    """Mean difference with a 95% interval from resampling videos, not episodes."""
    parts = []
    for key in keys:
        by = {}
        for r in rows:
            if r["slow"] == slow and r["pipeline"] in (one, other):
                by.setdefault((r["video"], r["person"], r["start"]), {})[r["pipeline"]] = r[key]
        d = [(k[0], v[one] - v[other]) for k, v in by.items() if len(v) == 2]
        videos = sorted({v for v, _ in d})
        total = np.array([sum(x for v, x in d if v == w) for w in videos])
        size = np.array([sum(v == w for v, _ in d) for w in videos])
        pick = np.random.default_rng(0).integers(0, len(videos), (n, len(videos)))
        lo, hi = np.percentile(total[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])
        mean = total.sum() / size.sum()
        parts.append(f"{key} {100 * mean:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    return "   ".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("run")
    q.add_argument("pipelines", nargs="*", default=["n", "n-zoom", "m-zoom", "wait", "live"])
    q.add_argument("--part", choices=("train", "test"), required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--slow", type=float, nargs="*", default=[1, 2, 4, 8])
    q.add_argument("--speed", type=int, default=1, help="use every n-th frame: faster people")
    q.add_argument("--link", type=float, default=0.0, help="delay of a radio link, s")
    q.add_argument("--guide", nargs="*", default=[], help="settings of the guide, gain=3")
    q.add_argument("--most", type=int, default=8, help="episodes per video")
    q.add_argument("--only", nargs="*", help="these videos")
    q.add_argument("--jobs", type=int, default=4)
    q.add_argument("--video", help=argparse.SUPPRESS)
    q = sub.add_parser("cost")
    q.add_argument("pipelines", nargs="*", default=list(PIPELINES))
    q.add_argument("--only", nargs="*", help="these videos")
    q.add_argument("--passes", type=int, default=5)
    q = sub.add_parser("report")
    q.add_argument("runs", type=Path, nargs="+")
    q.add_argument("--base")
    q.add_argument("--everybody", action="store_true")
    a = p.parse_args()
    {"run": run, "cost": cost, "report": report}[a.action](a)


if __name__ == "__main__":
    main()
