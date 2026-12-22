"""Closed-loop person following on UAV123: only the first frame's box is given.

Every configuration uses the same detector, matching rules and search logic
(keyframe_lab/follow.py), and is never re-initialized. One JSON line per clip holds the
per-frame trace; finished clips are skipped, so an interrupted run can be resumed.

    $env:PYTHONPATH='.'
    python scripts/follow_uav123.py run zoom3 full1 --part dev --weights .../yolo11m-seg_288x512_int8_npu.onnx
    python scripts/follow_uav123.py run full1 --tag @n --part dev --weights .../yolo11n-seg_384x640_int8_npu.onnx
    python scripts/follow_uav123.py time zoom3@M.onnx full1@N.onnx --part dev      # CPU and wall time
    python scripts/follow_uav123.py report --part dev

Report columns, averaged over clips (each clip counts once):
  on target   frames whose predicted center lies inside the labelled box
  AUC         mean over IoU thresholds 0..1 of the share of frames above it (UAV123 "success")
  P20         share of frames with a center error of at most 20 px (UAV123 "precision")
  wrong       frames reported as locked or coasting with no overlap at all
Frames where the target is out of sight are left out of all four.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab.follow import LOST, FollowConfig, Follower, _iou
from keyframe_lab.uav123 import clips, split

CONFIGS = {
    "full1": dict(zoom=False, every=1),
    "full3": dict(zoom=False, every=3),
    "full6": dict(zoom=False, every=6),
    "zoom1": dict(every=1),
    "zoom3": dict(every=3),
    "zoom6": dict(every=6),
    "zoom10": dict(every=10),
    "zoom15": dict(every=15),
    "zoom3_nocam": dict(every=3, camera=None),
    "zoom6_nocam": dict(every=6, camera=None),
    "zoom10_nocam": dict(every=10, camera=None),
    "zoom3_nocolor": dict(every=3, w_color=0.0, min_color=0.0),
}


def parse(name):
    """`zoom3` or `zoom3+person_frac=0.25+min_crop=216` (overrides for tuning)."""
    base, *extra = name.split("+")
    over = {k: json.loads(v) for k, v in (e.split("=") for e in extra)}
    return FollowConfig(**{**CONFIGS[base], **over})


def run_clip(seg, cfg, clip, count=None):
    gt = clip.boxes()
    f = Follower(seg, cfg)
    rows, ms = [], []
    for t, frame in enumerate(clip.frames(count)):
        out = f.start(frame, gt[0]) if t == 0 else f.step(frame)
        ms.append(out.ms)
        g = gt[t]
        if np.isnan(g).any():
            iou = err = inside = None
        else:
            cx, cy = out.center
            iou = round(_iou(out.box, g), 3)
            err = round(float(np.hypot(cx - (g[0] + g[2]) / 2, cy - (g[1] + g[3]) / 2)), 1)
            inside = bool(g[0] <= cx <= g[2] and g[1] <= cy <= g[3])
        rows.append((iou, err, inside, out.state, out.called, out.camera_ok))
    cols = list(zip(*rows))
    keys = ("iou", "err", "inside", "state", "called", "camera_ok")
    return {k: list(v) for k, v in zip(keys, cols)}, ms


def time_clips(a):
    """CPU and wall time per frame. Frames are decoded in blocks outside the timed span; the
    configurations take turns block by block, so background load hits all of them alike."""
    from keyframe_lab.ort_seg import OrtSegmenter

    cv2.setNumThreads(a.threads)
    chosen = split(clips(a.root))[a.part == "test"]
    chosen = [c for c in chosen if not a.clips or c.name in a.clips]
    segs, runs = {}, []
    for item in a.configs:  # config or config@weights
        name, _, weights = item.partition("@")
        weights = weights or a.weights
        if weights not in segs:
            segs[weights] = OrtSegmenter(
                weights, a.device, threads=a.threads, cache_dir=a.cache_dir
            )
        runs.append((item, parse(name), segs[weights]))
    cpu = {k: 0.0 for k, *_ in runs}
    wall = {k: [] for k, *_ in runs}
    calls = {k: 0 for k, *_ in runs}
    count = 0
    for clip in chosen:
        gt, n = clip.boxes(), min(a.frames or 240, len(clip))
        live = {k: Follower(seg, cfg) for k, cfg, seg in runs}
        for b in range(0, n, 60):
            block = [cv2.imread(str(clip.path(i))) for i in range(b, min(b + 60, n))]
            for k, *_ in runs if (b // 60) % 2 else runs[::-1]:
                f, skip = live[k], b == 0
                if skip:
                    f.start(block[0], gt[0])
                c0 = time.process_time()
                for frame in block[skip:]:
                    out = f.step(frame)
                    wall[k].append(out.ms)
                    calls[k] += out.called
                cpu[k] += time.process_time() - c0
            count += len(block) - (b == 0)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, *_ in runs:
        row = dict(
            config=k,
            part=a.part,
            clips=len(chosen),
            frames=count,
            threads=a.threads,
            calls_per_frame=round(calls[k] / count, 4),
            cpu_ms=round(cpu[k] * 1e3 / count, 2),
            wall_ms=round(float(np.mean(wall[k])), 2),
            wall_p95=round(float(np.percentile(wall[k], 95)), 2),
        )
        rows.append(row)
        print(row, flush=True)
    with (a.out / f"timing_{a.part}.jsonl").open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


def run(a):
    from keyframe_lab.ort_seg import OrtSegmenter

    cv2.setNumThreads(4)
    chosen = split(clips(a.root))[a.part == "test"]
    if a.clips:
        chosen = [c for c in chosen if c.name in a.clips]
    seg = OrtSegmenter(a.weights, a.device, threads=4, cache_dir=a.cache_dir)
    for name in a.configs:
        cfg, path = parse(name), a.out / a.part / f"{name}{a.tag}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if path.exists():
            done = {json.loads(line)["clip"] for line in path.read_text().splitlines()}
        t0 = time.time()
        for clip in (c for c in chosen if c.name not in done):
            trace, ms = run_clip(seg, cfg, clip, a.frames)
            row = dict(
                clip=clip.name,
                scene=clip.scene,
                config=vars(cfg),
                device=seg.providers[0],
                ms_mean=round(float(np.mean(ms[1:])), 2),
                ms_p95=round(float(np.percentile(ms[1:], 95)), 2),
                **trace,
            )
            with path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(f"{name}: {(time.time() - t0) / 60:.1f} min", flush=True)
        print(line(name + a.tag, load(path)), flush=True)


def load(path):
    return {r["clip"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def clip_scores(r):
    seen = [i for i, v in enumerate(r["iou"]) if v is not None and i > 0]
    iou = np.array([r["iou"][i] for i in seen])
    err = np.array([r["err"][i] for i in seen])
    inside = np.array([r["inside"][i] for i in seen])
    lost = np.array([r["state"][i] == LOST for i in seen])
    # A lost target has no usable position, wherever the last known box happens to be.
    iou, inside, near = np.where(lost, 0, iou), inside & ~lost, (err <= 20) & ~lost
    return dict(
        on=inside.mean(),
        auc=np.mean([(iou > x).mean() for x in np.linspace(0, 1, 21)]),
        p20=near.mean(),
        wrong=((iou == 0) & ~lost).mean(),
        lost=lost.mean(),
        calls=np.mean(r["called"][1:]),
        kept=float(inside[-min(30, len(inside)) :].mean() > 0.5),
    )


def table(rows):
    return {
        k: np.array([clip_scores(r)[k] for r in rows.values()]) for k in clip_scores(_any(rows))
    }


def _any(rows):
    return next(iter(rows.values()))


def line(name, rows):
    s = table(rows)
    ms = np.mean([r["ms_mean"] for r in rows.values()])
    return (
        f"{name:34s} clips {len(rows):2d}  on target {s['on'].mean():.3f}  AUC {s['auc'].mean():.3f}  "
        f"P20 {s['p20'].mean():.3f}  wrong {s['wrong'].mean():.3f}  lost {s['lost'].mean():.3f}  "
        f"ends on target {int(s['kept'].sum()):2d}  calls/frame {s['calls'].mean():.3f}  ms {ms:.1f}"
    )


def compare(a_rows, b_rows, key="on", n=20000):
    """Mean difference a - b with a 95% interval from resampling flights, not frames."""
    names = sorted(set(a_rows) & set(b_rows))
    d = np.array([clip_scores(a_rows[c])[key] - clip_scores(b_rows[c])[key] for c in names])
    scenes = [a_rows[c]["scene"] for c in names]
    groups = [np.flatnonzero(np.array(scenes) == s) for s in sorted(set(scenes))]
    rng = np.random.default_rng(0)
    sums, sizes = np.array([d[g].sum() for g in groups]), np.array([len(g) for g in groups])
    pick = rng.integers(0, len(groups), (n, len(groups)))
    boot = sums[pick].sum(1) / sizes[pick].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean(), lo, hi, int((d > 0.01).sum()), int((d < -0.01).sum())


def report(a):
    files = sorted((a.out / a.part).glob("*.jsonl"))
    data = {f.stem: load(f) for f in files if not a.configs or f.stem in a.configs}
    for name, rows in data.items():
        print(line(name, rows))
    if a.base in data:
        print(f"\nDifference in on-target share against {a.base} (95% interval over flights)")
        for name, rows in data.items():
            if name != a.base:
                m, lo, hi, up, down = compare(rows, data[a.base])
                print(
                    f"{name:34s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  clips better {up}, worse {down}"
                )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("action", choices=("run", "time", "report"))
    p.add_argument("--threads", type=int, default=1, help="OpenCV and ORT threads for `time`")
    p.add_argument("--tag", default="", help="appended to the result file name, e.g. @n")
    p.add_argument("configs", nargs="*")
    p.add_argument("--part", choices=("dev", "test"), default="dev")
    p.add_argument("--root", default="data/UAV123")
    p.add_argument("--weights")
    p.add_argument("--device", default="npu")
    p.add_argument("--cache-dir")
    p.add_argument("--frames", type=int, help="stop every clip after this many frames")
    p.add_argument("--clips", nargs="*")
    p.add_argument("--base", default="full1")
    p.add_argument("--out", type=Path, default=Path("runs/follow"))
    a = p.parse_args()
    {"run": run, "time": time_clips, "report": report}[a.action](a)


if __name__ == "__main__":
    main()
