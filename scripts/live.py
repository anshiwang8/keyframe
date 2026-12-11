"""Stage 3 live demo: three panels, each with a scrolling graph underneath.

  1. Big model alone (YOLO11x-seg). Runs in a background thread; each mask is shown when it
     finishes, so it is always several frames stale and jumps when a new one lands.
  2. Small model every frame (YOLO11n-seg). Current, but less accurate.
  3. Keyframe method: the same big-model results as panel 1, warped forward through buffered
     DIS flows to the current frame when they land (catch-up, after Li et al., CVPR 2018),
     and kept moving with per-frame flow in between.

Graphs: live webcam has no ground truth, so they show mask staleness (frames since the input
the mask came from), per-frame ms of each panel's own work, flow confidence (forward-backward
consistency), and a grey tick each time a big-model result lands. DAVIS replay (--davis) adds
per-frame IoU against the hand labels.

All three share one CPU, so the small model's per-frame cost slows the other panels a little.
Isolated numbers come from scripts/bench_pipeline.py.

    python scripts/live.py                                  # webcam 0, people
    python scripts/live.py --target cup                     # person car cat dog ball bottle cup
    python scripts/live.py --davis data/DAVIS --seq dance-twirl --record docs/demo.mp4
    python scripts/live.py --heavy weights/yolo11x-seg.onnx --device dml   # Radeon iGPU, see README

Keys: q quits.
"""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab.flow import DISFlow
from keyframe_lab.masks import iou
from keyframe_lab.models import TARGETS, YoloPersonSegmenter
from keyframe_lab.online import AsyncCatchUp

p = argparse.ArgumentParser()
p.add_argument("--source", default="0", help="webcam index or video path")
p.add_argument("--davis", help="DAVIS root: replay a sequence at --fps with IoU vs its labels")
p.add_argument("--seq", default="dance-twirl")
p.add_argument(
    "--cache-root",
    default="runs/davis",
    help="heavy caches, used to pick which DAVIS objects are people",
)
p.add_argument("--fps", type=float, default=24, help="replay rate for --davis and video files")
p.add_argument("--loops", type=int, default=2, help="--davis: play the sequence this many times")
p.add_argument("--heavy", default="weights/yolo11x-seg.pt")
p.add_argument("--tiny", default="weights/yolo11n-seg.pt")
p.add_argument(
    "--device", default="cpu", help="cpu, or dml (ONNX Runtime DirectML, needs an .onnx big model)"
)
p.add_argument(
    "--target", default="person", choices=sorted(TARGETS), help="ball = COCO sports ball"
)
p.add_argument(
    "--flow", default="medium", help="DIS preset[@scale]; fast@0.5 is ~13x cheaper but tracks worse"
)
p.add_argument("--long-side", type=int, default=640)
p.add_argument(
    "--torch-threads", type=int, default=None, help="leave a core free for capture + flow"
)
p.add_argument("--history", type=int, default=150, help="frames shown in the graphs")
p.add_argument("--record", help="write the composite to this mp4")
p.add_argument("--headless", action="store_true", help="no window (for --record on a server)")
a = p.parse_args()

if a.torch_threads:
    import torch

    torch.set_num_threads(a.torch_threads)


def resize(f):
    s = a.long_side / max(f.shape[:2])
    return cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else f


# ------------------------------------------------------------------ frame source
gt_masks = None
if a.davis:
    from keyframe_lab.davis import jpeg_dir, load_ids

    files = sorted(jpeg_dir(a.davis, a.seq).glob("*.jpg"))
    clip = [resize(cv2.imread(str(f))) for f in files]
    h, w = clip[0].shape[:2]
    ids = load_ids(a.davis, a.seq)
    cache = Path(a.cache_root) / a.seq / "yolo11x-seg.npz"
    if cache.exists():  # same person selection as the offline evaluation (see davis.py)
        from keyframe_lab.cache import MaskCache
        from keyframe_lab.davis import person_gt

        target = person_gt(ids, MaskCache.load(cache).masks).mask
    else:  # every labeled object counts; pick a clip whose labeled objects are the target
        target = ids > 0
    gt_masks = [
        cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        for m in target
    ]

    def frames():
        for _ in range(a.loops):
            for i, f in enumerate(clip):
                yield f, i
else:
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")

    def frames():
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield resize(f), None


paced = (
    bool(a.davis) or not a.source.isdigit()
)  # files and replays play at --fps; a webcam paces itself

# ------------------------------------------------------------------ drawing
RED, BLUE, GREEN = (60, 60, 230), (230, 140, 40), (60, 200, 60)
WHITE, YELLOW, CYAN = (255, 255, 255), (0, 210, 230), (230, 200, 60)


def paint(f, m, color, title, sub):
    out = f.copy()
    if m is not None:
        out[m] = (0.45 * out[m] + 0.55 * np.array(color)).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, color, 2)
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1, cv2.LINE_AA)
    cv2.putText(out, sub, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA)
    return out


def graph(width, height, series, ticks, n):
    """series: (label, deque of values, color, y max). ticks: deque of bools (big model landed)."""
    g = np.full((height, width, 3), 24, np.uint8)
    pad, top, bot = 6, 22, 6
    ph = height - top - bot
    x = lambda i: pad + int(i * (width - 2 * pad) / max(n - 1, 1))  # noqa: E731
    for frac in (0.25, 0.5, 0.75, 1.0):
        y = top + ph - int(frac * ph)
        cv2.line(g, (pad, y), (width - pad, y), (45, 45, 45), 1)
    off = n - len(ticks)
    for i, tk in enumerate(ticks):
        if tk:
            cv2.line(g, (x(i + off), top), (x(i + off), top + ph), (95, 95, 95), 1)
    lx = 8
    for label, vals, color, ymax in series:
        off = n - len(vals)
        pts = [
            (x(i + off), top + ph - int(min(max(v / ymax, 0), 1) * ph))
            for i, v in enumerate(vals)
            if v == v
        ]
        if len(pts) > 1:
            cv2.polylines(g, [np.array(pts, np.int32)], False, color, 1, cv2.LINE_AA)
        last = next((v for v in reversed(vals) if v == v), None)
        txt = (
            label if last is None else f"{label} {last:.2f}" if ymax <= 1 else f"{label} {last:.0f}"
        )
        cv2.putText(g, txt, (lx, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        lx += int(7.5 * len(txt)) + 12
    return g


# ------------------------------------------------------------------ run
it = frames()
first, _ = next(it)
heavy = YoloPersonSegmenter(a.heavy, device=a.device, target=a.target)
tiny = YoloPersonSegmenter(a.tiny, target=a.target)
heavy.warmup(first)
tiny.warmup(first)
preset, _, scale = a.flow.partition("@")
eng = AsyncCatchUp(heavy, DISFlow(preset, float(scale or 1)), confidence=True)
H = a.history
hist = {
    k: deque(maxlen=H)
    for k in ("iou_h", "iou_t", "iou_k", "stale_h", "ms_t", "ms_k", "conf", "tick")
}
writer, fps, last = None, 0.0, time.perf_counter()
key_t = None  # frame index of the big-model input currently shown in panel 1
try:
    for frame, gi in it:
        t_start = time.perf_counter()
        warped, stale, info = eng.step(frame)
        small = tiny(frame)
        if info.keyframe:
            key_t = eng.t - eng.last_latency_frames
        conf = np.nan
        if eng.conf is not None:
            region = (
                warped if warped is not None and warped.any() else np.ones(eng.conf.shape, bool)
            )
            conf = float(eng.conf[region].mean())
        hist["tick"].append(info.keyframe)
        hist["stale_h"].append(np.nan if key_t is None else eng.t - key_t)
        hist["ms_t"].append(small.ms)
        hist["ms_k"].append(info.ms)
        hist["conf"].append(conf)
        if gt_masks is not None:
            g = gt_masks[gi]
            hist["iou_h"].append(iou(stale, g) if stale is not None else np.nan)
            hist["iou_t"].append(iou(small.mask, g))
            hist["iou_k"].append(iou(warped, g) if warped is not None else np.nan)

        d, hms = eng.last_latency_frames, eng.last_heavy_ms
        lag = (
            f"{hms:.0f} ms per result, lands {d} frames late"
            if d is not None
            else "waiting for first result"
        )
        p1 = paint(frame, stale, RED, "1. big model alone (YOLO11x-seg)", lag)
        p2 = paint(
            frame,
            small.mask,
            BLUE,
            "2. small model every frame (YOLO11n-seg)",
            f"{small.ms:.0f} ms per frame",
        )
        p3 = paint(
            frame,
            warped,
            GREEN,
            "3. big model + DIS flow (keyframes)",
            f"{info.ms:.1f} ms/frame cheap path | flow buffer {eng.buffer_bytes / 1e6:.1f} MB | {fps:.1f} fps",
        )
        w = frame.shape[1]
        gh = max(140, frame.shape[0] // 3)
        s1 = [("stale frames", hist["stale_h"], RED, 30)]
        s2 = [("ms/frame", hist["ms_t"], BLUE, 100)]
        s3 = [("ms/frame", hist["ms_k"], CYAN, 100), ("flow conf", hist["conf"], YELLOW, 1.0)]
        if gt_masks is not None:
            s1.insert(0, ("IoU", hist["iou_h"], WHITE, 1.0))
            s2.insert(0, ("IoU", hist["iou_t"], WHITE, 1.0))
            s3.insert(0, ("IoU", hist["iou_k"], WHITE, 1.0))
        graphs = np.hstack([graph(w, gh, s, hist["tick"], H) for s in (s1, s2, s3)])
        comp = np.vstack([np.hstack([p1, p2, p3]), graphs])
        for k in (1, 2):
            cv2.line(comp, (k * w, 0), (k * w, comp.shape[0]), (0, 0, 0), 2)

        if a.record:
            if writer is None:
                Path(a.record).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    a.record, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, comp.shape[1::-1]
                )
            writer.write(comp)
        if not a.headless:
            cv2.imshow("keyframe: big model | small model | big model + flow", comp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if paced:
            time.sleep(max(0.0, 1 / a.fps - (time.perf_counter() - t_start)))
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
finally:
    eng.close()
    if not a.davis:
        cap.release()
    if writer:
        writer.release()
    if not a.headless:
        cv2.destroyAllWindows()
if gt_masks is not None and hist["iou_k"]:
    print(
        f"mean IoU, last {len(hist['iou_k'])} frames: big alone {np.nanmean(hist['iou_h']):.3f} | "
        f"small {np.nanmean(hist['iou_t']):.3f} | big + flow {np.nanmean(hist['iou_k']):.3f}"
    )
