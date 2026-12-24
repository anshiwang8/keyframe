"""Render a side-by-side mask video with a live IoU graph underneath, from cached masks.

The default comparison replays cached NPU detections, recomputes DIS and the refiner,
and displays actual detector calls and mask IoU. Use --npu-refiner for the measured
INT8 configuration, or omit it to preview the FP32 refiner on CPU.

CPU and custom panels show three graphs, one line per panel: IoU vs DAVIS labels
(full width), then compute per frame (ms, log scale, so keyframe spikes show) and total
compute so far (s). Compute is the cost model: the calls the strategy made for that frame
times the median ms per call from --bench. Grey ticks mark the keyframe panel's keyframes.

Panels are strategy specs, so any config can be plugged in without touching this file:

    NAME [key=value ...] [label='shown title'] [flow=medium|fast@0.5|...]
         [cache=MODEL_CACHE] [key_ms=MS] [cheap_ms=MS]

NAME is a short name (heavy, tiny, hold_last, warp_chained, warp_straight, late_hold_last,
catchup_chained, catchup_straight) or `module:Class` for any class with the Strategy
protocol (run(oracle) yields (mask, info)). Other key=values go to its constructor.

    python scripts/render_video.py --seq motocross-jump parkour bike-packing tennis \\
        --gif docs/video/keyframe.gif --gif-seqs motocross-jump parkour --gif-width 880 --gif-fps 8
    python scripts/render_video.py --preset cpu --seq parkour      # Stage 5 cloud CPU panels
    python scripts/render_video.py --preset deadline --seq parkour --npu-refiner \\
        --out docs/video/deadline.mp4   # deadline-study panels (docs/sched/deadline)
    python scripts/render_video.py --preset keyframe2 --seq parkour \\
        --out docs/video/keyframe2.mp4  # Keyframe 2 against both YOLO models (docs/unseen)
    python scripts/render_video.py --seq tennis \\
        --panel "heavy" --panel "tiny" --panel "warp_chained n=8 flow=fast@0.5 label='new best config'"
    python scripts/render_video.py --davis data/DAVIS_ball --cache-root runs/davis_ball --seq soccerball --gt all

Costs in the panel headers come from --bench (median per-call ms) and each panel's key_ms /
cheap_ms; mj=MJ adds measured energy per frame and switches the bottom-right graph to energy.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from keyframe_lab import latency, strategies
from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
from keyframe_lab.evaluate import CostModel
from keyframe_lab.flow import DISFlow
from keyframe_lab.masks import iou

DEADLINE_PLAN = Path(__file__).resolve().parents[1] / "docs/sched/deadline/all36_bestperf/plan.json"
KEYFRAME2_SPECS = Path(__file__).resolve().parents[1] / "docs/unseen/specs.json"
DEADLINE_LABELS = {
    "fixed_fast": "Keyframe, fast snap",
    "early_rescue": "Anticipate sync, fast snap + rescue",
}


class DeadlineReplay:
    """Replay the archived synchronous specs, without rebuilding training-time configs."""

    name = "deadline"

    def __init__(self, config):
        label = DEADLINE_LABELS[config]
        specs = json.loads(DEADLINE_PLAN.read_text(encoding="utf-8"))["specs"]
        (self.spec,) = [s for s in specs if s["label"] == label]
        if self.spec["mode"] not in ("eff", "refresh") or self.spec.get("deferred"):
            raise ValueError(f"Expected synchronous eff/refresh: {label}")
        self.refiner_path = self.spec["refiner"]
        self.refiner = None

    def run(self, oracle):
        from keyframe_lab.eff import EffChained
        from keyframe_lab.models import SegResult
        from keyframe_lab.refiner_lite import RefinerLite
        from keyframe_lab.refresh import RefreshPipeline
        from keyframe_lab.thumbnail import ThumbnailPolicy

        spec = self.spec
        if self.refiner is None:
            self.refiner = RefinerLite.load(self.refiner_path, onnx=True)
        cfg = EffChained(
            spec["n"],
            snap=spec["snap"],
            snap_r=spec["snap_r"],
            snap_key=spec["snap_key"],
            retry_empty=spec["retry_empty"],
            snap_scale=spec["snap_scale"],
            refiner=self.refiner,
        )
        if spec["mode"] == "eff":
            yield from cfg.run(oracle)
            return

        # Synchronous detection runs before the next input is pulled. Index by position,
        # not pixels: repeated images can still have distinct cache rows.
        t = 0

        def frames():
            nonlocal t
            for t in range(oracle.num_frames):
                yield oracle.frame(t)

        def heavy(frame):
            return SegResult(oracle.heavy(t), 0)

        policy = ThumbnailPolicy(spec["trigger_model"], spec["tau"], spec["variant"])
        pipe = RefreshPipeline(heavy, cfg, self.refiner, policy, rescue=spec["rescue"])
        try:
            yield from pipe.run(frames())
        finally:
            pipe.close()


class Keyframe2Replay:
    """Keyframe 2 with its measured settings. Detections of whole frames come from the cache, those
    of a part of the frame and the edge network run on the NPU."""

    name = "keyframe2"

    class Detector:
        def __init__(self, seg):
            self.seg, self.in_hw, self.providers = seg, seg.in_hw, seg.providers

        def __call__(self, frame):
            from keyframe_lab.models import SegResult

            return SegResult(self.oracle.heavy(self.t), 0)

        def mask(self, frame, region):
            self.oracle.heavy(self.t)  # a detector call like any other: count it
            return self.seg.mask(frame, region)

    def __init__(self, index=0):
        self.spec = json.loads(KEYFRAME2_SPECS.read_text(encoding="utf-8"))[index]
        if self.spec["settings"].get("background"):
            raise ValueError("only the synchronous settings can be replayed frame by frame")
        self.pipe = None

    def run(self, oracle):
        if self.pipe is None:
            from keyframe_lab.ort_seg import OrtSegmenter
            from scripts.run_npu_async import build

            self.detector = self.Detector(OrtSegmenter(self.spec["heavy"], "npu", threads=1))
            self.pipe, _ = build(self.spec, 1, detector=self.detector)
        self.detector.oracle = oracle

        def frames():  # a look happens before the next frame is pulled
            for self.detector.t in range(oracle.num_frames):
                yield oracle.frame(self.detector.t)

        yield from self.pipe.run(frames())


REGISTRY = {
    "heavy": strategies.HeavyEveryFrame,
    "tiny": strategies.TinyEveryFrame,
    "hold_last": strategies.HoldLast,
    "warp_chained": strategies.WarpChained,
    "warp_straight": strategies.WarpStraight,
    "late_hold_last": latency.LateHoldLast,
    "catchup_chained": latency.CatchUpChained,
    "catchup_straight": latency.CatchUpStraight,
    "deadline": DeadlineReplay,
    "keyframe2": Keyframe2Replay,
}

# Same models as docs/validation/specs.json. Battery measurements describe a session,
# so the video reports exact call counts instead of assigning flat energy to each frame.
NPU_PANELS = [
    "heavy cache=yolo11n-seg_384x640_int8_npu@npu label='YOLO11n every frame' short=YOLO11n",
    "heavy cache=yolo11m-seg_288x512_int8_npu@npu label='YOLO11m every frame' short=YOLO11m",
    "keyframe_lab.eff:EffChained n=3 snap=0.001 snap_r=8 snap_key=True retry_empty=True "
    "refiner_path=models/refiner_lite_m288snap.onnx cache=yolo11m-seg_288x512_int8_npu@npu "
    "label='Keyframe' short=Keyframe",
]
NPU_NOTE = "White outline = DAVIS label   ·   Color = prediction"
CPU_NOTE = "compute = calls x median ms per call on a 4-core CPU (docs/bench, docs/lean)"
DEADLINE_PANELS = [
    NPU_PANELS[1],
    "deadline config=fixed_fast cache=yolo11m-seg_288x512_int8_npu@npu label='Fixed + fast snap'",
    "deadline config=early_rescue cache=yolo11m-seg_288x512_int8_npu@npu "
    "label='Anticipate + rescue'",
]
# The compute study (docs/compute): lean exports of both detectors and "Keyframe balanced".
COMPUTE_PANELS = [
    "heavy cache=yolo11n-seg_384x640_int8_npu_lean@npu label='YOLO11n every frame' short=YOLO11n",
    "heavy cache=yolo11m-seg_288x512_int8_npu_lean@npu label='YOLO11m every frame' short=YOLO11m",
    "keyframe_lab.eff:EffChained n=3 snap=0.001 snap_r=8 snap_key=True retry_empty=True "
    "snap_scale=4 margin=(0.08,8) refiner_path=models/refiner_lite_m288snap.onnx "
    "cache=yolo11m-seg_288x512_int8_npu_lean@npu label='Keyframe balanced' short=Keyframe",
]
KEYFRAME2_PANELS = [
    *COMPUTE_PANELS[:2],
    "keyframe2 cache=yolo11m-seg_288x512_int8_npu_lean@npu label='Keyframe 2' short='Keyframe 2'",
]
DEADLINE_NOTE = "White outline = DAVIS label   ·   Both keyframe methods use fast snap"
# Stage 5 cloud CPU setup (the README video before Stage 6).
CPU_PANELS = [
    "heavy label='Big model every frame (YOLO11x-seg)' short='Big model'",
    "tiny label='Small model every frame (YOLO11n-seg)' short='Small model'",
    # Stage 5 best (docs/lean): YOLO11m-seg INT8 384x640 on every 3rd frame, DIS ultrafast in the
    # mask's grown box. key_ms / cheap_ms are its measured medians (docs/lean/summary.csv).
    "keyframe_lab.lean:LeanChained n=3 preset=ultrafast scale=1 roi=True cache=yolo11m-seg_384x640_int8@cpu "
    "key_ms=144.8 cheap_ms=1.58 label='Stage 5: m INT8 every 3rd + ROI flow' short='Stage 5'",
]
# Categorical slots 1-4 of the dark palette (validated: scripts in the dataviz guide), BGR
# for OpenCV. Identity also shows in the legend text and panel titles, never color alone.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05"]
SURFACE, TEXT, TEXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
GT_COLOR = "#efefef"
RETRY_COLOR = "#ffca55"


def hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))


def bgr(h: str) -> tuple[int, int, int]:
    return hex_rgb(h)[::-1]


@dataclass
class Panel:
    spec: str
    label: str
    flow: str | None
    strategy: object
    color: str
    masks: list = field(default_factory=list)
    infos: list = field(default_factory=list)
    ious: list = field(default_factory=list)
    detector_calls: list = field(default_factory=list)
    frame_ms: list = field(default_factory=list)  # cost-model ms spent on each frame
    breakdown: dict = field(default_factory=dict)  # avg ms/frame per call type
    ms_per_frame: float = 0.0
    mj_per_frame: float | None = None  # measured energy per frame (docs/energy), flat
    short_label: str | None = None

    @property
    def short(self) -> str:
        return self.short_label or self.label.split(" (")[0].split(":")[0]


def parse_spec(spec: str):
    name, *rest = shlex.split(spec)
    kw = {}
    for tok in rest:
        k, _, v = tok.partition("=")
        try:
            kw[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            kw[k] = v
    label = kw.pop("label", None)
    flow = kw.pop("flow", None)
    opts = {k: kw.pop(k) for k in ("cache", "key_ms", "cheap_ms", "short", "mj") if k in kw}
    if name in REGISTRY:
        cls = REGISTRY[name]
    else:
        mod, _, cname = name.partition(":")
        cls = getattr(importlib.import_module(mod), cname)
    strat = cls(**kw)
    if label is None:
        params = getattr(strat, "params", {}) or {}
        label = (
            strat.name
            + "".join(f" {k}={v}" for k, v in params.items())
            + (f" ({flow})" if flow else "")
        )
    return strat, label, flow, opts


def load_clip(davis, cache_root, seq, gt_mode, load_tiny=True):
    files = sorted(jpeg_dir(davis, seq).glob("*.jpg"))
    frames = np.stack([cv2.imread(str(f)) for f in files])
    run = Path(cache_root) / seq
    heavy = MaskCache.load(run / "yolo11x-seg.npz")
    tiny = MaskCache.load(run / "yolo11n-seg.npz") if load_tiny else None
    ids = load_ids(davis, seq)
    gt = person_gt(ids, heavy.masks).mask if gt_mode == "person" else ids > 0
    if frames.shape[1:3] != heavy.masks.shape[1:]:
        raise SystemExit(f"{seq}: frames {frames.shape[1:3]} vs cache {heavy.masks.shape[1:]}")
    return frames, heavy, tiny, gt, heavy.meta.fps, run


CALLS = (
    ("heavy", "big"),
    ("tiny", "small"),
    ("flow", "flow"),
    ("warp", "warp"),
    ("refine", "refiner"),
)


def run_panels(
    specs,
    frames,
    heavy,
    tiny,
    gt,
    cost: CostModel,
    bench: dict,
    run_dir: Path,
    refiner=None,
    *,
    skip_empty_gt=False,
):
    """Replay each spec. Per-frame compute is the cost model applied to the calls the
    strategy made between two yields, i.e. the calls it needed to produce that frame.

    Per-panel options in the spec: cache=NAME uses runs/.../<seq>/NAME.npz as the keyframe
    model instead of yolo11x-seg; key_ms=MS bills each keyframe call at MS instead of the
    big model's bench time; cheap_ms=MS bills every frame that ran the cheap path (flow,
    warp, refiner) at a flat MS, for strategies timed end to end (e.g. lean.LeanChained)."""
    stores: dict[str, strategies.FlowStore] = {}
    panels = []
    scored = gt.any(axis=(1, 2)) if skip_empty_gt else np.ones(len(frames), bool)
    for i, spec in enumerate(specs):
        strat, label, flow, opts = parse_spec(spec)
        if refiner is not None and getattr(strat, "refiner_path", None):
            strat.refiner = refiner
        key_masks = heavy.masks
        if "cache" in opts:
            key_masks = MaskCache.load(run_dir / f"{opts['cache']}.npz").masks
            if key_masks.shape != frames.shape[:3]:
                raise ValueError(f"{opts['cache']}: masks {key_masks.shape} vs {frames.shape[:3]}")
        store = None
        if flow:
            if flow not in stores:
                preset, _, scale = flow.partition("@")
                stores[flow] = strategies.FlowStore(frames, DISFlow(preset, float(scale or 1)))
            store = stores[flow]
        flow_ms = bench.get("flow_ms", {}).get(flow, store.median_ms if store else 0.0)
        c = CostModel(
            float(opts.get("key_ms", cost.heavy_ms)),
            cost.tiny_ms,
            flow_ms,
            cost.warp_ms,
            cost.refine_ms,
        )
        unit = {
            "heavy": c.heavy_ms,
            "tiny": c.tiny_ms,
            "flow": c.flow_ms,
            "warp": c.warp_ms,
            "refine": c.refine_ms,
        }
        cheap = opts.get("cheap_ms")
        oracle = strategies.Oracle(key_masks, tiny.masks if tiny else None, frames, store)
        p = Panel(
            spec,
            label,
            flow,
            strat,
            SERIES[i % len(SERIES)],
            short_label=opts.get("short"),
            mj_per_frame=float(opts["mj"]) if "mj" in opts else None,
        )
        prev = {k: 0 for k in unit}
        spent = {name: 0.0 for _, name in CALLS} | {"keyframe": 0.0, "flow+warp": 0.0}
        for t, (m, info) in enumerate(strat.run(oracle)):
            p.masks.append(m)
            p.infos.append(info)
            p.ious.append(iou(m, gt[t]) if m is not None and scored[t] else np.nan)
            d = {k: getattr(oracle.counts, k) - prev[k] for k in unit}
            p.detector_calls.append(d["heavy"] + d["tiny"])
            prev = {k: getattr(oracle.counts, k) for k in unit}
            ms = 0.0
            for k, name in CALLS:
                if k == "heavy" and "cache" in opts:
                    name = "keyframe"
                if cheap is not None and k in ("flow", "warp", "refine"):
                    continue
                spent[name] += d[k] * unit[k]
                ms += d[k] * unit[k]
            if cheap is not None and (d["flow"] or d["warp"] or d["refine"]):
                spent["flow+warp"] += float(cheap)
                ms += float(cheap)
            p.frame_ms.append(ms)
        T = len(frames)
        p.ms_per_frame = sum(p.frame_ms) / T
        p.breakdown = {k: v / T for k, v in spent.items() if v}
        panels.append(p)
    return panels


# ------------------------------------------------------------------ drawing
class Fonts:
    def __init__(self, scale=1.0):
        for regular, bold in [
            ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
            ("arial.ttf", "arialbd.ttf"),
        ]:
            try:
                self.title = ImageFont.truetype(bold, int(15 * scale))
                self.body = ImageFont.truetype(regular, int(13 * scale))
                self.small = ImageFont.truetype(regular, int(11 * scale))
                return
            except OSError:
                continue
        self.title = self.body = self.small = ImageFont.load_default()


def overlay(frame, mask, color, gt):
    out = frame.copy()
    if mask is not None and mask.any():
        c = np.array(bgr(color), np.float32)
        out[mask] = (0.5 * out[mask] + 0.5 * c).astype(np.uint8)
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, bgr(color), 2, cv2.LINE_AA)
    cs, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, bgr(GT_COLOR), 1, cv2.LINE_AA)
    return out


def keyframes(panels):
    """Per panel that runs the big model on some frames but not all: which frames are keyframes.
    The first such panel's keyframes become the graph's ticks."""
    out = {}
    for p in panels:
        ks = [bool(i.get("keyframe", i.get("since_key") == 0)) for i in p.infos]
        if 0 < sum(ks) < len(ks):
            out[id(p)] = ks
    return out


GRAPH_H = 170  # each graph row


def _plot(
    canvas, texts, fonts, box, title, series, t, T, ymax, yfmt, log=False, ticks=None, ylabels=()
):
    """One live line chart in `box` = (x0, y0, x1, y1): title + per-series current value on
    top, recessive grid, lines drawn up to frame t, a dot on the current value, a cursor."""
    x0, y0, x1, y1 = box
    gx0, gx1, gy0, gy1 = x0 + 44, x1 - 16, y0 + 58, y1 - 10
    if log:
        lo, hi = np.log10(1.0), np.log10(ymax)
        Y = lambda v: int(gy1 - (np.log10(max(v, 1.0)) - lo) / (hi - lo) * (gy1 - gy0))  # noqa: E731
    else:
        Y = lambda v: int(gy1 - min(v / ymax, 1.0) * (gy1 - gy0))  # noqa: E731
    X = lambda k: int(gx0 + k * (gx1 - gx0) / max(T - 1, 1))  # noqa: E731
    for v in ylabels:
        cv2.line(canvas, (gx0, Y(v)), (gx1, Y(v)), bgr(GRID), 1)
        texts.append(((x0 + 6, Y(v) - 7), yfmt(v), fonts.small, TEXT2))
    if ticks:
        for k in range(t + 1):
            if ticks[k]:
                cv2.line(canvas, (X(k), gy1), (X(k), gy1 + 6), bgr(TEXT2), 1)
    cv2.line(canvas, (X(t), gy0 - 4), (X(t), gy1), bgr(TEXT2), 1)
    texts.append(((gx0, y0 + 6), title, fonts.body, TEXT))
    lx = gx0
    for color, vals, label, cur in series:
        pts = [(X(k), Y(v)) for k, v in enumerate(vals[: t + 1]) if v == v]
        if len(pts) > 1:
            cv2.polylines(
                canvas, [np.array(pts, np.int32)], False, bgr(SURFACE), 4, cv2.LINE_AA
            )  # 2px ring
            cv2.polylines(canvas, [np.array(pts, np.int32)], False, bgr(color), 2, cv2.LINE_AA)
        if pts:
            cv2.circle(canvas, pts[-1], 4, bgr(color), -1, cv2.LINE_AA)
        txt = f"{label}: {cur}"
        cv2.rectangle(canvas, (lx, y0 + 34), (lx + 10, y0 + 44), bgr(color), -1)
        texts.append(((lx + 15, y0 + 31), txt, fonts.small, TEXT))
        lx += int(fonts.small.getlength(txt)) + 32


def _mean_label(scores):
    return f"{np.nanmean(scores):.3f}" if np.isfinite(scores).any() else "—"


def comparison(t, frames, gt, panels, seq, fonts, pw, speed, keys, note):
    """The three NPU panels share a fixed canvas even when source aspect ratios differ."""
    head, ph, width = 64, round(pw * 9 / 16), 3 * pw
    h, w = frames.shape[1:3]
    scale = min(pw / w, ph / h)
    ih, iw = round(h * scale), round(w * scale)
    y = head + (ph - ih) // 2
    graph = head + ph
    bottom = graph + GRAPH_H
    canvas = np.full((bottom + 78, width, 3), bgr(SURFACE), np.uint8)
    total = len(frames)
    texts = []
    for i, p in enumerate(panels):
        x = i * pw
        left = x + (pw - iw) // 2
        img = overlay(frames[t], p.masks[t], p.color, gt[t])
        canvas[y : y + ih, left : left + iw] = cv2.resize(
            img, (iw, ih), interpolation=cv2.INTER_AREA
        )
        cv2.rectangle(canvas, (x, 0), (x + pw - 1, 4), bgr(p.color), -1)
        texts.append(((x + 14, 10), p.label, fonts.title, TEXT))
        calls = sum(p.detector_calls[: t + 1])
        score = f"{p.ious[t]:.2f}" if np.isfinite(p.ious[t]) else "—"
        sub = f"IoU {score}    ·    YOLO calls {calls} / {t + 1}"
        texts.append(((x + 14, 36), sub, fonts.body, TEXT))

    k = panels[-1]
    retry = k.infos[t]["retry"]
    between = "edge network" if isinstance(k.strategy, Keyframe2Replay) else "refiner"
    tag = "Retry" if retry else "YOLO11m" if k.detector_calls[t] else f"Flow + {between}"
    if not k.masks[t].any():
        tag += "   ·   empty mask"
    x = 2 * pw + 12
    cv2.rectangle(
        canvas,
        (x, y + 10),
        (x + 18 + int(fonts.body.getlength(tag)), y + 41),
        bgr(RETRY_COLOR if retry else SURFACE),
        -1,
    )
    texts.append(((x + 9, y + 15), tag, fonts.body, SURFACE if retry else TEXT))

    _plot(
        canvas,
        texts,
        fonts,
        (0, graph, width, bottom),
        "Mask IoU by frame    ·    Legend shows the mean so far",
        [(p.color, p.ious, p.short, _mean_label(p.ious[: t + 1])) for p in panels],
        t,
        total,
        1.0,
        lambda v: f"{v:.1f}",
        ylabels=(0, 0.5, 1),
    )
    timeline = "Anticipate calls" if isinstance(k.strategy, DeadlineReplay) else "Keyframe calls"
    texts.append(((14, bottom + 10), timeline, fonts.body, TEXT))
    # One slot per frame. Retry calls are highlighted separately.
    start = max(160, int(fonts.body.getlength(timeline)) + 28)
    slot = (width - start - 16) / total
    for j in range(total):
        color = GRID if j <= t else "#232323"
        if j <= t and k.detector_calls[j]:
            color = RETRY_COLOR if k.infos[j]["retry"] else k.color
        cv2.rectangle(
            canvas,
            (int(start + j * slot), bottom + 12),
            (int(start + (j + 1) * slot) - 2, bottom + 28),
            bgr(color),
            -1,
        )
    footer = (
        f"DAVIS 2017   /   {seq}   ·   Frame {t + 1} of {total}   ·   {speed:g}x speed   ·   {note}"
    )
    texts.append(((14, bottom + 46), footer, fonts.small, TEXT2))
    if any(info["retry"] for info in k.infos):
        cv2.rectangle(
            canvas, (width - 120, bottom + 47), (width - 103, bottom + 62), bgr(RETRY_COLOR), -1
        )
        texts.append(((width - 95, bottom + 45), "Retry", fonts.small, TEXT))
    im = Image.fromarray(canvas[..., ::-1])
    draw = ImageDraw.Draw(im)
    for xy, txt, font, fill in texts:
        draw.text(xy, txt, font=font, fill=fill)
    return np.asarray(im)[..., ::-1].copy()


def compose(t, frames, gt, panels, seq, fonts, pw, speed, keys, note):
    h0, w0 = frames.shape[1:3]
    ph = int(round(pw * h0 / w0))
    head = 44
    ticks = next(iter(keys.values()), None)
    tick_name = next((p.short for p in panels if id(p) in keys), "")
    W = pw * len(panels)
    H = head + ph + 2 * GRAPH_H + 26
    T = len(frames)
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:] = bgr(SURFACE)
    texts = []
    big = next(
        (
            p.ms_per_frame
            for p in panels
            if isinstance(p.strategy, strategies.HeavyEveryFrame) and "cache=" not in p.spec
        ),
        None,
    )
    energy = all(p.mj_per_frame is not None for p in panels)
    for i, p in enumerate(panels):
        x = i * pw
        img = overlay(frames[t], p.masks[t], p.color, gt[t])
        canvas[head : head + ph, x : x + pw] = cv2.resize(
            img, (pw, ph), interpolation=cv2.INTER_AREA
        )
        cv2.rectangle(canvas, (x + 10, 12), (x + 22, 24), bgr(p.color), -1)
        texts.append(((x + 28, 8), p.label, fonts.title, TEXT))
        parts = (
            " + ".join(f"{k} {v:.0f}" for k, v in p.breakdown.items())
            if len(p.breakdown) > 1
            else ""
        )
        sub = f"avg {p.ms_per_frame:.0f} ms/frame" + (f" = {parts}" if parts else "")
        if p.mj_per_frame is not None:
            sub += f"  ·  {p.mj_per_frame:.0f} mJ/frame"
        if big and p.ms_per_frame < big * 0.99:
            sub += f"  ·  {big / p.ms_per_frame:.1f}x cheaper than big"
        texts.append(((x + 10, 27), sub, fonts.small, TEXT2))
        if id(p) in keys:
            sk = p.infos[t].get("since_key")
            tag = (
                "KEYFRAME: model ran"
                if keys[id(p)][t]
                else "waiting for first big-model result"
                if sk is None
                else f"{sk} frame{'s' if sk != 1 else ''} since keyframe"
            )
            tw = int(fonts.small.getlength(tag))
            cv2.rectangle(canvas, (x + 8, head + 8), (x + 16 + tw, head + 26), bgr(SURFACE), -1)
            texts.append(((x + 12, head + 10), tag, fonts.small, TEXT))

    def mean_so_far(v):
        seen = [q for q in v[: t + 1] if q == q]
        return np.mean(seen) if seen else np.nan

    # row 1: accuracy, full width
    y = head + ph
    fmt_iou = lambda v: "—" if v != v else f"{v:.2f}"  # noqa: E731
    _plot(
        canvas,
        texts,
        fonts,
        (0, y, W, y + GRAPH_H),
        "Accuracy: IoU vs DAVIS hand labels, per frame (white outline above = label)",
        [
            (
                p.color,
                p.ious,
                p.short,
                f"{fmt_iou(p.ious[t])} (mean {fmt_iou(mean_so_far(p.ious))})",
            )
            for p in panels
        ],
        t,
        T,
        1.0,
        lambda v: f"{v:.1f}",
        ticks=ticks,
        ylabels=(0, 0.25, 0.5, 0.75, 1.0),
    )
    # row 2: resources, two charts side by side (different units, so never one dual-axis chart)
    y += GRAPH_H
    if energy:  # whole-laptop energy above idle, on battery, mean per frame (docs/energy)
        cum = [np.arange(1, T + 1) * p.mj_per_frame / 1000 for p in panels]
        right, unit = "Energy so far, joules (whole laptop, on battery, above idle)", "J"
    else:
        cum = [np.cumsum(p.frame_ms) / 1000 for p in panels]
        right, unit = "Total compute so far, seconds", "s"
    cmax = max(float(c[-1]) for c in cum) * 1.05
    top = max(max(p.frame_ms) for p in panels)
    _plot(
        canvas,
        texts,
        fonts,
        (0, y, W // 2, y + GRAPH_H),
        "Time per frame, ms (log scale)" if energy else "Compute per frame, ms (log scale)",
        [(p.color, p.frame_ms, p.short, f"{p.frame_ms[t]:.0f}") for p in panels],
        t,
        T,
        max(1000.0, top * 1.1),
        lambda v: f"{v:g}",
        log=True,
        ticks=ticks,
        ylabels=(1, 10, 100, 1000),
    )
    step = 10 ** np.floor(np.log10(cmax / 2))
    _plot(
        canvas,
        texts,
        fonts,
        (W // 2, y, W, y + GRAPH_H),
        right,
        [(p.color, list(c), p.short, f"{c[t]:.1f} {unit}") for p, c in zip(panels, cum)],
        t,
        T,
        cmax,
        lambda v: f"{v:g}",
        ticks=ticks,
        ylabels=tuple(np.arange(0, cmax, step * (2 if cmax / step > 6 else 1))),
    )
    cv2.line(canvas, (W // 2, y + 8), (W // 2, y + GRAPH_H - 8), bgr(GRID), 1)

    im = Image.fromarray(canvas[..., ::-1])
    d = ImageDraw.Draw(im)
    for xy, txt, font, fill in texts:
        d.text(xy, txt, font=font, fill=fill)
    foot = (
        f"DAVIS 2017 '{seq}'  ·  frame {t + 1}/{T}  ·  {speed:g}x speed  ·  "
        f"{note}  ·  grey ticks = keyframes ({tick_name})"
    )
    d.text((44, H - 20), foot, font=fonts.small, fill=TEXT2)
    return np.asarray(im)[..., ::-1].copy()


def title_card(shape, lines, fonts):
    im = Image.new("RGB", (shape[1], shape[0]), SURFACE)
    d = ImageDraw.Draw(im)
    y = shape[0] // 2 - 14 * len(lines)
    for j, ln in enumerate(lines):
        f = fonts.title if j == 0 else fonts.body
        w = d.textlength(ln, font=f)
        d.text(((shape[1] - w) / 2, y), ln, font=f, fill=TEXT if j == 0 else TEXT2)
        y += 28
    return np.asarray(im)[..., ::-1].copy()


def ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--davis", default="data/DAVIS")
    ap.add_argument("--cache-root", default="runs/davis")
    ap.add_argument("--seq", nargs="+", default=["parkour"])
    ap.add_argument(
        "--gt",
        default="person",
        choices=["person", "all"],
        help="person: DAVIS objects the big model calls people (as in the eval); all: every object",
    )
    ap.add_argument(
        "--preset",
        default="npu",
        choices=["npu", "cpu", "deadline", "compute", "keyframe2"],
        help="default panels, bench and footer: npu = validated laptop config, "
        "cpu = Stage 5 cloud CPU, deadline = the deadline-study panels (docs/sched/deadline), "
        "compute = YOLO11n, YOLO11m and Keyframe balanced (docs/compute), "
        "keyframe2 = YOLO11n, YOLO11m and Keyframe 2 (docs/unseen, needs the NPU)",
    )
    ap.add_argument(
        "--npu-refiner",
        action="store_true",
        help="use the INT8 refiner on the NPU for the default comparison (presets npu, deadline)",
    )
    ap.add_argument(
        "--panel", action="append", help="strategy spec, repeatable (replaces the preset's panels)"
    )
    ap.add_argument(
        "--bench",
        help="per-call ms (default: docs/video/bench_laptop.json or docs/bench/bench.json)",
    )
    ap.add_argument("--note", help="footer text saying where the ms (and mJ) come from")
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed vs the clip's 24 fps")
    ap.add_argument("--panel-width", type=int, default=480)
    ap.add_argument("--out", default="docs/video/keyframe.mp4")
    ap.add_argument("--gif", help="also write a GIF preview here (README-friendly, no title cards)")
    ap.add_argument("--gif-width", type=int, default=960)
    ap.add_argument("--gif-fps", type=float, default=10)
    ap.add_argument("--gif-colors", type=int, default=128, help="palette size (4 to 256)")
    ap.add_argument(
        "--gif-seqs", nargs="*", help="only these clips go in the GIF (default: the first)"
    )
    a = ap.parse_args()
    if a.npu_refiner and (a.panel or a.preset in ("cpu", "keyframe2")):
        ap.error("--npu-refiner applies only to the default NPU and deadline comparisons")
    with tempfile.TemporaryDirectory() as tmp:
        render(a, Path(tmp))


def panel_summary(p, *, deadline=False):
    """Use the archive's zero-based indices and null IoU on unscored frames."""
    result = {
        "mean_iou": float(np.nanmean(p.ious)) if np.isfinite(p.ious).any() else None,
        "detector_calls": sum(p.detector_calls),
        "retry_frames": [t for t, info in enumerate(p.infos) if info.get("retry")],
    }
    if deadline:
        result["trace"] = {
            "iou": [v if np.isfinite(v) else None for v in p.ious],
            "keyframes": [t for t, calls in enumerate(p.detector_calls) if calls],
        }
    return result


def render(a, tmp):
    npu = a.preset == "npu"
    deadline = a.preset in ("deadline", "compute", "keyframe2") and not a.panel
    refined = a.preset != "keyframe2"  # its edge network always runs as measured
    compare = (npu and not a.panel) or deadline
    compose_frame = comparison if compare else compose
    refiner = None
    if deadline or a.npu_refiner:
        cv2.setNumThreads(4)
    if a.npu_refiner:
        from keyframe_lab.ort_seg import make_session
        from keyframe_lab.refiner_lite import RefinerLite

        refiner = RefinerLite.load("models/refiner_lite_m288snap.onnx", onnx=True)
        refiner._ort = make_session("models/refiner_lite_m288snap_int8.onnx", "npu")
        if refiner._ort.get_providers()[0] != "VitisAIExecutionProvider":
            raise RuntimeError(refiner._ort.get_providers())
    a.bench = a.bench or ("docs/video/bench_laptop.json" if npu else "docs/bench/bench.json")
    notes = {"deadline": DEADLINE_NOTE, "cpu": CPU_NOTE}
    a.note = a.note or notes.get(a.preset, NPU_NOTE)
    if compare and refined and not a.npu_refiner:
        a.note += "   ·   FP32 refiner preview"
    bench = {} if compare else json.loads(Path(a.bench).read_text())
    cost = (
        CostModel(0.0)
        if compare
        else CostModel(
            bench["heavy_ms"], bench["tiny_ms"], 0.0, bench["warp_ms"], bench.get("refine_ms", 0.0)
        )
    )
    presets = {
        "npu": NPU_PANELS,
        "deadline": DEADLINE_PANELS,
        "cpu": CPU_PANELS,
        "compute": COMPUTE_PANELS,
        "keyframe2": KEYFRAME2_PANELS,
    }
    specs = a.panel or presets[a.preset]
    fonts = Fonts(1.4 if compare else 1)
    seg_files, gif_files, summary = [], [], []
    gif_seqs = set(a.gif_seqs or a.seq[:1])
    out_fps = None
    for si, seq in enumerate(a.seq):
        frames, heavy, tiny, gt, fps, run_dir = load_clip(
            a.davis, a.cache_root, seq, a.gt, not compare
        )
        out_fps = out_fps or fps * a.speed
        panels = run_panels(
            specs, frames, heavy, tiny, gt, cost, bench, run_dir, refiner, skip_empty_gt=deadline
        )
        keys = keyframes(panels)
        clip_dir = tmp / f"{si:02d}_{seq}"
        clip_dir.mkdir()
        n = 0
        first = compose_frame(
            0, frames, gt, panels, seq, fonts, a.panel_width, a.speed, keys, a.note
        )
        card = title_card(
            first.shape,
            [
                f"DAVIS 2017: {seq}",
                f"{len(frames)} frames at {fps:g} fps, shown at {a.speed:g}x",
                "white outline = DAVIS hand label, colored fill = each method's mask",
            ],
            fonts,
        )
        for _ in range(int(out_fps * 1.2)):
            cv2.imwrite(str(clip_dir / f"{n:05d}.png"), card)
            n += 1
        n_card = n
        for t in range(len(frames)):
            img = (
                first
                if t == 0
                else compose_frame(
                    t, frames, gt, panels, seq, fonts, a.panel_width, a.speed, keys, a.note
                )
            )
            cv2.imwrite(str(clip_dir / f"{n:05d}.png"), img)
            n += 1
        for _ in range(int(out_fps * 1.5)):  # hold the finished graph
            cv2.imwrite(str(clip_dir / f"{n:05d}.png"), img)
            n += 1
        seg = tmp / f"{si:02d}.mp4"
        ffmpeg(
            [
                "-framerate",
                f"{out_fps:g}",
                "-i",
                str(clip_dir / "%05d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "22",
                "-preset",
                "slow",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                str(seg),
            ]
        )
        seg_files.append(seg)
        if a.gif and seq in gif_seqs:  # GIF preview: same frames without the title card
            gseg = tmp / f"{si:02d}_gif.mp4"
            ffmpeg(
                [
                    "-framerate",
                    f"{out_fps:g}",
                    "-start_number",
                    str(n_card),
                    "-i",
                    str(clip_dir / "%05d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "16",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    str(gseg),
                ]
            )
            gif_files.append(gseg)
        row = {"seq": seq, "frames": len(frames)}
        for p in panels:
            row[p.label] = panel_summary(p, deadline=deadline)
            if not compare:
                row[p.label].update(
                    ms_per_frame=round(p.ms_per_frame, 1),
                    ms_per_frame_by_call={k: round(v, 1) for k, v in p.breakdown.items()},
                    max_frame_ms=round(max(p.frame_ms), 1),
                )
                if p.mj_per_frame is not None:
                    row[p.label]["mj_per_frame"] = p.mj_per_frame
        summary.append(row)
        print(json.dumps(row), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s.name}'\n" for s in seg_files))
    ffmpeg(
        [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )
    print("wrote", out)
    if a.gif:
        glst = tmp / "gif.txt"
        glst.write_text("".join(f"file '{s.name}'\n" for s in gif_files))
        # Include the rare retry color when choosing the palette. The padding is
        # on the palette branch only and never appears in the output frames.
        reserve = f"pad=iw:ih+6:color={RETRY_COLOR}," if compare else ""
        vf = (
            f"fps={a.gif_fps:g},scale={a.gif_width}:-1:flags=lanczos,split[s0][s1];"
            f"[s0]{reserve}palettegen=max_colors={a.gif_colors}:stats_mode=full[p];"
            "[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        Path(a.gif).parent.mkdir(parents=True, exist_ok=True)
        ffmpeg(["-f", "concat", "-safe", "0", "-i", str(glst), "-vf", vf, "-loop", "0", a.gif])
        print("wrote", a.gif)
    result = {"panels": specs, "clips": summary}
    if compare and refined:
        result["refiner"] = "INT8 NPU" if a.npu_refiner else "FP32 CPU"
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
