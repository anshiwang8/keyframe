"""Render a side-by-side mask video with a live IoU graph underneath, from cached masks.

Each panel replays one strategy over a DAVIS clip through the same call-counting Oracle the
evaluation uses, so what you see is exactly what was scored. No model runs here: the big and
small model masks come from the caches written by scripts/cache_davis.py. Flow is computed
on the fly (DIS on CPU, a few seconds per clip).

Underneath, one IoU-vs-DAVIS-labels graph is drawn up to the current frame, one line per
panel, with grey ticks where the keyframe panel ran the big model.

Panels are strategy specs, so any config can be plugged in without touching this file:

    NAME [key=value ...] [label='shown title'] [flow=medium|fast@0.5|...]

NAME is a short name (heavy, tiny, hold_last, warp_chained, warp_straight, late_hold_last,
catchup_chained, catchup_straight) or `module:Class` for any class with the Strategy
protocol (run(oracle) yields (mask, info)). Other key=values go to its constructor.

    python scripts/render_video.py --seq parkour stroller --out docs/video/keyframe.mp4 --gif docs/video/keyframe.gif
    python scripts/render_video.py --seq tennis \\
        --panel "heavy" --panel "tiny" --panel "warp_chained n=8 flow=fast@0.5 label='new best config'"
    python scripts/render_video.py --davis data/DAVIS_ball --cache-root runs/davis_ball --seq soccerball --gt all

Costs in the panel headers come from --bench (median per-call ms, bench_pipeline.py micro),
the same cost model as the README tables.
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

REGISTRY = {
    "heavy": strategies.HeavyEveryFrame, "tiny": strategies.TinyEveryFrame, "hold_last": strategies.HoldLast,
    "warp_chained": strategies.WarpChained, "warp_straight": strategies.WarpStraight,
    "late_hold_last": latency.LateHoldLast, "catchup_chained": latency.CatchUpChained,
    "catchup_straight": latency.CatchUpStraight,
}
DEFAULT_PANELS = [
    "heavy label='Big model every frame (YOLO11x-seg)'",
    "tiny label='Small model every frame (YOLO11n-seg)'",
    "warp_chained n=8 flow=medium label='Keyframe + flow (big every 8th, DIS warp)'",
]
# Categorical slots 1-4 of the dark palette (validated: scripts in the dataviz guide), BGR
# for OpenCV. Identity also shows in the legend text and panel titles, never color alone.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05"]
SURFACE, TEXT, TEXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
GT_COLOR = "#efefef"


def hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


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
    ms_per_frame: float = 0.0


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
    if name in REGISTRY:
        cls = REGISTRY[name]
    else:
        mod, _, cname = name.partition(":")
        cls = getattr(importlib.import_module(mod), cname)
    strat = cls(**kw)
    if label is None:
        params = getattr(strat, "params", {}) or {}
        label = strat.name + "".join(f" {k}={v}" for k, v in params.items()) + (f" ({flow})" if flow else "")
    return strat, label, flow


def load_clip(davis, cache_root, seq, gt_mode):
    files = sorted(jpeg_dir(davis, seq).glob("*.jpg"))
    frames = np.stack([cv2.imread(str(f)) for f in files])
    run = Path(cache_root) / seq
    heavy, tiny = MaskCache.load(run / "yolo11x-seg.npz"), MaskCache.load(run / "yolo11n-seg.npz")
    ids = load_ids(davis, seq)
    gt = person_gt(ids, heavy.masks).mask if gt_mode == "person" else ids > 0
    if frames.shape[1:3] != heavy.masks.shape[1:]:
        raise SystemExit(f"{seq}: frames {frames.shape[1:3]} vs cache {heavy.masks.shape[1:]}")
    return frames, heavy, tiny, gt, heavy.meta.fps


def run_panels(specs, frames, heavy, tiny, gt, cost: CostModel, bench: dict):
    stores: dict[str, strategies.FlowStore] = {}
    panels = []
    for i, spec in enumerate(specs):
        strat, label, flow = parse_spec(spec)
        store = None
        if flow:
            if flow not in stores:
                preset, _, scale = flow.partition("@")
                stores[flow] = strategies.FlowStore(frames, DISFlow(preset, float(scale or 1)))
            store = stores[flow]
        oracle = strategies.Oracle(heavy.masks, tiny.masks, frames, store)
        p = Panel(spec, label, flow, strat, SERIES[i % len(SERIES)])
        for t, (m, info) in enumerate(strat.run(oracle)):
            p.masks.append(m)
            p.infos.append(info)
            p.ious.append(np.nan if m is None else iou(m, gt[t]))
        flow_ms = bench.get("flow_ms", {}).get(flow, store.median_ms if store else 0.0)
        c = CostModel(cost.heavy_ms, cost.tiny_ms, flow_ms, cost.warp_ms, cost.refine_ms)
        p.ms_per_frame = c.total_ms(oracle.counts) / len(frames)
        panels.append(p)
    return panels


# ------------------------------------------------------------------ drawing
class Fonts:
    def __init__(self, scale=1.0):
        base = "/usr/share/fonts/truetype/dejavu/"
        try:
            self.title = ImageFont.truetype(base + "DejaVuSans-Bold.ttf", int(15 * scale))
            self.body = ImageFont.truetype(base + "DejaVuSans.ttf", int(13 * scale))
            self.small = ImageFont.truetype(base + "DejaVuSans.ttf", int(11 * scale))
        except OSError:  # Windows / no DejaVu: PIL's built-in font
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


def compose(t, frames, gt, panels, seq, fonts, pw, graph_h, speed, keys):
    h0, w0 = frames.shape[1:3]
    ph = int(round(pw * h0 / w0))
    head = 44
    ticks = next(iter(keys.values()), None)
    W = pw * len(panels)
    H = head + ph + graph_h + 26
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:] = bgr(SURFACE)
    for i, p in enumerate(panels):
        img = overlay(frames[t], p.masks[t], p.color, gt[t])
        canvas[head:head + ph, i * pw:(i + 1) * pw] = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (i * pw + 10, 12), (i * pw + 22, 24), bgr(p.color), -1)
    # graph
    gx0, gx1 = 44, W - 16
    gy0, gy1 = head + ph + 40, head + ph + graph_h - 8
    T = len(frames)
    X = lambda k: int(gx0 + k * (gx1 - gx0) / max(T - 1, 1))  # noqa: E731
    Y = lambda v: int(gy1 - v * (gy1 - gy0))  # noqa: E731
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        cv2.line(canvas, (gx0, Y(v)), (gx1, Y(v)), bgr(GRID), 1)
    if ticks:
        for k in range(t + 1):
            if ticks[k]:
                cv2.line(canvas, (X(k), gy1), (X(k), gy1 + 6), bgr(TEXT2), 1)
    cv2.line(canvas, (X(t), gy0 - 4), (X(t), gy1), bgr(TEXT2), 1)
    for p in panels:
        pts = [(X(k), Y(v)) for k, v in enumerate(p.ious[:t + 1]) if v == v]
        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, np.int32)], False, bgr(SURFACE), 4, cv2.LINE_AA)  # 2px ring
            cv2.polylines(canvas, [np.array(pts, np.int32)], False, bgr(p.color), 2, cv2.LINE_AA)
        if pts:
            cv2.circle(canvas, pts[-1], 4, bgr(p.color), -1, cv2.LINE_AA)

    im = Image.fromarray(canvas[..., ::-1])
    d = ImageDraw.Draw(im)
    big = next((p.ms_per_frame for p in panels if p.ms_per_frame > 0 and isinstance(p.strategy, strategies.HeavyEveryFrame)),
               None)
    for i, p in enumerate(panels):
        x = i * pw
        d.text((x + 28, 8), p.label, font=fonts.title, fill=TEXT)
        sub = f"{p.ms_per_frame:.0f} ms/frame compute"
        if big and p.ms_per_frame:
            sub += f"  ·  {big / p.ms_per_frame:.1f}x cheaper than big" if p.ms_per_frame < big * 0.99 else ""
        d.text((x + 10, 27), sub, font=fonts.small, fill=TEXT2)
        info = p.infos[t]
        if id(p) in keys:
            sk = info.get("since_key")
            tag = "KEYFRAME: big model ran" if keys[id(p)][t] else \
                "waiting for first big-model result" if sk is None else f"{sk} frames since keyframe"
            tw = d.textlength(tag, font=fonts.small)
            d.rectangle((x + 8, head + 8, x + 16 + tw, head + 26), fill=SURFACE)
            d.text((x + 12, head + 10), tag, font=fonts.small, fill=TEXT)
    # graph labels + legend
    for v in (0, 0.5, 1.0):
        d.text((8, Y(v) - 7), f"{v:.1f}", font=fonts.small, fill=TEXT2)
    d.text((gx0, head + ph + 8), f"IoU vs DAVIS hand labels, per frame   (white outline above = label)", font=fonts.body,
           fill=TEXT)
    lx = gx0
    ly = head + ph + 24
    for p in panels:
        v = p.ious[t]
        seen = [q for q in p.ious[:t + 1] if q == q]
        txt = f"{p.label.split(' (')[0]}: {'—' if v != v else f'{v:.2f}'}  (mean {np.mean(seen):.2f})" if seen else \
            f"{p.label.split(' (')[0]}: —"
        d.rectangle((lx, ly + 3, lx + 10, ly + 13), fill=p.color)
        d.text((lx + 15, ly), txt, font=fonts.small, fill=TEXT)
        lx += int(d.textlength(txt, font=fonts.small)) + 34
    foot = f"DAVIS 2017 '{seq}'  ·  frame {t + 1}/{T}  ·  {speed:g}x speed  ·  " \
           f"ms/frame from the cost model (4-core CPU), grey ticks = keyframes"
    d.text((gx0, H - 20), foot, font=fonts.small, fill=TEXT2)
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--davis", default="data/DAVIS")
    ap.add_argument("--cache-root", default="runs/davis")
    ap.add_argument("--seq", nargs="+", default=["parkour"])
    ap.add_argument("--gt", default="person", choices=["person", "all"],
                    help="person: DAVIS objects the big model calls people (as in the eval); all: every object")
    ap.add_argument("--panel", action="append", help="strategy spec, repeatable (default: big / small / keyframe N=8)")
    ap.add_argument("--bench", default="docs/bench/bench.json")
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed vs the clip's 24 fps")
    ap.add_argument("--panel-width", type=int, default=480)
    ap.add_argument("--out", default="docs/video/keyframe.mp4")
    ap.add_argument("--gif", help="also write a GIF preview here (README-friendly)")
    ap.add_argument("--gif-width", type=int, default=960)
    ap.add_argument("--gif-fps", type=float, default=10)
    ap.add_argument("--gif-seqs", nargs="*", help="only these clips go in the GIF (default: the first)")
    a = ap.parse_args()

    bench = json.loads(Path(a.bench).read_text())
    cost = CostModel(bench["heavy_ms"], bench["tiny_ms"], 0.0, bench["warp_ms"], bench.get("refine_ms", 0.0))
    specs = a.panel or DEFAULT_PANELS
    fonts = Fonts()
    tmp = Path(tempfile.mkdtemp())
    seg_files, gif_files, summary = [], [], []
    gif_seqs = set(a.gif_seqs or a.seq[:1])
    out_fps = None
    for si, seq in enumerate(a.seq):
        frames, heavy, tiny, gt, fps = load_clip(a.davis, a.cache_root, seq, a.gt)
        out_fps = out_fps or fps * a.speed
        panels = run_panels(specs, frames, heavy, tiny, gt, cost, bench)
        keys = keyframes(panels)
        clip_dir = tmp / f"{si:02d}_{seq}"
        clip_dir.mkdir()
        n = 0
        first = compose(0, frames, gt, panels, seq, fonts, a.panel_width, 210, a.speed, keys)
        card = title_card(first.shape, [f"DAVIS 2017: {seq}", f"{len(frames)} frames at {fps:g} fps, shown at {a.speed:g}x",
                                         "white outline = DAVIS hand label, colored fill = each method's mask"], fonts)
        for _ in range(int(out_fps * 1.2)):
            cv2.imwrite(str(clip_dir / f"{n:05d}.png"), card)
            n += 1
        for t in range(len(frames)):
            img = first if t == 0 else compose(t, frames, gt, panels, seq, fonts, a.panel_width, 210, a.speed, keys)
            cv2.imwrite(str(clip_dir / f"{n:05d}.png"), img)
            n += 1
        for _ in range(int(out_fps * 1.5)):  # hold the finished graph
            cv2.imwrite(str(clip_dir / f"{n:05d}.png"), img)
            n += 1
        seg = tmp / f"{si:02d}.mp4"
        ffmpeg(["-framerate", f"{out_fps:g}", "-i", str(clip_dir / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "22", "-preset", "slow", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(seg)])
        seg_files.append(seg)
        if seq in gif_seqs:
            gif_files.append(seg)
        row = {"seq": seq, **{p.label: {"mean_iou": round(float(np.nanmean(p.ious)), 3),
                                        "ms_per_frame": round(p.ms_per_frame, 1)} for p in panels}}
        summary.append(row)
        print(json.dumps(row), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in seg_files))
    ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)])
    print("wrote", out)
    if a.gif:
        glst = tmp / "gif.txt"
        glst.write_text("".join(f"file '{s}'\n" for s in gif_files))
        vf = (f"fps={a.gif_fps:g},scale={a.gif_width}:-1:flags=lanczos,split[s0][s1];"
              f"[s0]palettegen=max_colors=128:stats_mode=full[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        Path(a.gif).parent.mkdir(parents=True, exist_ok=True)
        ffmpeg(["-f", "concat", "-safe", "0", "-i", str(glst), "-vf", vf, "-loop", "0", a.gif])
        print("wrote", a.gif)
    Path(out.with_suffix(".json")).write_text(json.dumps({"panels": specs, "clips": summary}, indent=1))


if __name__ == "__main__":
    main()
