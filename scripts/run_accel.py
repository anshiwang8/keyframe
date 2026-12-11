"""Keyframe pipeline with the heavy model off the CPU: big YOLO11-seg on the iGPU (DirectML)
or NPU (Ryzen AI / VitisAI) in a background worker, DIS flow + chained warp on the CPU in the
main loop, late heavy results caught up through the buffered flows (Stage 3 AsyncCatchUp).

    # one config, DAVIS replay at 30 fps, 3 passes over the clip
    python scripts/run_accel.py run --davis data/DAVIS --seq dance-twirl --model weights/yolo11x-seg.onnx --device dml

    # sweep: every model x device, one subprocess each (so peak memory is per config)
    python scripts/run_accel.py sweep --davis data/DAVIS --seq dance-twirl \
        --models weights/yolo11x-seg.onnx weights/yolo11l-seg.onnx weights/yolo11m-seg.onnx \
        --devices cpu dml npu --baseline weights/yolo11n-seg.onnx

`--baseline` adds the small model run every frame on the CPU, as a comparison row only; it
is never used inside the keyframe pipeline.

Per frame (runs/accel/<config>/frames.csv):
  step_ms       wall time of the main loop's work this frame (flow, warp, catch-up warps)
  main_cpu_ms   CPU time the main thread used this frame (thread_time)
  flow_ms       DIS flow call
  landed        a heavy result arrived this frame; then also:
  heavy_ms / heavy_pre_ms / heavy_run_ms / heavy_post_ms   wall time of that heavy call,
                split into letterbox (CPU), session.run (device), mask decode (CPU)
  heavy_cpu_ms  CPU time of the worker thread itself during that call (letterbox, decode,
                and waiting on the device). ONNX Runtime's own CPU thread pool is not in it,
                so on --device cpu it undercounts; cpu_cores_busy below is the full figure.
  latency_frames  frames between the heavy call's input and now (catch-up length)
  iou / iou_stale  vs DAVIS hand labels: catch-up mask / newest raw heavy mask (hold-last)
Summary (runs/accel/<config>/summary.json, sweep -> runs/accel/summary.csv): medians and p95s
of the above, mean IoU, frames over the 1/fps budget, process CPU cores busy, peak memory.

Frames arrive at --fps like a camera: the loop sleeps out the rest of each frame period.
Nothing is skipped when a step overruns; it is counted in over_budget.

Peak memory is the process's peak working set (Windows) / max RSS (Linux). On the 860M the
iGPU's own allocations live in shared system memory owned by the driver, so DirectML
buffers mostly do not show in the process figure; read "Shared GPU memory" in Task Manager
if that matters.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def peak_rss_mb() -> float:
    import psutil

    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):  # Windows
        return mi.peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


def rss_mb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 2**20


def load_clip(a):
    """Frames (T,H,W,3) and GT (T,H,W) bool or None."""
    from keyframe_lab.video import load_frames

    if not a.davis:
        return load_frames(a.clip, a.max_frames, a.long_side), None
    from keyframe_lab.davis import jpeg_dir, load_ids, person_gt

    frames = load_frames(str(jpeg_dir(a.davis, a.seq)), a.max_frames)
    ids = load_ids(a.davis, a.seq)[: len(frames)]
    cache = Path(a.cache_root) / a.seq / "yolo11x-seg.npz"
    if cache.exists():  # same person selection as the offline evaluation (see davis.py)
        from keyframe_lab.cache import MaskCache

        gt = person_gt(ids, MaskCache.load(cache).masks[: len(frames)]).mask
    else:
        print(f"note: {cache} missing, scoring against all labeled DAVIS objects", file=sys.stderr)
        gt = ids > 0
    return frames, gt


class Recorder:
    """Wraps the heavy segmenter: keeps the last call's timings and the worker's CPU time."""

    def __init__(self, seg):
        self.seg, self.last, self.cpu_ms = seg, None, 0.0

    def __call__(self, frame):
        c0 = time.thread_time()
        r = self.seg(frame)
        self.cpu_ms = (time.thread_time() - c0) * 1e3
        self.last = r
        return r


def playback_order(T: int, loops: int) -> list[int]:
    """Ping-pong over the clip (0..T-1, T-2..0, 1..T-1, ...) so looping never puts a scene cut
    between two frames; a hard cut would feed flow a pair of unrelated frames."""
    order = list(range(T))
    for k in range(1, loops):
        order += list(range(T - 2, -1, -1)) if k % 2 else list(range(1, T))
    return order


def pct(v, q):
    v = [x for x in v if x == x]
    return float(np.percentile(v, q)) if v else float("nan")


def run(a):
    import cv2
    import pandas as pd
    import psutil

    from keyframe_lab.flow import DISFlow
    from keyframe_lab.masks import iou
    from keyframe_lab.online import AsyncCatchUp
    from keyframe_lab.ort_seg import OrtSegmenter

    if a.cv_threads:
        cv2.setNumThreads(a.cv_threads)
    frames, gt = load_clip(a)
    rss0 = rss_mb()
    seg = OrtSegmenter(a.model, a.device, a.target, threads=a.ort_threads, cache_dir=a.cache_dir)
    if a.device != "cpu" and seg.providers[0] == "CPUExecutionProvider":
        raise SystemExit(f"{a.device} requested but session runs on {seg.providers}")
    seg.warmup(frames[0], a.warmup)
    preset, _, scale = a.flow.partition("@")
    flow = DISFlow(preset, float(scale or 1))
    name = a.name or f"{Path(a.model).stem}@{a.device}" + ("_every_frame" if a.every_frame else "")
    out_dir = Path(a.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    budget = 1000 / a.fps
    proc = psutil.Process()
    rows = []
    if a.every_frame:  # comparison baseline: model on every frame, synchronous, no flow
        heavy, eng = seg, None
    else:
        heavy = Recorder(seg)
        eng = AsyncCatchUp(heavy, flow)
    cpu0, t_start = proc.cpu_times(), time.perf_counter()
    order = playback_order(len(frames), a.loops)
    for t, i in enumerate(order):
        frame = frames[i]
        w0, c0 = time.perf_counter(), time.thread_time()
        row = {"t": t}
        if eng is None:
            r = seg(frame)
            out, stale = r.mask, r.mask
            row.update(
                landed=True,
                heavy_ms=r.ms,
                heavy_pre_ms=r.pre_ms,
                heavy_run_ms=r.run_ms,
                heavy_post_ms=r.post_ms,
                latency_frames=0,
            )
        else:
            out, stale, info = eng.step(frame)
            row.update(flow_ms=info.parts.get("flow", 0.0), landed=info.keyframe)
            if info.keyframe and heavy.last is not None:
                r = heavy.last
                row.update(
                    heavy_ms=r.ms,
                    heavy_pre_ms=r.pre_ms,
                    heavy_run_ms=r.run_ms,
                    heavy_post_ms=r.post_ms,
                    heavy_cpu_ms=heavy.cpu_ms,
                    latency_frames=eng.last_latency_frames,
                    buffer_mb=eng.buffer_bytes / 2**20,
                )
        row["step_ms"] = (time.perf_counter() - w0) * 1e3
        row["main_cpu_ms"] = (time.thread_time() - c0) * 1e3
        if gt is not None and out is not None:
            row["iou"] = iou(out, gt[i])
            row["iou_stale"] = iou(stale, gt[i])
            row["gt_empty"] = not gt[i].any()
        rows.append(row)
        time.sleep(max(0.0, budget / 1000 - (time.perf_counter() - w0)))  # camera pacing
    wall = time.perf_counter() - t_start
    cpu1 = proc.cpu_times()
    if eng is not None:
        eng.close()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "frames.csv", index=False)
    landed = df[df.landed == True]  # noqa: E712
    first = landed.t.min() if len(landed) else len(df)
    scored = df[df.t >= first]  # before the first heavy result there is no mask
    summary = {
        "config": name,
        "model": Path(a.model).stem,
        "device": a.device,
        "mode": "every_frame" if a.every_frame else "async_catchup",
        "providers": seg.providers,
        "input_hw": list(seg.in_hw),
        "session_load_s": seg.load_s,
        "flow": a.flow,
        "fps": a.fps,
        "frames": len(df),
        "wall_s": wall,
        "step_ms_p50": pct(df.step_ms, 50),
        "step_ms_p95": pct(df.step_ms, 95),
        "main_cpu_ms_p50": pct(df.main_cpu_ms, 50),
        "main_cpu_ms_mean": float(df.main_cpu_ms.mean()),
        "over_budget_frac": float((df.step_ms > budget).mean()),
        "flow_ms_p50": pct(df.get("flow_ms", []), 50),
        "heavy_ms_p50": pct(landed.heavy_ms, 50),
        "heavy_ms_p95": pct(landed.heavy_ms, 95),
        "heavy_run_ms_p50": pct(landed.heavy_run_ms, 50),
        "heavy_pre_ms_p50": pct(landed.heavy_pre_ms, 50),
        "heavy_post_ms_p50": pct(landed.heavy_post_ms, 50),
        "heavy_cpu_ms_p50": pct(landed.get("heavy_cpu_ms", []), 50),
        "heavy_per_s": len(landed) / wall,
        "latency_frames_mean": float(landed.latency_frames.mean()) if len(landed) else float("nan"),
        "buffer_mb_max": float(df["buffer_mb"].max()) if "buffer_mb" in df else 0.0,
        # process CPU seconds per wall second: 1.0 = one core busy all the time
        "cpu_cores_busy": ((cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)) / wall,
        "rss_before_model_mb": rss0,
        "peak_rss_mb": peak_rss_mb(),
        "machine": f"{platform.processor() or platform.machine()} / {platform.system()}",
    }
    if "iou" in scored:
        ne = scored[~scored.gt_empty.astype(bool)]
        summary |= {
            "iou_mean": float(scored.iou.mean()),
            "iou_p10": pct(scored.iou, 10),
            "iou_stale_mean": float(scored.iou_stale.mean()),
            "iou_mean_nonempty": float(ne.iou.mean()) if len(ne) else float("nan"),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


def sweep(a):
    import pandas as pd

    configs = [(m, d, False) for m in a.models for d in a.devices]
    if a.baseline:
        configs.append((a.baseline, "cpu", True))
    results = []
    for model, dev, every in configs:
        cmd = [
            sys.executable,
            __file__,
            "run",
            "--model",
            model,
            "--device",
            dev,
            "--fps",
            str(a.fps),
            "--loops",
            str(a.loops),
            "--flow",
            a.flow,
            "--out",
            a.out,
            "--target",
            a.target,
            "--warmup",
            str(a.warmup),
            "--cache-root",
            a.cache_root,
            "--cache-dir",
            a.cache_dir,
        ]
        for k in ("davis", "seq", "clip", "max_frames", "long_side", "ort_threads", "cv_threads"):
            v = getattr(a, k)
            if v is not None:
                cmd += [f"--{k.replace('_', '-')}", str(v)]
        if every:
            cmd.append("--every-frame")
        print(">>", model, dev, "every-frame baseline" if every else "async catch-up", flush=True)
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
        )
        if p.returncode:
            print(p.stderr[-3000:])
            print(f"!! {model} on {dev} failed, skipping")  # e.g. no NPU stack in this env
            continue
        r = json.loads(p.stdout.strip().splitlines()[-1])
        results.append(r)
        keys = (
            "step_ms_p50",
            "heavy_ms_p50",
            "heavy_run_ms_p50",
            "cpu_cores_busy",
            "iou_mean",
            "peak_rss_mb",
        )
        print({k: round(r[k], 3) for k in keys if k in r})
    if results:
        df = pd.DataFrame(results)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(a.out) / "summary.csv", index=False)
        (Path(a.out) / "summary.json").write_text(json.dumps(results, indent=2))
        print("wrote", Path(a.out) / "summary.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "sweep"])
    src = p.add_argument_group("source (DAVIS replay with IoU, or any clip without)")
    src.add_argument("--davis", help="DAVIS root")
    src.add_argument("--seq", default="dance-twirl")
    src.add_argument("--clip", help="video file or image folder (no IoU)")
    src.add_argument(
        "--cache-root",
        default="runs/davis",
        help="heavy caches, pick which DAVIS objects are people",
    )
    src.add_argument("--max-frames", type=int)
    src.add_argument("--long-side", type=int, help="--clip only")
    p.add_argument("--model", help="run: .onnx heavy model")
    p.add_argument("--models", nargs="+", help="sweep: .onnx heavy models")
    p.add_argument("--device", default="cpu", choices=["cpu", "dml", "npu"])
    p.add_argument("--devices", nargs="+", default=["cpu", "dml", "npu"])
    p.add_argument(
        "--baseline", help="sweep: small .onnx model run every frame on cpu (comparison only)"
    )
    p.add_argument(
        "--every-frame",
        action="store_true",
        help="run: model on every frame, no flow (baseline row)",
    )
    p.add_argument("--flow", default="fast@0.5", help="DIS preset[@scale] for the main loop")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument(
        "--loops",
        type=int,
        default=3,
        help="passes over the clip, alternating forward and backward",
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--target", default="person")
    p.add_argument("--ort-threads", type=int, help="ONNX Runtime intra-op threads (cpu device)")
    p.add_argument("--cv-threads", type=int, help="OpenCV threads for flow/warp")
    p.add_argument("--cache-dir", default="runs/vitisai_cache", help="NPU compile cache")
    p.add_argument("--name")
    p.add_argument("--out", default="runs/accel")
    a = p.parse_args()
    if a.cmd == "run" and not a.model:
        p.error("run needs --model")
    if a.cmd == "sweep" and not a.models:
        p.error("sweep needs --models")
    if not (a.davis or a.clip):
        p.error("give --davis (with --seq) or --clip")
    {"run": run, "sweep": sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
