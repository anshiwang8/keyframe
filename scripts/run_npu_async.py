"""Real-model run of one pipeline over the 36 kept DAVIS person clips: wall-clock ms/frame,
IoU vs DAVIS hand labels, peak memory, CPU use. No caches for the pipeline itself; the cached
yolo11x-seg@640 masks are only used to pick which DAVIS objects are people (as in run_lean.py).

    # Keyframe 2, the default (docs/unseen/specs.json); --setting fast or live for its variants
    python scripts/run_npu_async.py data/DAVIS --details
    # NPU keyframes (Windows ML VitisAI EP, .venv-npu), DIS on CPU in parallel
    python scripts/run_npu_async.py data/DAVIS --spec '{"mode":"async","heavy":"weights/yolo11m-seg_384x640_int8_fup.onnx","device":"npu","n":3}'
    # live-camera variant (no look-ahead, late keyframes caught up through flows), frames paced
    # at the clip's 24 fps; ms_per_frame is then camera-bound, step_ms_mean is the work per frame
    python scripts/run_npu_async.py data/DAVIS --spec '{"mode":"async","causal":true,"pace_fps":24, ...}'
    # references on the CPU
    python scripts/run_npu_async.py data/DAVIS --spec '{"mode":"sync","heavy":"weights/yolo11m-seg_384x640_int8.onnx","device":"cpu","n":3}'
    python scripts/run_npu_async.py data/DAVIS --spec '{"mode":"tiny"}'

Frames of each clip are decoded into memory first, so ms/frame is pipeline work only, and every
config processes the same 2,410 frames. cpu_cores_busy is process CPU time over the same
pipeline-only span (JPEG decoding, label loading and IoU scoring between clips are excluded). One config per process (peak working set is per config).
Run one at a time on an otherwise idle machine. Appends a JSON line to --out.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keyframe_lab.cache import MaskCache  # noqa: E402
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt, split  # noqa: E402
from keyframe_lab.masks import iou  # noqa: E402
from keyframe_lab.video import load_frames  # noqa: E402

REF = "yolo11x-seg"
SETTINGS = ("standard", "fast", "live")  # the entries of docs/unseen/specs.json, in this order


def keyframe2(setting="standard"):
    """The spec of Keyframe 2, for `build`. fast: a detector call on every fourth frame instead of
    every third. live: the detector runs in the background and no frame waits for it."""
    specs = json.loads((ROOT / "docs/unseen/specs.json").read_text(encoding="utf-8"))
    return specs[SETTINGS.index(setting)]


def peak_mb():
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20


def paced(frames, fps, arrivals=None):
    """Live-camera feed: frame i is not available before i / fps seconds. Appends each frame's
    arrival time to `arrivals`, so latency = time its mask comes out - arrival."""
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        if fps:
            dt = t0 + i / fps - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
        if arrivals is not None:
            arrivals.append(t0 + i / fps if fps else time.perf_counter())
        yield f


class Padded:
    """Slow-NPU emulation: every detector call returns no sooner than `ms` after it started
    (the rest of the call is a sleep, so only latency is emulated, not CPU or power)."""

    def __init__(self, heavy, ms):
        self.heavy, self.ms = heavy, float(ms)

    def __getattr__(self, name):
        return getattr(self.heavy, name)

    def __call__(self, frame):
        t0 = time.perf_counter()
        out = self.heavy(frame)
        left = self.ms / 1e3 - (time.perf_counter() - t0)
        if left > 0:
            time.sleep(left)
        return out


def build(spec, threads, detector=None):
    """detector: use this one instead of loading spec["heavy"] (scripts/unseen_study.py)."""
    mode = spec["mode"]
    if spec.get("retry_empty") and mode not in ("eff", "refresh"):
        raise ValueError("retry_empty requires mode 'eff' or 'refresh'")
    if mode == "tiny":
        import torch

        from keyframe_lab.models import YoloPersonSegmenter

        torch.set_num_threads(threads)
        m = YoloPersonSegmenter(
            spec.get("weights", "weights/yolo11n-seg.pt"), imgsz=spec.get("imgsz", 640)
        )

        snap = None
        if spec.get("snap"):  # same guided-filter edge snap as mode "eff" (reference row only)
            from keyframe_lab.eff import EffChained

            snap = EffChained(1, snap=spec["snap"], snap_r=spec.get("snap_r", 8))

        class Every:
            def run(self, frames):
                import cv2

                for f in frames:
                    mk = m(f).mask
                    if snap is not None:
                        mk = (
                            snap._snap_full(
                                mk.astype(np.float32), cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                            )
                            > 0.5
                        )
                    yield mk, {}

            def close(self):
                pass

        return Every(), m
    from keyframe_lab.ort_seg import OrtSegmenter

    heavy = detector or OrtSegmenter(
        spec["heavy"], spec.get("device", "cpu"), threads=spec.get("ort_threads", threads)
    )
    if spec.get("pad_detector_ms"):
        heavy = Padded(heavy, spec["pad_detector_ms"])
    preset, _, scale = spec.get("flow", "ultrafast@1+roi").removesuffix("+roi").partition("@")
    roi = spec.get("flow", "ultrafast@1+roi").endswith("+roi")
    if mode == "sync":
        from keyframe_lab.lean import LeanPipeline

        p = LeanPipeline(heavy, spec.get("n", 3), preset, float(scale or 1), roi)

        class Sync:
            def run(self, frames):
                p.t, p.k, p.soft, p.prev_g = -1, 0, None, None
                for f in frames:
                    yield p.step(f)

            def close(self):
                pass

        return Sync(), heavy
    if mode in ("eff", "refresh"):
        from keyframe_lab.eff import EffChained, EffPipeline

        if mode == "refresh" and spec.get("trigger") is not None:
            raise ValueError("refresh uses its own pre-warp policy, not a post-warp trigger")
        if spec.get("trigger") not in (None, "learned"):
            raise ValueError('the live pipeline supports only trigger "learned" (docs/sched)')
        cfg = EffChained(
            spec.get("n", 2),
            preset,
            float(scale or 1),
            roi,
            snap=spec.get("snap"),
            snap_r=spec.get("snap_r", 8),
            snap_key=spec.get("snap_key", False),
            snap_scale=spec.get("snap_scale", 1),
            half_above=spec.get("half_above"),
            margin=tuple(spec.get("margin", (0.15, 16))),
            gate=spec.get("gate"),
            retry_empty=spec.get("retry_empty", False),
            trigger=spec.get("trigger"),
            tau=spec.get("tau", 0.0),
            min_gap=spec.get("min_gap", 1),
            trigger_model=spec.get("trigger_model"),
        )
        ref = None
        if spec.get("refiner"):
            from keyframe_lab.refiner_lite import RefinerLite

            ref = RefinerLite.load(spec["refiner"], onnx=True)
            if spec.get("refiner_device", "cpu") != "cpu":
                from keyframe_lab.ort_seg import make_session

                ref._ort = make_session(
                    spec["refiner_onnx"], spec["refiner_device"], spec.get("refiner_threads")
                )
        if mode == "refresh":
            from keyframe_lab.refresh import RefreshPipeline
            from keyframe_lab.thumbnail import ThumbnailPolicy

            policy = ThumbnailPolicy(
                cfg.trigger_model, cfg.tau, spec.get("variant", "guarded"), spec.get("risk_model")
            )
            p = RefreshPipeline(
                heavy,
                cfg,
                ref,
                policy,
                deferred=spec.get("deferred", False),
                rescue=spec.get("rescue", False),
                urgent=spec.get("urgent"),
                adopt_ms=spec.get("adopt_ms"),
                defer_above_ms=spec.get("defer_above_ms"),
            )
            return p, heavy
        p = EffPipeline(heavy, cfg, ref)

        class Eff:
            refiner_providers = ref._ort.get_providers() if ref is not None else None

            def run(self, frames):
                p.reset()
                for f in frames:
                    yield p.step(f)

            def close(self):
                pass

        return Eff(), heavy
    if mode == "keyframe2":
        from keyframe_lab.edge_net import EdgeNet
        from keyframe_lab.keyframe2 import Keyframe2

        edges = None
        if spec.get("edges"):
            edges = EdgeNet.load(spec["edges"], spec.get("edges_device", "npu"), threads=1)
        return Keyframe2(heavy, edges, **spec["settings"]), heavy
    if mode == "async":
        from keyframe_lab.npu_async import AsyncKeyframePipeline

        return AsyncKeyframePipeline(
            heavy,
            spec.get("n", 3),
            preset,
            float(scale or 1),
            roi,
            causal=spec.get("causal", False),
        ), heavy
    raise ValueError(mode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--spec", help="JSON of another configuration (default: Keyframe 2)")
    p.add_argument("--setting", choices=SETTINGS, help="of Keyframe 2 (default: standard)")
    p.add_argument(
        "--seqs", nargs="*", help="default: the 36 kept clips in docs/stage2/sequences.csv"
    )
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--threads", type=int, default=4, help="torch / ORT CPU threads (PR 7 used 4)")
    p.add_argument("--out", default="runs/npu_async/results.jsonl")
    p.add_argument(
        "--details",
        action="store_true",
        help="include validation-split IoU, per-clip results and sync/eff detector call counts",
    )
    p.add_argument(
        "--windows",
        action="store_true",
        help="also log each clip's [start, end] in epoch seconds (for power logs, bench_pipeline.py --davis)",
    )
    p.add_argument(
        "--trace",
        action="store_true",
        help="include per-frame latency, IoU and scheduler diagnostics (paced --details)",
    )
    a = p.parse_args()
    if a.spec and a.setting:
        p.error("--setting belongs to Keyframe 2, not to a --spec")
    spec = json.loads(a.spec) if a.spec else keyframe2(a.setting or "standard")
    if a.trace and not (a.details and spec.get("pace_fps")):
        p.error("--trace requires --details and a paced spec")
    val = set(split(a.davis_root, "val")) if a.details else set()
    if a.threads:
        import cv2

        cv2.setNumThreads(spec.get("cv_threads", a.threads))
    seqs = a.seqs
    if not seqs:
        import csv

        seqs = [
            r["seq"]
            for r in csv.DictReader(open(ROOT / "docs/stage2/sequences.csv"))
            if r["kept"] == "True"
        ]

    t_load = time.perf_counter()
    pipe, model = build(spec, a.threads)
    load_s = time.perf_counter() - t_load
    warm = load_frames(str(jpeg_dir(a.davis_root, seqs[0])))[:8]
    for _ in pipe.run(warm):
        pass
    if hasattr(pipe, "accel_ms"):
        pipe.accel_ms.clear()
        pipe.wait_ms.clear()

    proc = psutil.Process()
    ious, wall, nframes, lags, steps, lat_ms, windows = [], 0.0, 0, [], [], [], []
    cpu_s = 0.0  # process CPU time inside the pipeline loops only, the same span as `wall`
    val_ious, clips = [], {}
    for s in seqs:
        frames = load_frames(str(jpeg_dir(a.davis_root, s)))
        ref = MaskCache.load(Path(a.run_root) / s / f"{REF}.npz")
        gt = person_gt(load_ids(a.davis_root, s), ref.masks, 0.5).mask
        outs = []
        infos = []
        arr = []
        keys, retries = 0, []
        c0, t0, e0 = sum(proc.cpu_times()[:2]), time.perf_counter(), time.time()
        for mask, info in pipe.run(paced(frames, spec.get("pace_fps"), arr)):
            if spec.get("pace_fps"):
                lat_ms.append((time.perf_counter() - arr[len(outs)]) * 1e3)
            outs.append(mask)
            if a.trace:
                infos.append(info)
            if a.details:
                keys += int(info.get("keyframe", False))
                if info.get("retry"):
                    retries.append(len(outs) - 1)
            if "ms" in info:
                steps.append(info["ms"])
            if "lag" in info and info["lag"]:
                lags.append(info["lag"])
        wall += time.perf_counter() - t0
        cpu_s += sum(proc.cpu_times()[:2]) - c0
        windows.append([e0, time.time()])
        nframes += len(frames)
        assert len(outs) == len(frames), (s, len(outs), len(frames))
        clip_ious = [iou(m, g) for m, g in zip(outs, gt) if g.any()]
        ious += clip_ious
        if a.details:
            if s in val:
                val_ious.extend(clip_ious)
            clips[s] = {
                "val": s in val,
                "scored": len(clip_ious),
                "iou": float(np.mean(clip_ious)) if clip_ious else None,
            }
            if spec["mode"] in ("sync", "eff", "refresh", "keyframe2"):
                clips[s].update(detector_calls=keys, retry_frames=retries)
            if a.trace:
                it = iter(clip_ious)
                clips[s]["trace"] = {
                    "iou": [float(next(it)) if g.any() else None for g in gt],
                    "latency_ms": [round(v, 4) for v in lat_ms[-len(outs) :]],
                    "keyframes": [t for t, i in enumerate(infos) if i.get("keyframe")],
                    "deferred": [t for t, i in enumerate(infos) if i.get("deferred")],
                    "scheduler_ms": [round(i.get("scheduler_ms", 0), 5) for i in infos],
                    "wait_ms": [round(i.get("wait_ms", 0), 4) for i in infos],
                    "detect_ms": [round(i.get("detect_ms", 0), 4) for i in infos],
                    "lag": [int(i.get("lag", 0)) for i in infos],
                }
        print(f"{s}: {np.mean(clip_ious):.3f}", file=sys.stderr, flush=True)
    res = {
        **spec,
        "ms_per_frame": wall * 1e3 / nframes,
        "fps": nframes / wall,
        "iou_davis": float(np.mean(ious)),
        "p10_iou_davis": float(np.quantile(ious, 0.1)),
        "frames": nframes,
        "scored_frames": len(ious),
        "peak_ws_mb": peak_mb(),
        "cpu_cores_busy": cpu_s / wall,
        "load_s": load_s,
        "threads": a.threads,
        "machine": platform.processor(),
        "python": platform.python_version(),
    }
    if getattr(model, "providers", None):
        res["providers"] = model.providers
    if getattr(pipe, "refiner_providers", None):
        res["refiner_providers"] = pipe.refiner_providers
    if a.details:
        res["clips"] = clips
        if val_ious:
            res["val_frames"] = len(val_ious)
            res["val_iou"] = float(np.mean(val_ious))
            res["val_p10"] = float(np.quantile(val_ious, 0.1))
        if spec["mode"] in ("sync", "eff", "refresh", "keyframe2"):
            res["detector_calls"] = sum(c["detector_calls"] for c in clips.values())
            res["retries"] = sum(len(c["retry_frames"]) for c in clips.values())
    if hasattr(pipe, "accel_ms") and pipe.accel_ms:
        res["accel_ms_p50"] = float(np.median(pipe.accel_ms))
        res["wait_ms_mean"] = float(np.mean(pipe.wait_ms)) if pipe.wait_ms else 0.0
    if steps:  # per-frame time in the main loop (paced runs: work per frame, not throughput)
        res["step_ms_mean"], res["step_ms_p95"] = (
            float(np.mean(steps)),
            float(np.percentile(steps, 95)),
        )
    if lat_ms:  # live: frame arrival (camera time) to its mask
        fps = spec["pace_fps"]
        res |= {
            "latency_ms_p50": float(np.median(lat_ms)),
            "latency_ms_p95": float(np.percentile(lat_ms, 95)),
            "latency_ms_max": float(np.max(lat_ms)),
            "frac_over_frame_interval": float(np.mean(np.asarray(lat_ms) > 1000 / fps)),
        }
    if a.windows:
        res["windows"] = windows
    if lags:
        res["catchup_lag_frames_mean"] = float(np.mean(lags))
    pipe.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
