"""Measured efficiency: per-call latency, end-to-end ms/frame, peak memory, and (on a laptop)
energy, for each strategy run with the real models (no caches).

    # 1. per-call medians -> runs/bench.json (feeds run_davis.py's cost model)
    python scripts/bench_pipeline.py micro data/DAVIS/JPEGImages/480p/dance-twirl

    # 2. end-to-end, one subprocess per strategy so peak RSS is per strategy
    python scripts/bench_pipeline.py e2e data/DAVIS/JPEGImages/480p/dance-twirl --seconds 20

    # 3. same on battery, with energy (Windows laptop; see README "Measuring energy")
    python scripts/bench_pipeline.py e2e <clip> --seconds 60 --power wmi
    python scripts/bench_pipeline.py e2e <clip> --seconds 60 --power hwinfo:C:/logs/hwinfo.csv

Every strategy processes the same frames (the clip, looped) for at least --seconds of wall
time. ms/frame is wall clock over all frames, single stream, models already loaded and warmed.
Energy per second of video = (mean power during the run - idle power) x (wall seconds spent
per second of 30 fps video). Idle power is measured for --idle seconds before the runs.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIDEO_FPS = 30.0  # budget: 33.3 ms per frame


def peak_rss_mb() -> float:
    import psutil

    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):  # Windows
        return mi.peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


def load_clip(path, long_side=None):
    from keyframe_lab.video import load_frames

    return load_frames(path, long_side=long_side)


def flow_from(spec):
    from keyframe_lab.flow import DISFlow

    preset, _, scale = spec.partition("@")
    return DISFlow(preset, float(scale or 1))


# ---------------------------------------------------------------- micro
def micro(a):
    import torch

    from keyframe_lab.flow import warp
    from keyframe_lab.models import YoloPersonSegmenter

    torch.set_num_threads(a.threads)
    frames = load_clip(a.clip, a.long_side)
    out = {"machine": f"{platform.processor() or platform.machine()} / {platform.system()}", "threads": a.threads,
           "frame_hw": list(frames.shape[1:3]), "clip": a.clip}
    for key, w in (("heavy_ms", a.heavy), ("tiny_ms", a.tiny)):
        m = YoloPersonSegmenter(w)
        m.warmup(frames[0])
        ms = [m(frames[i % len(frames)]).ms for i in range(a.calls)]
        out[key] = float(np.median(ms))
        print(key, out[key])
    out["flow_ms"] = {}
    for spec in a.flows:
        f = flow_from(spec)
        f(frames[1], frames[0])
        ms = [f(frames[(i + 1) % len(frames)], frames[i % len(frames)]).ms for i in range(a.calls)]
        out["flow_ms"][spec] = float(np.median(ms))
        print("flow", spec, out["flow_ms"][spec])
    fl = flow_from(a.flows[0])(frames[1], frames[0]).flow
    m = np.ones(frames.shape[1:3], np.float32)
    ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        warp(m, fl)
        ms.append((time.perf_counter() - t0) * 1e3)
    out["warp_ms"] = float(np.median(ms))
    if a.refiner and Path(a.refiner).exists():
        from keyframe_lab.refiner import Refiner

        r = Refiner.load(a.refiner)
        conf = np.ones_like(m)
        r(frames[0], m, conf)
        ms = []
        for i in range(a.calls):
            t0 = time.perf_counter()
            r(frames[i % len(frames)], m, conf)
            ms.append((time.perf_counter() - t0) * 1e3)
        out["refine_ms"] = float(np.median(ms))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("wrote", a.out)


# ---------------------------------------------------------------- one strategy (subprocess)
def worker(a):
    spec = json.loads(a.spec)
    mode, n = spec["mode"], spec.get("n", 1)
    if mode == "lean":  # before importing torch: an ONNX-only pipeline never loads it
        return lean_worker(a, spec, load_clip(a.clip, a.long_side))
    import torch

    from keyframe_lab.models import YoloPersonSegmenter
    from keyframe_lab.online import AsyncCatchUp, SyncPipeline

    torch.set_num_threads(a.threads)
    frames = load_clip(a.clip, a.long_side)
    heavy = YoloPersonSegmenter(a.heavy) if mode not in ("tiny",) else None
    tiny = YoloPersonSegmenter(a.tiny) if mode == "tiny" else None
    flow = flow_from(spec.get("flow", a.flows[0]))
    refiner = None
    if mode == "chained_refined":
        from keyframe_lab.refiner import Refiner

        refiner = Refiner.load(a.refiner)
    for m in (heavy, tiny):
        if m:
            m.warmup(frames[0])
    if mode == "async_catchup":
        eng = AsyncCatchUp(heavy, flow)
        step = lambda f: eng.step(f)  # noqa: E731
    else:
        pipe = SyncPipeline(mode, heavy, tiny, flow, n, refiner)
        step = pipe.step
    for f in frames[: min(len(frames), 3)]:  # warm caches / allocations
        step(f)
    rss_before = peak_rss_mb()
    count, t0 = 0, time.perf_counter()
    lat = []
    buf_peak = 0
    while time.perf_counter() - t0 < a.seconds or count < len(frames):
        for f in frames:
            t1 = time.perf_counter()
            step(f)
            lat.append((time.perf_counter() - t1) * 1e3)
            count += 1
            if mode == "async_catchup":  # live pacing: frames arrive at 30 fps at most
                buf_peak = max(buf_peak, eng.buffer_bytes)
                time.sleep(max(0.0, 1 / VIDEO_FPS - (time.perf_counter() - t1)))
    wall = time.perf_counter() - t0
    res = {**spec, "frames": count, "wall_s": wall, "ms_per_frame": wall * 1e3 / count,
           "p50_step_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)), "peak_rss_mb": peak_rss_mb(), "rss_after_load_mb": rss_before,
           "start": t0, "end": t0 + wall}
    if mode == "async_catchup":
        # wall time here is paced to 30 fps, so report the cheap path's own per-frame time;
        # the big model runs concurrently in its thread on the same cores
        res["buffer_peak_mb"] = buf_peak / 2**20
        res["ms_per_frame"] = res["p50_step_ms"]
        res["mean_latency_frames"] = eng.last_latency_frames
        eng.close()
    print(json.dumps(res))


def lean_worker(a, spec, frames):
    """{"mode": "lean", "heavy": "weights/yolo11x-seg.pt", "imgsz": 640, "n": 8,
        "flow": "ultrafast@1+roi", "refiner": "models/refiner_lite.pt", "reset_tau": 12, "device": "cpu|dml"}"""
    from keyframe_lab.lean import LeanPipeline

    path = spec.get("heavy", a.heavy)
    if path.endswith(".onnx"):  # e.g. INT8 export from scripts/export_onnx.py --quantize
        from keyframe_lab.ort_seg import OrtSegmenter

        heavy = OrtSegmenter(path, spec.get("device", "cpu"), threads=a.threads)
    else:
        import torch

        from keyframe_lab.models import YoloPersonSegmenter

        torch.set_num_threads(a.threads)
        heavy = YoloPersonSegmenter(path, imgsz=spec.get("imgsz", 640), device=spec.get("device", "cpu"))
    heavy.warmup(frames[0])
    fs = spec.get("flow", "ultrafast@1+roi")
    roi = fs.endswith("+roi")
    preset, _, scale = fs.removesuffix("+roi").partition("@")
    refiner = None
    if spec.get("refiner"):
        from keyframe_lab.refiner_lite import RefinerLite

        refiner = RefinerLite.load(spec["refiner"], onnx=spec.get("refiner_onnx", True))
    pipe = LeanPipeline(heavy, spec.get("n", 8), preset, float(scale or 1), roi, refiner, spec.get("reset_tau"))
    for f in frames[:3]:
        pipe.step(f)
    rss_before = peak_rss_mb()
    lat, count, t0 = [], 0, time.perf_counter()
    while time.perf_counter() - t0 < a.seconds or count < len(frames):
        for f in frames:
            lat.append(pipe.step(f)[1]["ms"])
            count += 1
    wall = time.perf_counter() - t0
    print(json.dumps({**spec, "frames": count, "wall_s": wall, "ms_per_frame": wall * 1e3 / count,
                      "p50_step_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)),
                      "max_ms": float(np.max(lat)), "peak_rss_mb": peak_rss_mb(), "rss_after_load_mb": rss_before,
                      "start": t0, "end": t0 + wall}))


# ---------------------------------------------------------------- power sources
class PowerSampler:
    """Samples system power in watts in a background thread.

    wmi: Windows battery discharge rate (root\\wmi BatteryStatus.DischargeRate, mW). Laptop must
         be on battery. Whole-system power, which is what battery life depends on.
    hwinfo:<csv>: HWiNFO's sensor log, column containing "CPU Package Power". Read after
         the run and integrated over each strategy's time window. HWiNFO's own clock is used,
         so start logging before running the benchmark.
    """

    def __init__(self, spec):
        self.kind, _, self.arg = spec.partition(":")
        self.samples: list[tuple[float, float]] = []
        self._stop = False
        if self.kind == "wmi":
            threading.Thread(target=self._wmi_loop, daemon=True).start()

    def _wmi_loop(self):
        cmd = ["powershell", "-NoProfile", "-Command",
               "while($true){$b=Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus;"
               "Write-Output ([string]$b.DischargeRate); Start-Sleep -Milliseconds 1000}"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        for line in p.stdout:
            if self._stop:
                p.kill()
                break
            try:
                self.samples.append((time.time(), float(line.split()[0]) / 1000))
            except (ValueError, IndexError):
                pass

    def stop(self):
        self._stop = True
        if self.kind == "hwinfo":
            import pandas as pd

            df = pd.read_csv(self.arg, encoding="latin-1")
            col = next(c for c in df.columns if "CPU Package Power" in c)
            ts = pd.to_datetime(df["Date"] + " " + df["Time"], dayfirst=True, errors="coerce")
            df = df[ts.notna()]
            ts = ts[ts.notna()]
            self.samples = list(zip((ts.astype("int64") / 1e9).tolist(), pd.to_numeric(df[col], errors="coerce")))

    def mean_watts(self, t0, t1):
        v = [w for t, w in self.samples if t0 <= t <= t1 and w == w]
        return float(np.mean(v)) if v else float("nan")


def e2e(a):
    if a.specs:  # explicit list, e.g. the lean configs from docs/lean/e2e_specs.json
        specs = json.loads(Path(a.specs).read_text())
        return run_specs(a, specs)
    specs = [{"mode": "heavy"}, {"mode": "tiny"}]
    for n in a.ns:
        specs += [{"mode": "hold", "n": n}, {"mode": "chained", "n": n}, {"mode": "straight", "n": n}]
        if a.refiner and Path(a.refiner).exists():
            specs.append({"mode": "chained_refined", "n": n})
    specs.append({"mode": "chained", "n": 8, "flow": "fast@0.5"})
    specs.append({"mode": "async_catchup", "flow": "fast@0.5"})
    return run_specs(a, specs)


def run_specs(a, specs):
    power = PowerSampler(a.power) if a.power else None
    idle = None
    if power:
        print(f"measuring idle power for {a.idle} s, leave the machine alone")
        t0 = time.time()
        time.sleep(a.idle)
        idle = (t0, time.time())
    results = []
    for spec in specs:
        cmd = [sys.executable, __file__, "worker", a.clip, "--spec", json.dumps(spec), "--seconds", str(a.seconds),
               "--threads", str(a.threads), "--heavy", a.heavy, "--tiny", a.tiny, "--flows", *a.flows]
        if a.refiner:
            cmd += ["--refiner", a.refiner]
        if a.long_side:
            cmd += ["--long-side", str(a.long_side)]
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
        if out.returncode:
            print(out.stderr[-2000:])
            raise SystemExit(f"worker failed for {spec}")
        r = json.loads(out.stdout.strip().splitlines()[-1])
        r["wall_start"], r["wall_end"] = time.time() - r["wall_s"], time.time()
        results.append(r)
        print(r)
    if power:
        power.stop()
        p_idle = power.mean_watts(*idle)
        for r in results:
            p = power.mean_watts(r["wall_start"], r["wall_end"])
            r["power_w"], r["idle_w"] = p, p_idle
            # wall seconds spent per second of video, times power above idle
            r["joules_per_video_s"] = (p - p_idle) * (r["ms_per_frame"] * VIDEO_FPS / 1000)
    heavy_ms = next((r["ms_per_frame"] for r in results if r["mode"] == "heavy"), results[0]["ms_per_frame"])
    for r in results:
        r["speedup_vs_heavy"] = heavy_ms / r["ms_per_frame"]
        r["fits_30fps"] = r["ms_per_frame"] <= 1000 / VIDEO_FPS
    meta = {"machine": f"{platform.processor() or platform.machine()} / {platform.system()}", "threads": a.threads,
            "clip": a.clip, "power": a.power}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print("wrote", a.out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["micro", "e2e", "worker"])
    p.add_argument("clip", help="video file or image folder")
    p.add_argument("--heavy", default="weights/yolo11x-seg.pt")
    p.add_argument("--tiny", default="weights/yolo11n-seg.pt")
    p.add_argument("--refiner", default="models/refiner.pt", help="trained weights are committed here")
    p.add_argument("--flows", nargs="+", default=["medium", "fast@0.5"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--long-side", type=int, default=None)
    p.add_argument("--calls", type=int, default=30)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--idle", type=float, default=30)
    p.add_argument("--ns", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--power", help="wmi | hwinfo:<path to csv>")
    p.add_argument("--spec")
    p.add_argument("--specs", help="JSON file with a list of specs for e2e")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.out is None:
        a.out = "runs/bench.json" if a.cmd == "micro" else "runs/bench_e2e.json"
    {"micro": micro, "e2e": e2e, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    main()
