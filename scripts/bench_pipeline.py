"""Measured efficiency: per-call latency, end-to-end ms/frame, peak memory, and (on a laptop)
energy, for each strategy run with the real models (no caches).

    # 1. per-call medians -> runs/bench.json (feeds run_davis.py's cost model)
    python scripts/bench_pipeline.py micro data/DAVIS/JPEGImages/480p/dance-twirl

    # 2. end-to-end, one subprocess per strategy so peak RSS is per strategy
    python scripts/bench_pipeline.py e2e data/DAVIS/JPEGImages/480p/dance-twirl --seconds 20

    # 3. same on battery, with energy (Windows laptop; see README "Measuring energy")
    python scripts/bench_pipeline.py e2e <clip> --seconds 60 --power wmi
    python scripts/bench_pipeline.py e2e <clip> --seconds 60 --power hwinfo:C:/logs/hwinfo.csv

    # 4. energy per frame of whole configs over the 36 DAVIS clips (run_npu_async.py specs),
    #    3 rounds in rotated order after a 2-min idle baseline (README "Energy per frame")
    python scripts/bench_pipeline.py e2e data/DAVIS --davis --specs docs/energy/specs.json \
        --power hwinfo:C:/logs/hwinfo.csv --idle 120 --repeats 3 --out runs/energy.json

Every strategy processes the same frames (the clip, looped) for at least --seconds of wall
time. ms/frame is wall clock over all frames, single stream, models already loaded and warmed.
Energy per second of video = (mean power during the run - idle power) x (wall seconds spent
per second of 30 fps video). Idle power is measured for --idle seconds before the runs.
"""

import argparse
import atexit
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
    out = {
        "machine": f"{platform.processor() or platform.machine()} / {platform.system()}",
        "threads": a.threads,
        "frame_hw": list(frames.shape[1:3]),
        "clip": a.clip,
    }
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
    res = {
        **spec,
        "frames": count,
        "wall_s": wall,
        "ms_per_frame": wall * 1e3 / count,
        "p50_step_ms": float(np.median(lat)),
        "p95_ms": float(np.percentile(lat, 95)),
        "peak_rss_mb": peak_rss_mb(),
        "rss_after_load_mb": rss_before,
        "start": t0,
        "end": t0 + wall,
    }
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
        heavy = YoloPersonSegmenter(
            path, imgsz=spec.get("imgsz", 640), device=spec.get("device", "cpu")
        )
    heavy.warmup(frames[0])
    fs = spec.get("flow", "ultrafast@1+roi")
    roi = fs.endswith("+roi")
    preset, _, scale = fs.removesuffix("+roi").partition("@")
    refiner = None
    if spec.get("refiner"):
        from keyframe_lab.refiner_lite import RefinerLite

        refiner = RefinerLite.load(spec["refiner"], onnx=spec.get("refiner_onnx", True))
    pipe = LeanPipeline(
        heavy, spec.get("n", 8), preset, float(scale or 1), roi, refiner, spec.get("reset_tau")
    )
    for f in frames[:3]:
        pipe.step(f)
    rss_before = peak_rss_mb()
    lat, count, t0 = [], 0, time.perf_counter()
    while time.perf_counter() - t0 < a.seconds or count < len(frames):
        for f in frames:
            lat.append(pipe.step(f)[1]["ms"])
            count += 1
    wall = time.perf_counter() - t0
    print(
        json.dumps(
            {
                **spec,
                "frames": count,
                "wall_s": wall,
                "ms_per_frame": wall * 1e3 / count,
                "p50_step_ms": float(np.median(lat)),
                "p95_ms": float(np.percentile(lat, 95)),
                "max_ms": float(np.max(lat)),
                "peak_rss_mb": peak_rss_mb(),
                "rss_after_load_mb": rss_before,
                "start": t0,
                "end": t0 + wall,
            }
        )
    )


# ---------------------------------------------------------------- power sources
class PowerSampler:
    """Samples system power in watts in a background thread.

    wmi: Windows battery discharge rate (root\\wmi BatteryStatus.DischargeRate, mW). Laptop must
         be on battery. Whole-system power, which is what battery life depends on.
    hwinfo:<csv>: HWiNFO's sensor log. Read after the run and averaged over each strategy's time
         windows. Every "[W]" column is kept (package, cores, SoC, iGPU, NPU, battery, as the
         machine exposes them); the headline channel is the one containing "CPU Package Power".
         HWiNFO writes local wall-clock time, so start logging before running the benchmark.
    """

    def __init__(self, spec):
        self.kind, _, self.arg = spec.partition(":")
        self.samples: list[tuple[float, float]] = []  # headline channel
        self.channels: dict[str, list[tuple[float, float]]] = {}
        if self.kind == "wmi":
            self._wmi = subprocess.Popen(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "while($true){$b=Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus;"
                    "if(!$b.PowerOnline){Write-Output ([string]$b.DischargeRate)};"
                    "Start-Sleep -Milliseconds 250}",
                ],
                stdout=subprocess.PIPE,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            atexit.register(self._stop_wmi)
            self._thread = threading.Thread(target=self._wmi_loop, daemon=True)
            self._thread.start()

    def _wmi_loop(self):
        for line in self._wmi.stdout:
            try:
                mw = int(line)
            except ValueError:
                continue
            if 0 < mw < 0xFFFFFFFF:
                self.samples.append((time.time(), mw / 1000))

    def _stop_wmi(self):
        self._wmi.kill()
        self._wmi.wait()
        self._thread.join(timeout=2)
        self._wmi.stdout.close()

    def stop(self):
        if self.kind == "hwinfo":
            time.sleep(2)  # let HWiNFO flush the last rows
            for name, samples in read_hwinfo(self.arg).items():
                self.channels[name] = samples
            head = next(
                (c for c in self.channels if "CPU Package Power" in c), next(iter(self.channels))
            )
            self.samples = self.channels[head]
            self.head = head
        else:
            if self.kind == "wmi":
                self._stop_wmi()
                atexit.unregister(self._stop_wmi)
            self.channels = {"Battery discharge [W]": self.samples}
            self.head = "Battery discharge [W]"

    def mean_watts(self, t0, t1, samples=None):
        return self.mean_over([(t0, t1)], samples)

    def mean_over(self, windows, samples=None):
        """Mean power over the samples that fall inside any of the [t0, t1] windows."""
        samples = self.samples if samples is None else samples
        t = np.array([s[0] for s in samples])
        w = np.array([s[1] for s in samples], float)
        keep = np.zeros(len(t), bool)
        for t0, t1 in windows:
            keep |= (t >= t0) & (t <= t1)
        v = w[keep & np.isfinite(w)]
        return (float(v.mean()) if len(v) else float("nan")), int(len(v))


def max_gap(samples, windows):
    t = np.array([x[0] for x in samples])
    gaps = [0.0]
    for t0, t1 in windows:
        e = np.concatenate([[t0], t[(t >= t0) & (t <= t1)], [t1]])
        gaps.append(float(np.diff(e).max()))
    return max(gaps)


def read_hwinfo(path):
    """{column: [(epoch seconds, watts)]} for every power column of an HWiNFO CSV log.

    Read row by row against the first header: when logging is restarted into the same file,
    HWiNFO appends rows that can carry extra sensors as new trailing columns (no new header),
    and the last row may be half written."""
    import csv
    from datetime import datetime

    with open(path, encoding="latin-1", newline="") as f:
        rows = csv.reader(f)
        head = next(rows)
        cols = {i: c for i, c in enumerate(head) if "[W]" in c}
        out = {c: [] for c in cols.values()}
        for r in rows:
            if len(r) < len(head):
                continue
            try:  # HWiNFO logs local time; .timestamp() on a naive datetime treats it as local, like time.time()
                t = datetime.strptime(f"{r[0]} {r[1]}", "%d.%m.%Y %H:%M:%S.%f").timestamp()
            except ValueError:
                continue  # trailing header / sensor-name rows
            for i, c in cols.items():
                try:
                    out[c].append((t, float(r[i])))
                except ValueError:
                    pass
    out = {c: v for c, v in out.items() if v}
    if not out:
        raise SystemExit(f"no [W] columns in {path}")
    return out


def e2e(a):
    if a.specs:  # explicit list, e.g. the lean configs from docs/lean/e2e_specs.json
        specs = json.loads(Path(a.specs).read_text())
        return run_specs(a, specs)
    specs = [{"mode": "heavy"}, {"mode": "tiny"}]
    for n in a.ns:
        specs += [
            {"mode": "hold", "n": n},
            {"mode": "chained", "n": n},
            {"mode": "straight", "n": n},
        ]
        if a.refiner and Path(a.refiner).exists():
            specs.append({"mode": "chained_refined", "n": n})
    specs.append({"mode": "chained", "n": 8, "flow": "fast@0.5"})
    specs.append({"mode": "async_catchup", "flow": "fast@0.5"})
    return run_specs(a, specs)


def run_specs(a, specs):
    if a.davis:
        return run_davis_specs(a, specs)
    power = PowerSampler(a.power) if a.power else None
    idle = None
    if power:
        print(f"measuring idle power for {a.idle} s, leave the machine alone")
        t0 = time.time()
        time.sleep(a.idle)
        idle = (t0, time.time())
    results = []
    for spec in specs:
        cmd = [
            sys.executable,
            __file__,
            "worker",
            a.clip,
            "--spec",
            json.dumps(spec),
            "--seconds",
            str(a.seconds),
            "--threads",
            str(a.threads),
            "--heavy",
            a.heavy,
            "--tiny",
            a.tiny,
            "--flows",
            *a.flows,
        ]
        if a.refiner:
            cmd += ["--refiner", a.refiner]
        if a.long_side:
            cmd += ["--long-side", str(a.long_side)]
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
        )
        if out.returncode:
            print(out.stderr[-2000:])
            raise SystemExit(f"worker failed for {spec}")
        r = json.loads(out.stdout.strip().splitlines()[-1])
        r["wall_start"], r["wall_end"] = time.time() - r["wall_s"], time.time()
        results.append(r)
        print(r)
    if power:
        power.stop()
        p_idle = power.mean_watts(*idle)[0]
        for r in results:
            p = power.mean_watts(r["wall_start"], r["wall_end"])[0]
            r["power_w"], r["idle_w"] = p, p_idle
            # wall seconds spent per second of video, times power above idle
            r["joules_per_video_s"] = (p - p_idle) * (r["ms_per_frame"] * VIDEO_FPS / 1000)
    heavy_ms = next(
        (r["ms_per_frame"] for r in results if r["mode"] == "heavy"), results[0]["ms_per_frame"]
    )
    for r in results:
        r["speedup_vs_heavy"] = heavy_ms / r["ms_per_frame"]
        r["fits_30fps"] = r["ms_per_frame"] <= 1000 / VIDEO_FPS
    meta = {
        "machine": f"{platform.processor() or platform.machine()} / {platform.system()}",
        "threads": a.threads,
        "clip": a.clip,
        "power": a.power,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print("wrote", a.out)


def battery():
    import psutil

    b = psutil.sensors_battery()
    return (b.percent, b.power_plugged) if b else (None, None)


def run_davis_specs(a, specs):
    """Each spec is one scripts/run_npu_async.py config over the 36 kept DAVIS clips (a.clip is
    the DAVIS root). Optional "python" key: interpreter for that config (e.g. the torch Python
    for "tiny", .venv-npu for the NPU). Runs a.repeats rounds, rotating the order each round so
    drift (battery level, temperature) doesn't always land on the same config, with a.cooldown
    seconds between runs. Power is averaged only over the clips' own time windows, so JPEG
    decoding and model loading between clips are not counted.

    Per run: energy per frame above idle = (P - P_idle) x time in the clips / frames, and the
    same for every power channel the log has."""
    if a.power == "wmi":
        if a.from_runs:
            raise SystemExit("WMI records live samples. Use energy_table.py on the saved JSON.")
        if battery()[1] is not False:
            raise SystemExit("Unplug the laptop before measuring battery discharge.")
    if (
        sys.platform == "win32"
    ):  # keep the laptop out of Modern Standby while unattended (lid must stay open)
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
    power = PowerSampler(a.power) if a.power else None
    log = Path(a.out).with_suffix(".runs.jsonl")
    if a.from_runs:  # recompute energy from a finished run log against the power log
        lines = [json.loads(x) for x in Path(a.from_runs).read_text().splitlines() if x.strip()]
        results = [r for r in lines if "windows" in r]
        idle = (
            [tuple(a.idle_window)]
            if a.idle_window
            else [tuple(r["idle_window"]) for r in lines if "idle_window" in r]
        )
        return write_energy(a, results, power, idle)
    log.parent.mkdir(parents=True, exist_ok=True)
    idle = None
    if power:
        pct, plugged = battery()
        print(
            f"battery {pct}% {'plugged in' if plugged else 'on battery'}; idle baseline {a.idle:.0f} s, "
            "leave the machine alone",
            flush=True,
        )
        t0 = time.time()
        time.sleep(a.idle)
        idle = [(t0, time.time())]
        if power.kind == "wmi" and (
            not power.samples or max_gap(power.samples, idle) > 2 or battery()[1] is not False
        ):
            raise SystemExit("Incomplete WMI idle baseline. Check battery discharge and retry.")
        with open(log, "a") as f:
            f.write(json.dumps({"idle_window": idle[0]}) + "\n")
    results = []
    for rnd in range(a.repeats):
        order = specs[rnd % len(specs) :] + specs[: rnd % len(specs)]
        for spec in order:
            pct, plugged = battery()
            if pct is not None and not plugged and pct < a.min_battery:
                print(
                    f"battery at {pct}%, below --min-battery {a.min_battery}; stopping", flush=True
                )
                break
            spec = dict(spec)
            py = spec.pop("python", None) or sys.executable
            py = py if Path(py).is_absolute() else str(ROOT / py)
            if not Path(py).exists():
                raise SystemExit(
                    f"interpreter {py} for {spec.get('label', spec)} not found: create that venv "
                    '(docs/reproduce.md for .venv, docs/laptop.md for .venv-npu) or edit "python" in the specs'
                )
            tmp = log.with_name(log.stem + ".tmp.jsonl")
            tmp.unlink(missing_ok=True)
            cmd = [
                py,
                str(ROOT / "scripts/run_npu_async.py"),
                a.clip,
                "--spec",
                json.dumps(spec),
                "--windows",
                "--run-root",
                a.run_root,
                "--threads",
                str(a.threads),
                "--out",
                str(tmp),
            ]
            if a.details:
                cmd.append("--details")
            print(
                f"round {rnd + 1}/{a.repeats}: {spec.get('label', spec)} (battery {pct}%)",
                flush=True,
            )
            out = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"},
            )
            if out.returncode:
                print(out.stderr[-3000:])
                raise SystemExit(f"run failed for {spec}")
            r = json.loads(tmp.read_text().strip().splitlines()[-1])
            r["round"], r["battery_pct_start"], r["plugged"] = rnd + 1, pct, plugged
            r["battery_pct_end"], r["plugged_end"] = battery()
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
            results.append(r)
            print(f"  {r['ms_per_frame']:.1f} ms/frame, IoU {r['iou_davis']:.3f}", flush=True)
            time.sleep(a.cooldown)
        else:
            continue
        break
    write_energy(a, results, power, idle)


def write_energy(a, results, power, idle):
    idle_w = None
    if power:
        power.stop()
        idle_w = {c: power.mean_over(idle, s)[0] for c, s in power.channels.items()}
        for r in results:
            secs = sum(t1 - t0 for t0, t1 in r["windows"])
            ch = {}
            for c, s in power.channels.items():
                p, n = power.mean_over(r["windows"], s)
                ch[c] = {
                    "w": p,
                    "idle_w": idle_w[c],
                    "mj_per_frame": (p - idle_w[c]) * secs / r["frames"] * 1e3,
                    "samples": n,
                }
            h = ch[power.head]
            r |= {
                "power_channel": power.head,
                "power_w": h["w"],
                "idle_w": h["idle_w"],
                "mj_per_frame": h["mj_per_frame"],
                "mj_per_frame_gross": h["w"] * secs / r["frames"] * 1e3,
                "samples": h["samples"],
                "secs_in_clips": secs,
                "channels": ch,
                # a gap means HWiNFO stopped sampling (e.g. the laptop went to sleep): discard the run
                "max_sample_gap_s": max_gap(power.samples, r["windows"]),
            }
    meta = {
        "machine": f"{platform.processor() or platform.machine()} / {platform.system()}",
        "threads": a.threads,
        "davis": a.clip,
        "power": a.power,
        "idle_s": a.idle,
        "repeats": a.repeats,
        "cooldown_s": a.cooldown,
    }
    if power:
        meta["idle_w"], meta["idle_window"] = idle_w, idle
        if power.kind == "wmi":
            # Preserve the battery trace so the headline numbers can be recomputed.
            meta["battery_samples"] = power.samples
    Path(a.out).write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print("wrote", a.out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["micro", "e2e", "worker"])
    p.add_argument("clip", help="video file or image folder")
    p.add_argument("--heavy", default="weights/yolo11x-seg.pt")
    p.add_argument("--tiny", default="weights/yolo11n-seg.pt")
    p.add_argument(
        "--refiner", default="models/refiner.pt", help="trained weights are committed here"
    )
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
    p.add_argument("--run-root", default="runs/davis", help="reference mask caches for --davis")
    p.add_argument("--details", action="store_true", help="pass --details to the DAVIS runner")
    p.add_argument("--out", default=None)
    p.add_argument(
        "--davis",
        action="store_true",
        help="e2e: clip is a DAVIS root; run each --specs entry over the 36 kept clips via run_npu_async.py",
    )
    p.add_argument("--repeats", type=int, default=1, help="e2e --davis: rounds over all specs")
    p.add_argument(
        "--cooldown", type=float, default=20, help="e2e --davis: seconds of rest between runs"
    )
    p.add_argument(
        "--from-runs", help="e2e --davis: recompute energy for a finished .runs.jsonl, no new runs"
    )
    p.add_argument(
        "--idle-window", type=float, nargs=2, help="with --from-runs: idle [t0 t1] in epoch seconds"
    )
    p.add_argument(
        "--min-battery", type=float, default=25, help="e2e --davis: stop below this %% on battery"
    )
    a = p.parse_args()
    if a.out is None:
        a.out = "runs/bench.json" if a.cmd == "micro" else "runs/bench_e2e.json"
    {"micro": micro, "e2e": e2e, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    main()
