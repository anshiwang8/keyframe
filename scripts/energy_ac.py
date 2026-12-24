"""Chip power of each configuration on AC power, from the Windows Energy Meter counters.

The package counter covers the CPU cores, the NPU and the rest of the chip, needs no admin rights
and works while the battery charges. It leaves out the display, SSD, Wi-Fi and charging losses.

All pipelines live in one process and take turns on every clip in a shuffled order, a few seconds
apart, together with an idle window of the same length. Background work therefore hits every
configuration about equally, and differences are taken within a clip.

The processing time of a frame includes detector work done in the background for it; its latency
is the time from its arrival to its mask. `--methods` picks configurations of deadline_bench.py.

    $env:PYTHONPATH='.'
    .venv-npu\\Scripts\\python.exe scripts/energy_ac.py run --rounds 3 --out runs/energy/ac.jsonl
    .venv-npu\\Scripts\\python.exe scripts/energy_ac.py report --out runs/energy/ac.jsonl
"""

import argparse
import ctypes
import json
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

METHODS = ["n_lean", "m_lean", "kf_accurate", "kf_balanced", "kf_fast"]
REFERENCES = ("n_lean", "m_lean", "kf_balanced")
PWH = 3.6e-9  # the counters are in picowatt-hours


class Raw(ctypes.Structure):
    _fields_ = [
        ("status", wintypes.DWORD),
        ("stamp", wintypes.FILETIME),
        ("first", ctypes.c_longlong),
        ("second", ctypes.c_longlong),
        ("multi", wintypes.DWORD),
    ]


class Meter:
    """Cumulative energy of the chip package and of its CPU cores, in joules."""

    def __init__(self, cores=8):
        self.pdh = ctypes.WinDLL("pdh")
        self.query = wintypes.HANDLE()
        self._ok(self.pdh.PdhOpenQueryW(None, ctypes.c_void_p(0), ctypes.byref(self.query)))
        self.counters = []
        for name in ["PKG", *(f"Core{i}_CORE" for i in range(cores))]:
            h = wintypes.HANDLE()
            path = f"\\Energy Meter(RAPL_Package0_{name})\\Energy"
            self._ok(
                self.pdh.PdhAddEnglishCounterW(
                    self.query, path, ctypes.c_void_p(0), ctypes.byref(h)
                )
            )
            self.counters.append(h)

    @staticmethod
    def _ok(rc):
        if rc:
            raise OSError(f"performance counter error {rc & 0xFFFFFFFF:#x}")

    def read(self):
        """(time in seconds, package joules, joules of all CPU cores)"""
        self._ok(self.pdh.PdhCollectQueryData(self.query))
        now, joules = time.perf_counter(), []
        for h in self.counters:
            raw = Raw()
            self._ok(self.pdh.PdhGetRawCounterValue(h, None, ctypes.byref(raw)))
            if raw.status > 1:
                raise OSError(f"invalid counter value, status {raw.status:#x}")
            joules.append(raw.first * PWH)
        return now, joules[0], sum(joules[1:])


class LastInput(ctypes.Structure):
    _fields_ = [("size", wintypes.UINT), ("tick", wintypes.DWORD)]


def input_age():
    """Seconds since the last keyboard or mouse input."""
    x = LastInput(ctypes.sizeof(LastInput), 0)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(x))
    return ((ctypes.windll.kernel32.GetTickCount() - x.tick) & 0xFFFFFFFF) / 1000


class Cycles:
    """CPU time of this process from its cycle count. The usual process times advance in clock
    ticks of up to 15.6 ms, which is coarse for bursts of work a few milliseconds long."""

    def __init__(self):
        self.k = ctypes.WinDLL("kernel32")
        self.k.GetCurrentProcess.restype = self.k.GetCurrentThread.restype = wintypes.HANDLE
        self.k.QueryProcessCycleTime.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        rates = []
        for _ in range(20):  # the best of short busy loops: one that was never interrupted
            c0, t0 = self.raw(), time.perf_counter()
            while time.perf_counter() - t0 < 0.01:
                pass
            rates.append((self.raw() - c0) / (time.perf_counter() - t0))
        self.hz = max(rates)

    def raw(self):
        n = ctypes.c_ulonglong()
        if not self.k.QueryProcessCycleTime(self.k.GetCurrentProcess(), ctypes.byref(n)):
            raise ctypes.WinError()
        return n.value

    def seconds(self):
        return self.raw() / self.hz


def run(a):
    import cv2
    import psutil

    from keyframe_lab.cache import MaskCache
    from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
    from keyframe_lab.masks import iou
    from keyframe_lab.video import load_frames
    from scripts.deadline_bench import configs, lean_configs
    from scripts.run_npu_async import REF, build, paced
    from scripts.sched_live_check import clips

    cv2.setNumThreads(1)
    methods = a.methods or METHODS
    known = lean_configs()
    if not known.keys() >= set(methods):  # the others need the policies of docs/sched
        known = configs()
    bad = [k for k in methods if known.get(k, {}).get("pace_fps") != 30]
    if bad or len(set(methods)) != len(methods):
        raise SystemExit(f"unknown, repeated or not paced at 30 fps: {bad or methods}")
    specs = {k: known[k] for k in methods}
    cycles = Cycles()
    print(f"cycle counter runs at {cycles.hz / 1e9:.3f} GHz", flush=True)
    pipes = {k: build(specs[k], 1)[0] for k in methods}
    train, val = clips()
    names = a.seqs or sorted(train + val)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = list(map(json.loads, a.out.read_text().splitlines())) if a.out.exists() else []
    if any(methods_of(r) != methods for r in rows):
        raise SystemExit("the archive holds other configurations; use a fresh --out")
    done = {(r["round"], r["clip"]) for r in rows}
    meter, proc = Meter(), psutil.Process()

    def cpu():
        s = psutil.cpu_times()
        return sum(proc.cpu_times()[:2]), s.user + s.system, cycles.seconds()

    # Keep the system and the display on while this process runs; no settings are changed.
    ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003))
    try:
        for rnd in range(a.rounds):
            rng = np.random.default_rng(a.seed + rnd)
            for clip in rng.permutation(names).tolist():
                if (rnd, clip) in done:
                    continue
                if not psutil.sensors_battery().power_plugged:
                    raise RuntimeError("disconnected from AC")
                frames = load_frames(str(jpeg_dir("data/DAVIS", clip)))
                ref = MaskCache.load(Path("runs/davis") / clip / f"{REF}.npz")
                gt = person_gt(load_ids("data/DAVIS", clip), ref.masks, 0.5).mask
                row = dict(round=rnd, clip=clip, val=clip in val, frames=len(frames))
                row |= dict(methods=methods, runs={})
                for name in rng.permutation(["idle", *methods]).tolist():
                    masks, arrivals, latency, step, keys, late = [], [], [], [], 0, 0
                    if name != "idle":  # reload this network on the NPU before the clock starts
                        for _ in pipes[name].run(frames[:4]):
                            pass
                    time.sleep(0.4)
                    (c0, s0, y0), (t0, p0, k0) = cpu(), meter.read()
                    if name == "idle":
                        time.sleep(len(frames) / 30)
                    else:
                        for mask, info in pipes[name].run(paced(frames, 30, arrivals)):
                            latency.append((time.perf_counter() - arrivals[len(masks)]) * 1e3)
                            masks.append(mask)
                            waited = info.get("wait_ms", 0) if info.get("look_ms") else 0
                            step.append(info["ms"] - waited + info.get("look_ms", 0))
                            keys += int(info.get("keyframe", False))
                            late += int(info.get("deferred", False))
                        # the last frame's interval belongs to the clip too
                        time.sleep(max(0, t0 + len(frames) / 30 - time.perf_counter()))
                    (t1, p1, k1), (c1, s1, y1) = meter.read(), cpu()
                    dt = t1 - t0
                    row["runs"][name] = dict(
                        seconds=dt,
                        package_j=p1 - p0,
                        cores_j=k1 - k0,
                        cpu_s=c1 - c0,
                        cycle_s=y1 - y0,
                        other_cores=(s1 - s0 - (c1 - c0)) / dt,
                        input_age_s=round(input_age(), 1),
                        calls=keys,
                        deferred=late,
                        step_ms=[round(v, 3) for v in step],
                        latency_ms=[round(v, 3) for v in latency],
                        iou=[float(iou(m, g)) for m, g in zip(masks, gt) if g.any()],
                    )
                with a.out.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                w = {k: v["package_j"] / v["seconds"] for k, v in row["runs"].items()}
                print(rnd + 1, clip, {k: round(w[k], 1) for k in ["idle", *methods]}, flush=True)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000000))


def methods_of(row):
    return list(row.get("methods", METHODS))  # the first archives held the default ones


def summary(paths, draws=5000):
    """Per-configuration means and paired differences over one or more sessions."""
    parts = [list(map(json.loads, Path(p).read_text().splitlines())) for p in paths]
    rows = [r for part in parts for r in part]
    session = np.repeat(np.arange(len(parts)), [len(part) for part in parts])
    methods = methods_of(rows[0])
    if any(methods_of(r) != methods for r in rows):
        raise ValueError("the sessions hold different configurations")
    names = ["idle", *methods]
    clips = sorted({r["clip"] for r in rows})
    joules = np.array([[r["runs"][k]["package_j"] for k in names] for r in rows])
    seconds = np.array([[r["runs"][k]["seconds"] for k in names] for r in rows])
    other = np.array([[r["runs"][k]["other_cores"] for k in names] for r in rows])
    frames = np.array([r["frames"] for r in rows], float)
    # Ticks of the ordinary process timer are coarse; use the cycle counts where they exist.
    exact = np.array(["cycle_s" in r["runs"]["idle"] for r in rows])
    timed = exact if exact.any() else ~exact
    key = "cycle_s" if exact.any() else "cpu_s"
    cpu = np.array([[r["runs"][k].get(key, np.nan) for k in names] for r in rows])
    cpu = 1e3 * cpu / frames[:, None]
    watts = joules / seconds
    # Watts per busy background core, from differences within a block after removing each
    # session's configuration means, so that uneven background work can be subtracted.
    dw, do = watts - watts.mean(1, keepdims=True), other - other.mean(1, keepdims=True)
    for i in range(len(parts)):
        dw[session == i] -= dw[session == i].mean(0)
        do[session == i] -= do[session == i].mean(0)
    slope = float((dw * do).sum() / (do * do).sum())
    level = watts - slope * (other - other.mean(1, keepdims=True))

    def mean(x, keep=slice(None)):
        return np.average(x[keep], axis=0, weights=frames[keep])

    out = dict(blocks=len(rows), clips=len(clips), frames=int(frames.sum()), slope=slope)
    out |= dict(background=float(other.mean()), cpu_key=key, cpu_blocks=int(timed.sum()))
    adj, raw, ms, bg = mean(level), mean(watts), mean(cpu, timed), mean(other)
    out["configs"] = {}
    for j, k in enumerate(names):
        v = dict(raw_w=raw[j], added_w=adj[j] - adj[0], cpu_ms=ms[j], background=bg[j])
        if j:
            lat = np.concatenate([r["runs"][k]["latency_ms"] for r in rows])
            v["step_ms"] = np.mean(np.concatenate([r["runs"][k]["step_ms"] for r in rows]))
            v["p95_ms"], v["late"] = np.percentile(lat, 95), 100 * np.mean(lat > 1000 / 30)
        out["configs"][k] = {a: float(b) for a, b in v.items()}

    clip = np.array([r["clip"] for r in rows])
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(clips), (draws, len(clips)))

    def paired(x, p, q, keep=None):
        keep = np.ones(len(rows), bool) if keep is None else keep
        d = (x[:, names.index(p)] - x[:, names.index(q)]) * frames
        num = np.array([d[(clip == c) & keep].sum() for c in clips])
        den = np.array([frames[(clip == c) & keep].sum() for c in clips])
        lo, hi = np.percentile(num[picks].sum(1) / den[picks].sum(1), [2.5, 97.5])
        return [float(num.sum() / den.sum()), float(lo), float(hi), int((num < 0).sum())]

    refs = [k for k in REFERENCES if k in methods]
    pairs = [(k, ref) for ref in refs for k in methods if k not in refs[: refs.index(ref) + 1]]
    for title, x, keep in (
        ("added_w", level, None),
        ("raw_w", watts, None),
        ("cpu_ms", cpu, timed),
    ):
        out[title] = {f"{p} - {q}": paired(x, p, q, keep) for p, q in pairs}
    return out


def report(a):
    s = summary(a.out)
    print(f"{s['blocks']} blocks, {s['clips']} clips, {s['frames']} frames per configuration")
    print(
        f"background work: {s['background']:.2f} cores on average, {s['slope']:.2f} W per core; "
        f"CPU time from {s['cpu_key']} in {s['cpu_blocks']} blocks"
    )
    for k, v in s["configs"].items():
        print(f"{k:12s}", {a: round(b, 2) for a, b in v.items()})
    for title in ("added_w", "raw_w", "cpu_ms"):
        print(title)
        for k, (d, lo, hi, n) in s[title].items():
            print(f"  {k:24s} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]  lower on {n}/{s['clips']} clips")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("action", choices=["run", "report"])
    p.add_argument("--out", type=Path, nargs="+", required=True, help="report accepts several")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--seqs", nargs="*")
    p.add_argument("--methods", nargs="+")
    args = p.parse_args()
    if args.action == "run":
        (args.out,) = args.out
        run(args)
    else:
        report(args)
