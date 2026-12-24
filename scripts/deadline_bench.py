"""Run matched 30 fps AC comparisons, one config per process. Resumable by round."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from scripts.sched_live_check import clips

# Chosen on the tuning footage of docs/unseen.
KEYFRAME2 = dict(every=3, looks=2, zoom=True, scan=2)


def configs():
    base = json.loads(Path("docs/validation/specs.json").read_text())[0]
    out = {"fixed": base}

    def trained(run, name, rate, variant):
        root = Path("runs/deadline") / run
        data = json.loads((root / "training.json").read_text())
        assert data["train"] == clips()[0]
        (row,) = [
            r
            for r in data["candidates"]
            if (r["kind"], r["rate"], r["variant"]) == (name, rate, variant)
        ]
        return dict(
            base,
            mode="refresh",
            n=data["gap"],
            variant=variant,
            trigger_model=(root / f"{name}.npz").as_posix(),
            tau=row["fit"]["tau"],
        )

    low = trained("v1", "iou", 0.25, "guarded")
    high = trained("v2", "delayed", 0.33, "anticipate")
    out["compact"] = dict(low, label="Compact sync")
    out["defer"] = dict(low, label="Compact deferred", deferred=True, refiner_device="cpu")
    out["fixed_late"] = dict(
        base, mode="refresh", label="Fixed N=3 deferred", deferred=True, refiner_device="cpu"
    )
    out["early"] = dict(high, label="Anticipate sync")
    out["late"] = dict(high, label="Anticipate deferred", deferred=True, refiner_device="cpu")
    out["hybrid"] = dict(out["late"], label="Hybrid", urgent=25)
    out["rescue"] = dict(out["hybrid"], label="Hybrid + motion rescue", rescue=True)
    out["shared"] = dict(out["hybrid"], label="Hybrid shared NPU", refiner_device="npu")
    # Iteration 2: the CPU refiner slowed the worker's detector more than sharing the NPU.
    npu = dict(refiner_device="npu")
    out["fixed_late_npu"] = dict(out["fixed_late"], label="Fixed N=3 deferred, NPU refiner", **npu)
    out["defer_npu"] = dict(out["defer"], label="Compact deferred, NPU refiner", **npu)
    out["late_npu"] = dict(out["late"], label="Anticipate deferred, NPU refiner", **npu)
    out["late_rescue"] = dict(out["late_npu"], label="Anticipate deferred + rescue", rescue=True)
    # Iteration 3: the worker's call took 38-42 ms (p90 ~52), so the adopting frame waited.
    # Wait at most 15 ms, else serve the old chain and adopt one frame later.
    bounded = dict(adopt_ms=15)
    out["fixed_adopt"] = dict(out["fixed_late_npu"], label="Fixed N=3, bounded wait", **bounded)
    out["compact_adopt"] = dict(out["defer_npu"], label="Compact, bounded wait", **bounded)
    out["late_adopt"] = dict(out["late_npu"], label="Anticipate, bounded wait", **bounded)
    out["rescue_adopt"] = dict(
        out["late_rescue"], label="Anticipate + rescue, bounded wait", **bounded
    )
    # Same guards, gap, worker, refiner and wait budget as Compact. Only the
    # training target, DP price and resulting score threshold differ.
    if Path("runs/deadline/lean25/training.json").is_file():
        lean = trained("lean25", "delayed", 0.25, "guarded")
        out["lean"] = dict(lean, label="Delay-aware Compact sync")
        out["lean_late"] = dict(lean, label="Delay-aware Compact deferred", deferred=True)
        out["lean_adopt"] = dict(
            out["lean_late"], label="Delay-aware Compact, bounded wait", **bounded
        )
    # Iteration 4 (Best performance power mode, NPU call ~23 ms): synchronous keyframes now fit
    # the frame budget except where the exact edge snap of a large person costs 8-11 ms. The
    # fast guided filter (1/2 resolution) changed offline IoU by at most 0.0006.
    fast = dict(snap_scale=2)
    out["fixed_fast"] = dict(base, label="Keyframe, fast snap", **fast)
    out["early_fast"] = dict(out["early"], label="Anticipate sync, fast snap", **fast)
    out["early_rescue"] = dict(
        out["early_fast"], label="Anticipate sync, fast snap + rescue", rescue=True
    )
    out["compact_fast"] = dict(
        out["compact_adopt"], label="Compact, bounded wait, fast snap", **fast
    )
    # Guard for a slow NPU (battery or Balanced mode measured ~35 ms per call): defer a call
    # only while recent detector-plus-snap times say a synchronous keyframe would not fit.
    auto = dict(deferred=True, adopt_ms=15, defer_above_ms=28)
    out["auto"] = dict(out["early_rescue"], label="Auto: Anticipate + fast snap + rescue", **auto)
    # Slow-NPU emulation: each detector call padded to 35 ms (latency only, not CPU speed).
    pad = dict(pad_detector_ms=35)
    out["slow_fixed"] = dict(base, label="Keyframe, NPU padded to 35 ms", **pad)
    out["slow_early_rescue"] = dict(
        out["early_rescue"], label="Anticipate sync + fast snap + rescue, NPU 35 ms", **pad
    )
    out["slow_auto"] = dict(out["auto"], label="Auto, NPU padded to 35 ms", **pad)
    out["slow_compact"] = dict(out["compact_fast"], label="Compact bounded, NPU 35 ms", **pad)
    # References in the same session: the big and the small model on every frame.
    reference = json.loads(Path("docs/validation/specs.json").read_text())
    out["yolo11m"], out["yolo11n"] = reference[1], reference[3]
    # Compute study (docs/compute): the same networks exported with less CPU work per call, one
    # CPU thread everywhere, for the references as well as for Keyframe.
    one = dict(cv_threads=1, ort_threads=1)
    big = dict(one, heavy="weights/yolo11m-seg_288x512_int8_npu_lean.onnx")
    small = dict(one, heavy="weights/yolo11n-seg_384x640_int8_npu_lean.onnx")
    key = dict(big, refiner_threads=1)
    cheap = dict(snap_scale=4, margin=[0.08, 8])
    out["m_lean"] = dict(reference[1], label="YOLO11m every frame, lean export", **big)
    out["n_lean"] = dict(reference[3], label="YOLO11n every frame, lean export", **small)
    out["kf_accurate"] = dict(out["early_rescue"], label="Keyframe accurate", **key)
    out["kf_balanced"] = dict(base, label="Keyframe balanced", **key, **cheap)
    out["kf_fast"] = dict(base, label="Keyframe fast", **key, **cheap, half_above=80_000) | dict(
        n=4
    )
    # keyframe_lab/keyframe2.py (docs/unseen): the same detector and rhythm, a new step between
    # the calls. `kf2_live` runs the detector in the background.
    new = dict(big, mode="keyframe2", device="npu", pace_fps=30, edges="models/edge_net_int8.onnx")
    out["kf2"] = dict(new, label="Keyframe 2", settings=dict(KEYFRAME2))
    out["kf2_fast"] = dict(new, label="Keyframe 2 fast", settings=dict(KEYFRAME2, every=4))
    out["kf2_live"] = dict(new, label="Keyframe 2 live", settings=dict(KEYFRAME2, background=True))
    return out


def busy():
    import psutil

    t = psutil.cpu_times()
    return t.user + t.system


LIMIT = 1.0  # CPU cores other processes may use before, and during, a timed run


def wait_until_idle(patience_min=10.0):
    """Refuse to time anything while other work uses more than LIMIT cores. Polls every
    30 s, so a long patience costs nothing while the laptop is in use."""
    deadline = time.monotonic() + 60 * patience_min
    last = None
    while True:
        b0, t0 = busy(), time.perf_counter()
        time.sleep(3)
        cores = (busy() - b0) / (time.perf_counter() - t0)
        if cores <= LIMIT:
            return
        if time.monotonic() > deadline:
            raise RuntimeError("the machine is not idle; stop other jobs first")
        if last is None or time.monotonic() - last > 600:
            print(f"  waiting for an idle machine: {cores:.2f} cores busy", flush=True)
            last = time.monotonic()
        time.sleep(27)


def discard(dest, out, rnd, run, other):
    """Move the record just appended to `dest` into discarded.jsonl: timed while other work
    used more than LIMIT cores, so it is kept for the record but never reported."""
    lines = dest.read_text().splitlines()
    with (out / "discarded.jsonl").open("a") as f:
        f.write(
            json.dumps(dict(round=rnd, run=run, other_cores=other, record=json.loads(lines[-1])))
            + "\n"
        )
    dest.write_text("".join(line + "\n" for line in lines[:-1]))
    print(f"  discarded round {rnd} run {run}: other processes used {other:.2f} cores", flush=True)


def run_watched(cmd, log):
    """Run one benchmark process. Returns its exit code and the mean CPU cores used by
    everything else meanwhile, so that a contaminated timing run is visible afterwards."""
    import psutil

    b0, t0, own = busy(), time.perf_counter(), {}
    child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while child.poll() is None:
        try:  # the venv launcher starts the real interpreter as a child
            root = psutil.Process(child.pid)
            for q in own or [root, *root.children(recursive=True)]:
                t = q.cpu_times()
                own[q] = t.user + t.system
        except psutil.Error:
            pass
        if len(own) < 2:
            own = {}
        time.sleep(1)
    return child.returncode, (busy() - b0 - sum(own.values())) / (time.perf_counter() - t0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--all", action="store_true", help="all 36 rather than val8")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--patience", type=float, default=10, help="minutes to wait for an idle machine per run"
    )
    parser.add_argument(
        "--when-free",
        action="store_true",
        help="return 75 before a new run if the Windows desktop, GPU, CPU or AC check fails",
    )
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    train, val = clips()
    seqs = sorted(train + val) if a.all else val
    if a.rounds < 1 or len(set(a.methods)) != len(a.methods):
        parser.error("use distinct methods and positive rounds")
    available = configs()
    missing = set(a.methods) - available.keys()
    if missing:
        parser.error(
            f"unavailable methods: {sorted(missing)}. For lean methods run "
            "scripts/deadline_train.py --lean --out runs/deadline/lean25 first."
        )
    specs = [available[name] for name in a.methods]
    models = {s["trigger_model"] for s in specs if s.get("trigger_model")}
    study = dict(
        seqs=seqs,
        specs=specs,
        sha256={m: hashlib.sha256(Path(m).read_bytes()).hexdigest() for m in sorted(models)},
    )
    plan = a.out / "plan.json"
    if plan.exists() and json.loads(plan.read_text()) != study:
        parser.error("existing plan differs; use a fresh output directory")
    if not plan.exists():
        plan.write_text(json.dumps(study, indent=2) + "\n")
    for i in range(a.rounds):
        dest = a.out / f"round{i + 1}.jsonl"
        rows = list(map(json.loads, dest.read_text().splitlines())) if dest.exists() else []
        if len(rows) > len(specs):
            raise ValueError("extra records")
        for j, spec in enumerate(specs[::-1] if i % 2 else specs):
            if j >= len(rows):
                import psutil  # only the Windows ML env runs benchmarks

                battery = psutil.sensors_battery()
                if battery and not battery.power_plugged and not a.when_free:
                    raise RuntimeError("disconnected from AC")
                cmd = [
                    sys.executable,
                    "scripts/run_npu_async.py",
                    "data/DAVIS",
                    "--spec",
                    json.dumps(spec),
                    "--details",
                    "--trace",
                    "--seqs",
                    *seqs,
                    "--out",
                    str(dest),
                ]
                log = a.out / f"r{i + 1}_{j + 1}.log"
                for _attempt in range(5):
                    if a.when_free:
                        from scripts.deadline_idle import check

                        ready, reason = check()
                        if not ready:
                            print(f"Paused before round {i + 1}, run {j + 1}: {reason}", flush=True)
                            raise SystemExit(75)
                    else:
                        wait_until_idle(a.patience)
                    with log.open("w") as f:
                        rc, other = run_watched(cmd, f)
                    with (a.out / "load.jsonl").open("a") as f:
                        f.write(json.dumps(dict(round=i + 1, run=j + 1, other_cores=other)) + "\n")
                    print(f"  other processes used {other:.2f} cores", flush=True)
                    if rc:
                        raise RuntimeError(log.read_text(errors="replace")[-1200:])
                    if other <= LIMIT:
                        break
                    discard(dest, a.out, i + 1, j + 1, other)
                else:
                    raise RuntimeError("five contaminated attempts in a row")
                rows.append(json.loads(dest.read_text().splitlines()[-1]))
            r = rows[j]
            assert all(r[k] == v for k, v in spec.items()) and sorted(r["clips"]) == seqs
            assert r["frames"] == r["scored_frames"] == (2410 if a.all else 476)
            assert r["val_frames"] == 476
            assert r["providers"][0] == "VitisAIExecutionProvider"
            if spec.get("refiner"):
                expected = "CPU" if spec["refiner_device"] == "cpu" else "VitisAI"
                assert r["refiner_providers"][0] == expected + "ExecutionProvider"
            print(
                i + 1,
                r["label"],
                r["detector_calls"],
                "val",
                round(r["val_iou"], 5),
                "p10",
                round(r["val_p10"], 4),
                "late%",
                round(100 * r["frac_over_frame_interval"], 2),
                "p95ms",
                round(r["latency_ms_p95"], 2),
                "CPUms",
                round(r["cpu_cores_busy"] * r["ms_per_frame"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
