"""Prepare and run a matched, paced NPU comparison on the retained DAVIS val clips.

Prepare with the scheduling environment, run in the Windows ML environment.
Neither calibration nor the train28 fit uses validation frames. The separately
marked all-36 model is a deployment check only, not a held-out estimate.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from keyframe_lab.davis import split

TRAIN_MODEL = "adv03_train28.npz"
ALL_MODEL = "models/sched_adv03_agree.npz"
GAP = 16


def clips():
    with open("docs/stage2/sequences.csv", newline="") as f:
        kept = {r["seq"] for r in csv.DictReader(f) if r["kept"] == "True"}
    train, val = [sorted(kept & set(split("data/DAVIS", s))) for s in ("train", "val")]
    if len(train) != 28 or len(val) != 8 or set(train) & set(val):
        raise ValueError("unexpected retained DAVIS split")
    return train, val


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(out):
    import numpy as np
    import sklearn

    from keyframe_lab.schedule import FEATURES, Table, TreeEnsemble, replay
    from scripts.sched_train import state_scores, train_model

    train, val = clips()
    tabs = [Table.load(Path("runs/sched/tables") / f"{s}.npz") for s in train]
    if [t.seq for t in tabs] != train or min(t.G for t in tabs) < GAP - 1:
        raise ValueError("check train table names and spacing")
    cols = list(range(len(FEATURES)))
    method = dict(kind="hgb", target="adv", metric="agree", lam=0.3)
    model, _ = train_model(method, tabs, SimpleNamespace(gmax=GAP, monotone=True), cols)
    train_path = out / TRAIN_MODEL
    TreeEnsemble.from_sklearn(model, FEATURES).save(train_path)
    base, medium, _, nano = json.loads(Path("docs/validation/specs.json").read_text())
    learned = {}
    fits = []
    for path, name in [(train_path, "train28"), (ALL_MODEL, "all36")]:
        tree = TreeEnsemble.load(path)
        if tree.names != FEATURES:
            raise ValueError("wrong trigger feature order")
        scores = [state_scores(tree, t, cols, GAP) for t in tabs]
        if name == "train28":
            for t, s in zip(tabs, scores):
                np.testing.assert_allclose(s, state_scores(model, t, cols, GAP), atol=1e-12, rtol=0)
        finite = np.concatenate([s[np.isfinite(s)] for s in scores])
        # Calls need not be monotonic in tau: changing a decision resets the chain.
        # Evaluate the actual retry-aware count at every candidate, not a score quantile alone.
        grid = np.unique(np.quantile(finite, np.linspace(0, 1, 501)))
        nframes = sum(t.T for t in tabs)
        counts = [
            sum(
                replay(t, GAP, trigger=lambda k, d: s[k, d] > tau).calls
                for t, s in zip(tabs, scores)
            )
            for tau in grid
        ]
        fit = {"model": str(path).replace("\\", "/"), "sha256": digest(path), "frames": nframes}
        intervals = (6, 3) if name == "train28" else (6,)
        for interval in intervals:
            idx = int(np.argmin(np.abs(np.array(counts) * interval - nframes)))
            tau = float(grid[idx])
            fit[f"target_1_{interval}"] = {"tau": tau, "calls": counts[idx]}
            learned[name, interval] = dict(
                base,
                label=f"Learned {name} 1/{interval}",
                trigger="learned",
                trigger_model=fit["model"],
                n=GAP,
                tau=tau,
            )
        fits.append(fit)
        print(fit, flush=True)
    specs = [
        nano,
        learned["train28", 6],
        medium,
        dict(base, n=6, label="Keyframe N=6"),
        base,
        learned["train28", 3],
        learned["all36", 6],
    ]
    plan = dict(train=train, val=val, fits=fits, specs=specs, sklearn=sklearn.__version__)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


def run(out, rounds):
    import psutil

    plan = json.loads((out / "plan.json").read_text())
    if rounds < 1:
        raise ValueError("rounds must be positive")
    if (plan["train"], plan["val"]) != clips():
        raise ValueError("DAVIS split changed")
    for fit in plan["fits"]:
        if digest(fit["model"]) != fit["sha256"]:
            raise ValueError("trigger model changed since calibration")
    for i in range(rounds):
        dest = out / f"round{i + 1}.jsonl"
        rows = [json.loads(r) for r in dest.read_text().splitlines()] if dest.exists() else []
        specs = plan["specs"][::-1] if i % 2 else plan["specs"]
        if len(rows) > len(specs):
            raise ValueError(f"extra rows in {dest}")
        for j, spec in enumerate(specs):
            if j < len(rows):
                r = rows[j]
            else:
                battery = psutil.sensors_battery()
                if battery and not battery.power_plugged:
                    raise RuntimeError("AC power disconnected; stop rather than mix power modes")
                cmd = [
                    sys.executable,
                    "scripts/run_npu_async.py",
                    "data/DAVIS",
                    "--spec",
                    json.dumps(spec),
                    "--details",
                    "--seqs",
                    *plan["val"],
                    "--out",
                    str(dest),
                ]
                log = out / f"r{i + 1}_{j + 1}.log"
                with log.open("w") as f:
                    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
                r = json.loads(dest.read_text().splitlines()[-1])
            if any(r[k] != v for k, v in spec.items()) or sorted(r["clips"]) != plan["val"]:
                raise ValueError(f"mismatched run {dest} row {j + 1}")
            keys = ["providers", "refiner_providers"] if "refiner" in spec else ["providers"]
            for key in keys:
                if r[key][0] != "VitisAIExecutionProvider":
                    raise RuntimeError(f"not the NPU: {r[key]}")
            if not r["frames"] == r["scored_frames"] == r["val_frames"] == 476:
                raise ValueError("incomplete run")
            print(
                i + 1,
                spec["label"],
                r["detector_calls"],
                round(r["val_iou"], 5),
                round(r["step_ms_mean"], 3),
                round(r["cpu_cores_busy"] * r["ms_per_frame"], 3),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "run"))
    p.add_argument("--out", type=Path, default=Path("runs/sched/live"))
    p.add_argument("--rounds", type=int, default=3)
    a = p.parse_args()
    if a.action == "prepare":
        a.out.mkdir(parents=True, exist_ok=True)
        if (a.out / "plan.json").exists():
            p.error("existing plan: use run to resume or choose a fresh --out")
        prepare(a.out)
    else:
        run(a.out, a.rounds)
