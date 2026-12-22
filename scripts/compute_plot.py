"""Figure and table for docs/compute: accuracy against CPU time and step time per frame.

$env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/compute_plot.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("docs/compute")
SHOW = {
    "YOLO11n every frame, lean export": ("YOLO11n\nevery frame", "#2f7de1", "s"),
    "YOLO11m every frame, lean export": ("YOLO11m\nevery frame", "#d9552b", "s"),
    "Keyframe accurate": ("Keyframe\naccurate", "#0b8f77", "o"),
    "Keyframe balanced": ("Keyframe\nbalanced", "#0b8f77", "o"),
    "Keyframe fast": ("Keyframe\nfast", "#0b8f77", "o"),
}


def load(root=ROOT / "all36"):
    out = {}
    for n in (1, 2):
        for row in map(json.loads, (root / f"round{n}.jsonl").read_text().splitlines()):
            out.setdefault(row["label"], []).append(row)
    return out


def summary(rows):
    lat = np.concatenate([c["trace"]["latency_ms"] for r in rows for c in r["clips"].values()])
    return dict(
        val=np.mean([r["val_iou"] for r in rows]),
        every=np.mean([r["iou_davis"] for r in rows]),
        calls=rows[0]["detector_calls"],
        step=np.mean([r["step_ms_mean"] for r in rows]),
        cpu=np.mean([r["cpu_cores_busy"] * r["ms_per_frame"] for r in rows]),
        p95=np.percentile(lat, 95),
        late=100 * np.mean(lat > 1000 / 30),
    )


def main():
    data = {k: summary(v) for k, v in load().items()}
    for k, v in data.items():
        print(f"{k:36s}", {a: round(float(b), 4) for a, b in v.items()})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, key, title in zip(
        axes, ("cpu", "step"), ("CPU time per frame (ms)", "Processing time per frame (ms)")
    ):
        for label, (name, color, marker) in SHOW.items():
            v = data[label]
            ax.scatter(v[key], v["val"], s=85, c=color, marker=marker, zorder=3)
            below = label.startswith("YOLO11m")
            ax.annotate(
                name,
                (v[key], v["val"]),
                xytext=(0, -9) if below else (9, 0),
                textcoords="offset points",
                ha="center" if below else "left",
                va="top" if below else "center",
                fontsize=9,
            )
        n = data["YOLO11n every frame, lean export"]
        ax.axvspan(0, n[key], ymin=0, color="#0b8f77", alpha=0.07, lw=0)
        ax.axvline(n[key], color="#2f7de1", lw=1, ls=":")
        ax.set_xlabel(title)
        ax.set_xlim(8 if key == "cpu" else 11, 16.5 if key == "cpu" else 26)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mask IoU, 8 validation clips")
    axes[0].set_ylim(0.72, 0.83)
    fig.suptitle(
        "Shaded: less than YOLO11n on every frame. Up and to the left is better.", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(ROOT / "tradeoff.png", dpi=130)


if __name__ == "__main__":
    main()
