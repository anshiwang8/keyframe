"""Figure for docs/compute: accuracy against time, CPU time and added chip power per frame.

$env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/compute_plot.py
"""

import json
from pathlib import Path

import matplotlib

from scripts.energy_ac import summary

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("docs/compute")
SHOW = {
    "n_lean": ("YOLO11n every frame, lean export", "YOLO11n\nevery frame", "#2f7de1", "s"),
    "m_lean": ("YOLO11m every frame, lean export", "YOLO11m\nevery frame", "#d9552b", "s"),
    "kf_accurate": ("Keyframe accurate", "accurate", "#0b8f77", "o"),
    "kf_balanced": ("Keyframe balanced", "Keyframe\nbalanced", "#0b8f77", "o"),
    "kf_fast": ("Keyframe fast", "Keyframe\nfast", "#0b8f77", "o"),
}
AXES = {
    "step_ms": ("Processing time per frame (ms)", (8, 23)),
    "cpu_ms": ("CPU time per frame (ms)", (6, 11)),
    "added_w": ("Added chip power (W)", (3.4, 6.6)),
}


def main():
    rows = map(json.loads, (ROOT / "all36/round1.jsonl").read_text().splitlines())
    iou = {r["label"]: r["val_iou"] for r in rows}
    cost = summary([ROOT / "energy/session1.jsonl", ROOT / "energy/session2.jsonl"])["configs"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (key, (title, limits)) in zip(axes, AXES.items()):
        for name, (label, text, color, marker) in SHOW.items():
            x, y = cost[name][key], iou[label]
            ax.scatter(x, y, s=75, c=color, marker=marker, zorder=3)
            below = name == "m_lean"
            ax.annotate(
                text,
                (x, y),
                xytext=(0, -9) if below else (8, 0),
                textcoords="offset points",
                ha="center" if below else "left",
                va="top" if below else "center",
                fontsize=9,
            )
        small = cost["n_lean"][key]
        ax.axvspan(limits[0], small, color="#0b8f77", alpha=0.07, lw=0)
        ax.axvline(small, color="#2f7de1", lw=1, ls=":")
        ax.set_xlabel(title)
        ax.set_xlim(*limits)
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
