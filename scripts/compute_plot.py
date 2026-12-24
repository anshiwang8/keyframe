"""Figures for docs/compute and docs/unseen: accuracy against time, CPU time and added chip power.

$env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/compute_plot.py
"""

import json
from pathlib import Path

import matplotlib

from scripts.energy_ac import summary
from scripts.unseen_study import pooled

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COMPUTE, UNSEEN = Path("docs/compute"), Path("docs/unseen")
SMALL, LARGE, OLD, NEW = "#2f7de1", "#d9552b", "#0b8f77", "#7a3fc4"
RIGHT, BELOW, ABOVE = (8, 0, "left", "center"), (0, -9, "center", "top"), (0, 9, "center", "bottom")
TITLES = {
    "step_ms": "Processing time per frame (ms)",
    "cpu_ms": "CPU time per frame (ms)",
    "added_w": "Added chip power (W)",
}


def figure(points, cost, limits, ylabel, ylim, out):
    """points: {configuration: (accuracy, text, color, marker, where the text goes)}"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, TITLES.items()):
        for name, (y, text, color, marker, (dx, dy, ha, va)) in points.items():
            x = cost[name][key]
            ax.scatter(x, y, s=75, c=color, marker=marker, zorder=3)
            ax.annotate(
                text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=9
            )
        small = cost["n_lean"][key]
        ax.axvspan(limits[key][0], small, color=OLD, alpha=0.07, lw=0)
        ax.axvline(small, color=SMALL, lw=1, ls=":")
        ax.set_xlabel(title)
        ax.set_xlim(*limits[key])
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    axes[0].set_ylim(*ylim)
    fig.suptitle(
        "Shaded: less than YOLO11n on every frame. Up and to the left is better.", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def compute():
    rows = map(json.loads, (COMPUTE / "all36/round1.jsonl").read_text().splitlines())
    iou = {r["label"]: r["val_iou"] for r in rows}
    points = {
        "n_lean": (
            iou["YOLO11n every frame, lean export"],
            "YOLO11n\nevery frame",
            SMALL,
            "s",
            RIGHT,
        ),
        "m_lean": (
            iou["YOLO11m every frame, lean export"],
            "YOLO11m\nevery frame",
            LARGE,
            "s",
            BELOW,
        ),
        "kf_accurate": (iou["Keyframe accurate"], "accurate", OLD, "o", RIGHT),
        "kf_balanced": (iou["Keyframe balanced"], "Keyframe\nbalanced", OLD, "o", RIGHT),
        "kf_fast": (iou["Keyframe fast"], "Keyframe\nfast", OLD, "o", RIGHT),
    }
    cost = summary([COMPUTE / "energy/session1.jsonl", COMPUTE / "energy/session2.jsonl"])
    limits = dict(step_ms=(8, 23), cpu_ms=(6, 11), added_w=(3.4, 6.6))
    label = "Mask IoU, 8 validation clips"
    figure(points, cost["configs"], limits, label, (0.72, 0.83), COMPUTE / "tradeoff.png")


def unseen():
    rows = [json.loads(x) for x in (UNSEEN / "test.jsonl").read_text().splitlines()]

    def iou(name):
        p = pooled(rows, name)
        return p[:, 0].sum() / p[:, 1].sum()

    points = {
        "n_lean": (iou("YOLO11n every frame"), "YOLO11n\nevery frame", SMALL, "s", RIGHT),
        "m_lean": (iou("YOLO11m every frame"), "YOLO11m\nevery frame", LARGE, "s", BELOW),
        "kf_balanced": (iou("Balanced"), "balanced", OLD, "o", RIGHT),
        "kf_fast": (iou("Fast"), "fast", OLD, "o", RIGHT),
        "kf2": (iou("Keyframe 2"), "Keyframe 2", NEW, "o", ABOVE),
        "kf2_fast": (iou("Keyframe 2 fast"), "2 fast", NEW, "o", BELOW),
        "kf2_live": (iou("Keyframe 2 live"), "2 live", NEW, "o", RIGHT),
    }
    cost = summary([UNSEEN / "energy1.jsonl", UNSEEN / "energy2.jsonl"])["configs"]
    limits = {}
    for key in TITLES:
        x = [cost[k][key] for k in points]
        room = max(x) - min(x)
        limits[key] = min(x) - 0.15 * room, max(x) + 0.2 * room
    label = "Mask IoU, 81 new clips"
    figure(points, cost, limits, label, (0.755, 0.84), UNSEEN / "tradeoff.png")


if __name__ == "__main__":
    compute()
    unseen()
