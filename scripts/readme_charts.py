"""README charts, light and dark variants, drawn only from the committed result files.

    python scripts/readme_charts.py      # writes docs/assets/{laptop,per_clip}_{light,dark}.png

Sources: docs/energy/energy.json (accuracy, CPU cores and energy of the 5 battery configs, via
scripts/energy_table.py's aggregation), docs/nano/energy.json (YOLO11n INT8 on the NPU, an earlier
battery session with a different idle baseline: marked ** and hatched) and docs/npu/per_clip.csv
(scripts/per_clip.py).
"""

import csv
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets"
# Categorical slots 1-4 per mode (validated with the dataviz palette checker against GitHub's
# light #ffffff and dark #0d1117 backgrounds). Same identities as the README videos:
# blue = small model on CPU, orange = NPU every frame, aqua = NPU keyframing, yellow = CPU keyframing.
THEMES = {
    "light": dict(
        bg="#ffffff",
        text="#191919",
        text2="#666666",
        grid="#e6e6e6",
        series=["#257de0", "#f47230", "#00b894", "#f2a600"],
    ),
    "dark": dict(
        bg="#0d1117",
        text="#efefef",
        text2="#9c9c9c",
        grid="#30363d",
        series=["#338ced", "#e76624", "#00a888", "#d28e05"],
    ),
}
# energy.json label -> (README label, series slot)
CONFIGS = [
    ("Small (YOLO11n-seg) every frame, CPU, live 30 fps", "YOLO11n every frame, CPU (live)", 0),
    ("NPU m INT8 288x512 every frame, live 30 fps", "YOLO11m every frame, NPU (live)", 1),
    (
        "NPU m INT8 288x512 every 2nd frame + warp, live 30 fps",
        "YOLO11m every 2nd + flow, NPU (live)",
        2,
    ),
    (
        "NPU m INT8 384x640 N=3, offline (async look-ahead)",
        "YOLO11m every 3rd + flow, NPU (recorded)",
        2,
    ),
    (
        "CPU keyframe pipeline (week 5): m INT8 384x640 N=3, offline",
        "YOLO11m every 3rd + flow, CPU (recorded)",
        3,
    ),
]
# docs/nano/energy.json label -> (README label, series slot). Old measurement: other session, idle 14.6 W.
NANO = [
    (
        "n INT8 NPU 384x640 every frame, live 30 fps",
        "YOLO11n INT8 384x640 every frame, NPU (live)**",
        0,
    ),
    (
        "n INT8 NPU 288x512 every frame, live 30 fps",
        "YOLO11n INT8 288x512 every frame, NPU (live)**",
        0,
    ),
]


def energy_rows(src="docs/energy/energy.json"):
    """Aggregate energy.json exactly as energy_table.py does, by parsing its markdown table."""
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts/energy_table.py"), str(ROOT / src)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = {}
    for line in out.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 10 and cells[1].isdigit():
            rows[cells[0]] = dict(
                iou=float(cells[3]), mj=float(cells[5].split("±")[0]), cores=float(cells[9])
            )
    return rows


def style(ax, th):
    ax.set_facecolor(th["bg"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])
    ax.tick_params(colors=th["text2"], length=0, labelsize=9)
    ax.xaxis.grid(True, color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def laptop(th, path):
    data = energy_rows()
    nano = energy_rows("docs/nano/energy.json")
    rows = [(lab, slot, data[key]) for key, lab, slot in CONFIGS]
    rows[1:1] = [
        (lab, slot, nano[key]) for key, lab, slot in NANO
    ]  # next to the small model on the CPU
    old = [lab.endswith("**") for lab, _, _ in rows]
    panels = [
        ("IoU vs DAVIS labels (higher is better)", "iou", "{:.3f}", (0.72, 0.78)),
        ("CPU cores busy (lower is better)", "cores", "{:.1f}", (0, 9.5)),
        (
            "Energy per frame, mJ, whole laptop on battery (lower is better)",
            "mj",
            "{:.0f}",
            (0, 1150),
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True, gridspec_kw=dict(wspace=0.08))
    fig.patch.set_facecolor(th["bg"])
    y = list(range(len(rows)))[::-1]
    for ax, (title, key, fmt, lim) in zip(axes, panels):
        style(ax, th)
        vals = [r[2][key] for r in rows]
        colors = [th["series"][r[1]] for r in rows]
        if key == "iou":  # dots, not bars: the axis doesn't start at 0, so bar length would mislead
            ax.hlines(y, lim[0], vals, color=th["grid"], linewidth=1)
            ax.scatter(vals, y, s=90, color=colors, edgecolor=th["bg"], linewidth=2, zorder=3)
        else:
            bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor=th["bg"], linewidth=2)
            for b, o in zip(bars, old):
                if o:  # old measurement: hatched
                    b.set_hatch("////")
        for yi, v, o in zip(y, vals, old):
            label = fmt.format(v) + ("**" if o and key != "iou" else "")
            ax.text(
                v + (lim[1] - lim[0]) * (0.03 if key == "iou" else 0.012),
                yi,
                label,
                va="center",
                fontsize=9,
                color=th["text"],
            )
        ax.set_xlim(*lim)
        ax.set_title(title, loc="left", fontsize=9.5, color=th["text"], pad=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=9.5, color=th["text"])
    fig.text(
        0.0,
        -0.06,
        "Ryzen AI 7 350 laptop, 36 DAVIS clips (2,410 frames), on battery, mean of 3 runs; "
        "energy is above a 2-minute idle baseline. Source: docs/energy/energy.json.\n"
        "**Old measurement (hatched): YOLO11n on the NPU, from an earlier battery session with a different idle baseline "
        "(docs/nano/energy.json); not directly comparable. In that session YOLO11m every frame on the NPU measured 479 mJ, vs 326 here.",
        fontsize=8,
        color=th["text2"],
    )
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=th["bg"])
    plt.close(fig)


def per_clip(th, path):
    rows = list(csv.DictReader(open(ROOT / "docs/npu/per_clip.csv")))
    rows.sort(key=lambda r: float(r["npu288_minus_small"]))
    d = [float(r["npu288_minus_small"]) for r in rows]
    fig, ax = plt.subplots(figsize=(13, 3.6))
    fig.patch.set_facecolor(th["bg"])
    style(ax, th)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=th["grid"], linewidth=0.8)
    x = range(len(rows))
    ax.bar(
        x,
        d,
        width=0.75,
        color=[th["series"][1] if v > 0 else th["series"][0] for v in d],
        edgecolor=th["bg"],
        linewidth=1,
    )
    ax.axhline(0, color=th["text2"], linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [r["seq"] for r in rows], rotation=60, ha="right", fontsize=8, color=th["text"]
    )
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylabel("IoU difference", color=th["text2"], fontsize=9)
    ahead, behind = sum(v > 0 for v in d), sum(v < 0 for v in d)
    ax.set_title(
        f"Per clip: YOLO11m on the NPU (288x512) minus YOLO11n on the CPU, both every frame. "
        f"NPU ahead on {ahead} clips, behind on {behind}.",
        loc="left",
        fontsize=9.5,
        color=th["text"],
        pad=8,
    )
    ax.text(
        0.5, 0.25, "above 0: NPU model better", ha="left", va="center", fontsize=9, color=th["text"]
    )
    ax.text(
        1.5,
        -0.09,
        "below 0: small model better",
        ha="left",
        va="center",
        fontsize=9,
        color=th["text"],
    )
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=th["bg"])
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, th in THEMES.items():
        laptop(th, OUT / f"laptop_{mode}.png")
        per_clip(th, OUT / f"per_clip_{mode}.png")
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
