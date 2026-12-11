"""Combine the lean sweeps into one table + Pareto chart.

    python scripts/lean_report.py   # reads runs/lean/*, docs/lean/bench_heavy.json, docs/lean/e2e.json

Cost per frame = key_frac x keyframe-model ms (idle micro benchmark, bench_heavy.py)
               + (1 - key_frac) x cheap-path ms (median of the per-frame times measured inside
                 LeanChained during a serial run on an idle machine, run_lean.py --timing).
Accuracy = mean IoU vs DAVIS hand labels over frames where the person GT is non-empty, all
frames of all 36 clips pooled (refiner rows: DAVIS val clips only, compared with the same
clips without the refiner).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

R, D = Path("runs/lean"), Path("docs/lean")
K = ["heavy", "strategy", "N", "flow", "refined", "reset_tau"]


def load(grid):
    pf = pd.read_csv(R / grid / "per_frame.csv.gz")
    pf["flow"] = pf.flow.fillna("")
    for c in ("N", "reset_tau"):
        pf[c] = pf[c].fillna(-1)
    pf["refined"] = pf.refined.fillna(False).astype(bool)
    return pf


def summarise(pf):
    g = pf.groupby(K)
    ne = pf[~pf.gt_empty_davis].groupby(K)
    s = pd.DataFrame(
        {
            "iou_davis": ne.iou_davis.mean(),
            "p10_iou_davis": ne.iou_davis.quantile(0.1),
            "iou_vs_x": g.iou.mean(),
            "key_frac": g.keyframe.mean(),
            "frames": g.size(),
            "clips": g.seq.nunique(),
        }
    )
    return s.reset_index()


def cheap_ms_table():
    """flow config (+refined) -> median cheap-path ms per non-key frame, from timing runs."""
    out = {}
    for grid in ("flow_timing", "refine_timing"):
        if (R / grid).exists():
            pf = load(grid)
            m = pf[~pf.keyframe.astype(bool)].groupby(["flow", "refined"]).cheap_ms.median()
            out.update(m.to_dict())
    return out


NICE = {
    "yolo11x-seg": "x FP32",
    "yolo11x-seg_384x640_int8@cpu": "x INT8",
    "yolo11l-seg": "l FP32",
    "yolo11l-seg_384x640_int8@cpu": "l INT8",
    "yolo11m-seg": "m FP32",
    "yolo11m-seg_384x640_int8@cpu": "m INT8",
    "yolo11m-seg@384": "m FP32 @384",
}
BEST = ("yolo11m-seg_384x640_int8@cpu", 3)
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac"]  # reference categorical order


def plot(t, heavy_ms):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#999999",
            "axes.labelcolor": "#191919",
            "xtick.color": "#666666",
            "ytick.color": "#666666",
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.6, 1]})
    flow = "ultrafast@1+roi"
    h = t[
        t.grid.isin(["flow", "heavy", "heavy_extra"])
        & ~t.refined
        & ((t.flow == flow) | (t.strategy == "heavy"))
    ]
    for i, name in enumerate(
        [
            "yolo11x-seg",
            "yolo11x-seg_384x640_int8@cpu",
            "yolo11l-seg_384x640_int8@cpu",
            "yolo11m-seg_384x640_int8@cpu",
            "yolo11m-seg@384",
        ]
    ):
        d = h[(h.heavy == name)].sort_values("ms_per_frame")
        ax.plot(
            d.ms_per_frame,
            d.iou_davis,
            "-o",
            color=COLORS[i],
            lw=2,
            ms=5,
            label=NICE[name] + " + ultrafast ROI flow",
            mec="white",
            mew=1,
        )
    old = t[(t.grid == "flow") & (t.flow == "medium@1") & (t.heavy == "yolo11x-seg")].sort_values(
        "ms_per_frame"
    )
    ax.plot(
        old.ms_per_frame,
        old.iou_davis,
        "--s",
        color="#999999",
        lw=1.5,
        ms=5,
        label="before: x FP32 + DIS medium full frame",
    )
    tiny = t[t.strategy == "tiny"].iloc[0]
    ax.plot(
        tiny.ms_per_frame,
        tiny.iou_davis,
        "x",
        color="#191919",
        ms=9,
        mew=2,
        label="small model every frame (reference only)",
    )
    best = h[(h.heavy == BEST[0]) & (h.N == BEST[1])].iloc[0]
    ax.annotate(
        f"chosen: m INT8, N={BEST[1]}\n{best.iou_davis:.3f} IoU, {best.ms_per_frame:.0f} ms/frame",
        (best.ms_per_frame, best.iou_davis),
        xytext=(14, 0.785),
        arrowprops=dict(arrowstyle="-", color="#666666"),
        color="#191919",
    )
    ax.axvline(1000 / 30, color="#cccccc", lw=1, zorder=0)
    ax.text(1000 / 30 * 1.03, 0.585, "30 fps budget", color="#666666", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("compute per frame, ms (4-core CPU, log scale)")
    ax.set_ylabel("mean IoU vs DAVIS hand labels")
    ax.set_title(
        "Keyframe model x spacing N (each dot is one N; left = larger N)", loc="left", fontsize=11
    )
    ax.grid(True, color="#eeeeee", lw=0.8)
    ax.set_ylim(0.58, 0.82)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    f = t[(t.grid == "flow") & (t.strategy == "lean_chained") & (t.N == 8)].copy()
    f["roi"] = f.flow.str.endswith("+roi")
    for roi, c, lab in ((False, "#999999", "full frame"), (True, "#257de0", "ROI only")):
        d = f[f.roi == roi]
        bx.scatter(
            d.cheap_ms, d.iou_davis, s=40, color=c, label=lab, edgecolor="white", lw=1, zorder=3
        )
        for _, r in d.iterrows():
            if r.flow.split("+")[0] in ("medium@1", "ultrafast@1") or (
                roi and r.flow.startswith("ultrafast@0.25")
            ):
                bx.annotate(
                    r.flow.split("+")[0],
                    (r.cheap_ms, r.iou_davis),
                    xytext=(5, -3),
                    textcoords="offset points",
                    fontsize=8,
                    color="#666666",
                )
    bx.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    bx.xaxis.set_major_locator(FixedLocator([1.5, 2, 3, 5, 10, 20]))
    bx.xaxis.set_minor_locator(NullLocator())
    bx.xaxis.set_major_formatter(ScalarFormatter())
    bx.set_xlabel("cheap-path ms per in-between frame (flow + warp)")
    bx.set_ylabel("mean IoU vs DAVIS, N=8, x FP32 keyframes")
    bx.set_title("DIS preset @ scale, full frame vs ROI", loc="left", fontsize=11)
    bx.grid(True, color="#eeeeee", lw=0.8)
    bx.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(D / "pareto.png", dpi=150)
    print("wrote", D / "pareto.png")


def main():
    heavy_ms = json.loads((D / "bench_heavy.json").read_text())["ms"]
    cheap = cheap_ms_table()
    parts = []
    for grid in ("flow", "heavy", "heavy_extra", "reset", "refine"):
        if (R / grid).exists():
            s = summarise(load(grid))
            s["grid"] = grid
            parts.append(s)
    t = pd.concat(parts, ignore_index=True)
    t["keyframe_ms"] = t.heavy.map(heavy_ms)
    t["cheap_ms"] = [
        0.0 if s in ("heavy", "hold_last", "tiny") else cheap.get((f, r), np.nan)
        for s, f, r in zip(t.strategy, t.flow, t.refined)
    ]
    t.loc[t.strategy == "hold_last", "cheap_ms"] = 0.0
    t["ms_per_frame"] = np.where(
        t.strategy == "tiny",
        heavy_ms.get("yolo11n-seg"),
        t.key_frac * t.keyframe_ms + (1 - t.key_frac) * t.cheap_ms,
    )
    if (D / "e2e.json").exists():
        e = pd.DataFrame(json.loads((D / "e2e.json").read_text())["results"])
        t.attrs["e2e"] = e
    t = t.drop_duplicates(subset=K + ["clips"])
    t = t.sort_values(["grid", "heavy", "flow", "refined", "reset_tau", "N"])
    t.to_csv(D / "summary.csv", index=False, float_format="%.4f")
    plot(t, heavy_ms)
    with pd.option_context(
        "display.width", 220, "display.max_rows", 400, "display.float_format", "{:.3f}".format
    ):
        print(t.sort_values("ms_per_frame").to_string(index=False))


if __name__ == "__main__":
    main()
