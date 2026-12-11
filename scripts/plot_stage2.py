"""Stage 2 Pareto chart: IoU vs compute per frame, N = 1..16, both references.

python scripts/plot_stage2.py runs/davis --out docs/stage2/pareto.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--out", default="docs/stage2/pareto.png")
p.add_argument("--fps", type=float, default=24.0, help="video rate the compute is normalised to")
a = p.parse_args()
df = pd.read_csv(Path(a.run_dir) / "summary.csv")
df["flow"] = df["flow"].fillna("")
df["ms_per_frame"] = df.compute_ms_per_s / a.fps
flows = [f for f in df.flow.unique() if f]
main_flow = "medium" if "medium" in flows else flows[0]

style = {
    "hold_last": ("tab:red", "hold-last"),
    "warp_chained": ("tab:green", "warp chained"),
    "warp_straight": ("tab:olive", "warp straight"),
}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
for ax, col, lab in (
    (axes[0], "mean_iou_davis", "IoU vs DAVIS hand labels"),
    (axes[1], "mean_iou", "IoU vs big model (pseudo-GT)"),
):
    for s, (c, name) in style.items():
        for f in [""] if s == "hold_last" else flows:
            q = df[(df.strategy == s) & (df.flow == f)].sort_values("ms_per_frame")
            if s != "hold_last":
                q = pd.concat(
                    [df[(df.strategy == "hold_last") & (df.N == 1)], q]
                )  # N=1 is heavy for every family
                q = q.sort_values("ms_per_frame")
            ls = "-" if f in ("", main_flow) else "--"
            ax.plot(
                q.ms_per_frame,
                q[col],
                ls=ls,
                marker="o",
                ms=3,
                color=c,
                label=name + (f" (DIS {f})" if f else ""),
            )
            for _, r in q.iterrows():
                if f in ("", main_flow) and r.N in (2, 4, 8, 16):
                    ax.annotate(
                        f"N={int(r.N)}",
                        (r.ms_per_frame, r[col]),
                        fontsize=7,
                        xytext=(3, -9),
                        textcoords="offset points",
                        color=c,
                    )
    for s, c, name in (
        ("heavy", "black", "big model every frame"),
        ("tiny", "tab:blue", "small model every frame"),
    ):
        r = df[df.strategy == s].iloc[0]
        ax.scatter(
            r.ms_per_frame,
            r[col],
            s=60,
            color=c,
            zorder=4,
            label=name,
            marker="*" if s == "tiny" else "s",
        )
    ax.axvline(1000 / 30, color="grey", ls="--", lw=1)
    ax.text(
        1000 / 30,
        0.02,
        " 30 fps budget (33 ms)",
        color="grey",
        fontsize=7,
        rotation=90,
        transform=ax.get_xaxis_transform(),
        va="bottom",
    )
    ax.set_xscale("log")
    ax.set_xlabel("compute per frame, ms (log; measured per-call medians x calls)")
    ax.set_ylabel(lab)
    ax.grid(alpha=0.3, which="both")
axes[0].legend(fontsize=7, loc="lower right")
n = len(pd.read_csv(Path(a.run_dir) / "sequences.csv").query("kept"))
fig.suptitle(f"Accuracy vs compute on {n} DAVIS 2017 person clips (CPU)")
fig.tight_layout()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=150)
print("wrote", a.out)
