"""Stage 4 charts + headline: learned trigger vs every-N at equal heavy calls.

python scripts/plot_stage4.py      # reads runs/stage4/summary.csv
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("runs/stage4/summary.csv")
out = Path("docs/stage4")
out.mkdir(parents=True, exist_ok=True)

fams = {
    "hold_last": ("tab:red", "hold-last, every N"),
    "warp_chained": ("tab:green", "warp chained, every N"),
    "conf_chained+refiner": ("tab:purple", "warp chained + refiner, every N"),
    "conf_chained+trigger": ("tab:orange", "warp chained, learned trigger"),
    "conf_chained+refiner+trigger": ("tab:brown", "warp chained + refiner, learned trigger"),
}
heavy = df[df.strategy == "heavy"].iloc[0]
tiny = df[df.strategy == "tiny"].iloc[0]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, col, lab in (
    (axes[0], "mean_iou_davis", "mean IoU vs DAVIS labels"),
    (axes[1], "p10_iou_davis", "10th-percentile IoU vs DAVIS (bad frames)"),
):
    for s, (c, name) in fams.items():
        q = df[df.strategy == s].sort_values("heavy_per_100")
        q = pd.concat([q, df[df.strategy == "heavy"]])
        ax.plot(
            q.heavy_per_100,
            q[col],
            marker="o",
            ms=3,
            color=c,
            label=name,
            ls="--" if "trigger" in s else "-",
        )
    ax.axhline(
        tiny[col], color="tab:blue", lw=1, ls=":", label="small model every frame (0 big calls)"
    )
    ax.set_xscale("log")
    ax.set_xlabel("big-model calls per 100 frames (log)")
    ax.set_ylabel(lab)
    ax.grid(alpha=0.3, which="both")
axes[0].legend(fontsize=7)
fig.suptitle("Stage 4 on 8 held-out DAVIS val clips: refiner and learned keyframe trigger")
fig.tight_layout()
fig.savefig(out / "trigger_refiner.png", dpi=150)

# headline: interpolate every-N chained at each trigger operating point's heavy rate
base = df[df.strategy == "warp_chained"].sort_values("heavy_per_100")
rows = []
for s in ("conf_chained+trigger", "conf_chained+refiner+trigger"):
    for _, r in df[df.strategy == s].sort_values("tau").iterrows():
        x = r.heavy_per_100
        if not base.heavy_per_100.min() <= x <= base.heavy_per_100.max():
            continue
        rows.append(
            {
                "strategy": s,
                "tau": r.tau,
                "heavy_per_100": x,
                "iou": r.mean_iou_davis,
                "every_n_iou": np.interp(x, base.heavy_per_100, base.mean_iou_davis),
                "p10": r.p10_iou_davis,
                "every_n_p10": np.interp(x, base.heavy_per_100, base.p10_iou_davis),
                "ms_per_frame": r.ms_per_frame,
                "every_n_ms": np.interp(x, base.heavy_per_100, base.ms_per_frame),
            }
        )
h = pd.DataFrame(rows)
h["d_iou"] = h.iou - h.every_n_iou
h["d_p10"] = h.p10 - h.every_n_p10
h.to_csv(out / "trigger_headline.csv", index=False)
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(h.to_string(index=False))
print("wrote", out / "trigger_refiner.png")
