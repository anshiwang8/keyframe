"""IoU vs compute, one line per strategy family.

python scripts/plot_pareto.py runs/vtest
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--metric", default="mean_iou_nonempty")
a = p.parse_args()
run = Path(a.run_dir)
df = pd.read_csv(run / "summary.csv")

fig, ax = plt.subplots(figsize=(7, 4.5))
for name, g in df.groupby("strategy"):
    g = g.sort_values("compute_ms_per_s")
    if len(g) > 1:
        ax.plot(g.compute_ms_per_s, g[a.metric], marker="o", ms=4, label=name)
        for _, r in g.iterrows():
            if "N" in r and pd.notna(r.N) and int(r.N) in (1, 2, 4, 8, 16):
                ax.annotate(
                    f"N={int(r.N)}",
                    (r.compute_ms_per_s, r[a.metric]),
                    fontsize=8,
                    xytext=(4, -10),
                    textcoords="offset points",
                )
    else:
        ax.scatter(g.compute_ms_per_s, g[a.metric], s=50, zorder=3, label=name)
ax.axvline(1000, color="grey", ls="--", lw=1)
ax.text(1000, ax.get_ylim()[0], " 1 core real time", color="grey", fontsize=8, va="bottom")
ax.set_xscale("log")
ax.set_xlabel("compute (model-ms per second of video, log)")
ax.set_ylabel(f"IoU vs heavy pseudo-GT ({a.metric})")
ax.set_title(f"Accuracy vs compute: {run.name}")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(run / "pareto.png", dpi=150)
print("wrote", run / "pareto.png")
