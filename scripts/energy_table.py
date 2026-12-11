"""Markdown table of energy per frame from bench_pipeline.py e2e --davis --power output.

    python scripts/energy_table.py docs/energy/energy.json

Runs are dropped when HWiNFO has a sampling gap over 1 s inside the run (the laptop slept) or
when they started at or below --saver % on battery (Windows Energy Saver turns on at 30% by
default and throttles everything). Net = mean power during the clips minus the idle baseline,
times time in the clips, per frame; mean ± std over the remaining runs.
"""

import argparse
import collections
import json

import numpy as np

PKG, SYS, NPU, CORE, SOC = (
    "CPU Package Power [W]",
    "Charge Rate [W]",
    "NPU Power [W]",
    "CPU Core Power (SVI3 TFN) [W]",
    "CPU SoC Power (SVI3 TFN) [W]",
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("energy_json")
    p.add_argument("--saver", type=float, default=30)
    a = p.parse_args()
    d = json.load(open(a.energy_json))
    groups, dropped = collections.defaultdict(list), []
    for r in d["results"]:
        bad = r["max_sample_gap_s"] > 1 or (not r["plugged"] and r["battery_pct_start"] <= a.saver)
        (dropped if bad else groups[r["label"]]).append(r)

    def ch(r, c, k="mj_per_frame"):
        v = r["channels"][c][k]
        return -v if c == SYS else v  # Charge Rate is negative while discharging

    def ms(vals, f="{:.0f}"):
        return (
            f"{f.format(np.mean(vals))} ± {f.format(np.std(vals))}"
            if len(vals) > 1
            else f.format(vals[0])
        )

    idle = d["meta"]["idle_w"]
    print(f"Idle baseline: package {idle[PKG]:.1f} W, whole system {-idle[SYS]:.1f} W\n")
    print(
        "| Config | runs | ms/frame | IoU | package mJ/frame (net) | system mJ/frame (net) | package W | system W | "
        "NPU W | CPU cores |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lab, rs in groups.items():
        print(
            f"| {lab} | {len(rs)} | {np.mean([r['ms_per_frame'] for r in rs]):.1f} | {rs[0]['iou_davis']:.3f} | "
            f"{ms([ch(r, PKG) for r in rs])} | {ms([ch(r, SYS) for r in rs])} | "
            f"{np.mean([ch(r, PKG, 'w') for r in rs]):.1f} | {np.mean([ch(r, SYS, 'w') for r in rs]):.1f} | "
            f"{np.mean([ch(r, NPU, 'w') for r in rs]):.2f} | {np.mean([r['cpu_cores_busy'] for r in rs]):.1f} |"
        )
    for r in dropped:
        print(
            f"\nDropped: {r['label']}, round {r['round']} (battery {r['battery_pct_start']}%, "
            f"gap {r['max_sample_gap_s']:.1f} s)"
        )


if __name__ == "__main__":
    main()
