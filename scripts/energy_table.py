"""Markdown table of energy per frame from bench_pipeline.py e2e --davis --power output.

    python scripts/energy_table.py docs/energy/energy.json
    python scripts/energy_table.py docs/validation/energy.json

Reject runs with a sampling gap over 1 s in any clip or a starting charge at or below --saver.
WMI requires battery power and charge above the cutoff at both endpoints. The WMI table
reports total and above-idle energy separately, with split scores when --details was used.
Values are means over retained runs. The ± figures are population standard deviations.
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
    with open(a.energy_json) as f:
        d = json.load(f)
    groups, dropped = collections.defaultdict(list), []
    wmi = d["meta"].get("power") == "wmi"
    for r in d["results"]:
        bad = r["max_sample_gap_s"] > 1
        if wmi:
            bad |= (
                r["plugged"] is not False
                or r.get("plugged_end") is not False
                or (r.get("battery_pct_start") or 0) <= a.saver
                or (r.get("battery_pct_end") or 0) <= a.saver
                or not np.isfinite(r["power_w"])
                or r["power_w"] <= 0
            )
        else:
            bad |= not r["plugged"] and r["battery_pct_start"] <= a.saver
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
    if wmi:
        watts = idle["Battery discharge [W]"]
        if not np.isfinite(watts) or watts <= 0:
            raise SystemExit("No valid idle discharge rate. Run on battery with WMI logging.")
        print(f"Idle discharge {watts:.2f} W\n")
        if groups and all(
            "val_iou" in r and "detector_calls" in r for rs in groups.values() for r in rs
        ):
            print(
                "| Config | validation frames | validation IoU | validation p10 | YOLO calls (all) |"
            )
            print("|---|---|---|---|---|")
            for lab, rs in groups.items():
                print(
                    f"| {lab} | {rs[0]['val_frames']} | "
                    f"{np.mean([r['val_iou'] for r in rs]):.4f} | "
                    f"{np.mean([r['val_p10'] for r in rs]):.4f} | "
                    f"{np.mean([r['detector_calls'] for r in rs]):g} |"
                )
            print()
        print(
            "| Config | runs | all IoU | total mJ/frame | above idle mJ/frame | CPU cores | p50 / p95 ms | over budget |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for lab, rs in groups.items():

            def avg(key):
                return np.mean([r[key] for r in rs])

            latency = (
                f"{avg('latency_ms_p50'):.1f} / {avg('latency_ms_p95'):.1f} | {avg('frac_over_frame_interval'):.1%}"
                if rs[0].get("pace_fps")
                else "— | —"
            )
            print(
                f"| {lab} | {len(rs)} | {avg('iou_davis'):.4f} | "
                f"{ms([r['mj_per_frame_gross'] for r in rs])} | "
                f"{ms([r['mj_per_frame'] for r in rs])} | {avg('cpu_cores_busy'):.2f} | {latency} |"
            )
        for r in dropped:
            print(f"\nDropped {r['label']}, round {r['round']}")
        return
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
