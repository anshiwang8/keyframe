"""Figures for docs/sched: learned-trigger curves vs fixed N, and per-clip call allocation.

$env:PYTHONPATH='.'; .venv-sched\\Scripts\\python.exe scripts/sched_plots.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from keyframe_lab.schedule import FEATURES  # noqa: E402
from sched_report import curve_df  # noqa: E402
from sched_train import load_tables  # noqa: E402

METHODS = {
    "hgb_adv0.3_agree": ("tab:blue", "learned, label-free (adv, λ=0.3)"),
    "hgb_adv0.3_iou": ("tab:purple", "learned, DAVIS labels (adv, λ=0.3)"),
    "feat_cum_ref_delta": ("tab:olive", "refiner correction since keyframe > τ"),
}


def frontier(c):
    c = c.sort_values(["call_frac", "iou"], ascending=[True, False])
    keep = c.iou > np.concatenate([[-np.inf], np.maximum.accumulate(c.iou.to_numpy())[:-1]])
    return c[keep]


def curves_figure(run, oracle_csv, out):
    uni = pd.read_csv(run / "uniform_stats.csv")
    orc = pd.read_csv(oracle_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, (tag, oset, title) in zip(
        axes, (("cv36", "all", "36 clips, 6-fold CV by clip"), ("val8", "val", "8 val clips"))
    ):
        any_st = pd.read_csv(next(run.glob(f"stats_{tag}_*.csv")))
        seqs = set(any_st.seq)
        u = frontier(curve_df(uni[uni.seq.isin(seqs)]))
        for m, (c, lab) in METHODS.items():
            f = run / f"stats_{tag}_{m}.csv"
            if f.exists():
                cv = frontier(curve_df(pd.read_csv(f)))
                ax.plot(cv.call_frac, cv.iou, color=c, lw=1.6, label=lab)
        o = orc[(orc.set == oset)]
        for m, c, lab, ls in (
            ("oracle_agree", "tab:orange", "oracle: detector agreement", ":"),
            ("oracle_global", "tab:red", "oracle: DAVIS labels", ":"),
        ):
            of = frontier(o[o.method == m])
            ax.plot(of.call_frac, of.iou, color=c, ls=ls, lw=1.2, label=lab)
        ax.plot(u.call_frac, u.iou, color="k", marker="o", ms=3.5, lw=1.4, label="fixed N")
        for n in (3, 6):
            r = curve_df(uni[uni.seq.isin(seqs) & (uni.param == n)]).iloc[0]
            ax.annotate(
                f"N={n}",
                (r.call_frac, r.iou),
                textcoords="offset points",
                xytext=(4, -12),
                fontsize=8,
            )
        ax.set_xlim(0.06, 0.55)
        ax.set_ylim(0.6, 0.86)
        ax.set_xlabel("detector calls / frame")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean IoU vs DAVIS")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Learned keyframe triggers vs fixed N (retries on, longest gap 16)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def per_clip_figure(run, tables, method, target_frac, out_png, out_csv):
    tabs = load_tables(tables)
    st = pd.read_csv(run / f"stats_cv36_{method}.csv")
    c = curve_df(st)
    theta = c.iloc[(c.call_frac - target_frac).abs().argmin()].param
    s = st[st.param == theta].copy()
    s["call_frac"] = s.calls / s.frames
    j = FEATURES.index("flow_mask")
    motion = {}
    for name, t in tabs.items():
        v = t.feats[:, 1, j]
        ok = t.nonempty[:, 1] & (np.arange(t.T) + 1 < t.T)
        motion[name] = float(v[ok].mean()) if ok.any() else 0.0
    s["motion_px"] = s.seq.map(motion)
    s["iou"] = s.iou_sum / s.scored.clip(lower=1)
    s.to_csv(out_csv, index=False)
    r = np.corrcoef(np.log(s.motion_px.clip(lower=0.1)), s.call_frac)[0, 1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(s.motion_px, s.call_frac, color="tab:blue", s=22, zorder=3)
    for _, row in s.iterrows():
        ax.annotate(
            row.seq,
            (row.motion_px, row.call_frac),
            fontsize=6.5,
            xytext=(3, 2),
            textcoords="offset points",
        )
    pooled = s.calls.sum() / s.frames.sum()
    ax.axhline(
        pooled, color="k", lw=1, ls="--", label=f"fixed rate at the same total ({pooled:.3f})"
    )
    ax.set_xscale("log")
    ax.set_xlabel("person motion: mean |flow| on the mask between frames (px, log scale)")
    ax.set_ylabel("detector calls / frame (learned trigger)")
    ax.set_title(f"Where the label-free trigger spends calls (CV, r = {r:.2f} vs log motion)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return theta, r, pooled


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/sched/train_g16m_v2")
    p.add_argument("--tables", default="runs/sched/tables")
    p.add_argument("--oracle", default="runs/sched/oracle/curves.csv")
    p.add_argument("--docs", default="docs/sched")
    a = p.parse_args()
    run, docs = Path(a.run), Path(a.docs)
    docs.mkdir(parents=True, exist_ok=True)
    curves_figure(run, a.oracle, docs / "learned.png")
    theta, r, pooled = per_clip_figure(
        run,
        a.tables,
        "hgb_adv0.3_agree",
        1 / 6,
        docs / "per_clip_calls.png",
        docs / "per_clip_calls.csv",
    )
    print(f"per-clip: theta={theta:.4f}, pooled calls {pooled:.3f}, r(log motion, calls)={r:.2f}")


if __name__ == "__main__":
    main()
