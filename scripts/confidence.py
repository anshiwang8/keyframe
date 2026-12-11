"""Stage 2: does forward-backward confidence know where the warp is wrong?

    python scripts/confidence.py data/DAVIS

For each kept clip, keyframe every 8 frames, chained warp with accumulated confidence
(learned.py). Near the mask (a 15 px band around warped and true masks) each pixel is
"wrong" if the warped mask disagrees with the heavy model at t. Reports AUROC of
(1 - confidence) for finding wrong pixels, and error rates below/above confidence 0.5,
per gap since the keyframe. Writes runs/davis/confidence.csv and docs/stage2/confidence.jpg
(an example frame: warped mask, confidence, errors).
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir
from keyframe_lab.flow import DISFlow, fb_confidence, warp
from keyframe_lab.video import load_frames

K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))


def auroc(score, label):
    """Probability a random wrong pixel scores higher than a random right one (ties = 0.5)."""
    order = np.argsort(score, kind="mergesort")
    s, y = score[order], label[order]
    ranks = np.empty(len(s))
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts) - (counts - 1) / 2
    ranks = cum[inv]
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    return (ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def run_seq(job):
    seq, a = job
    cv2.setNumThreads(1)
    heavy = MaskCache.load(Path(a.run_root) / seq / "yolo11x-seg.npz").masks
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    dis = DISFlow("medium")
    rng = np.random.default_rng(0)
    samples, example = [], None
    for k in range(0, len(frames) - 1, a.n):
        soft, acc = heavy[k].astype(np.float32), np.ones(heavy[k].shape, np.float32)
        for t in range(k + 1, min(k + a.n, len(frames))):
            f = dis(frames[t], frames[t - 1]).flow
            b = dis(frames[t - 1], frames[t]).flow
            soft = warp(soft, f)
            acc = warp(acc, f) * fb_confidence(f, b)
            m = soft > 0.5
            band = cv2.dilate((m | heavy[t]).astype(np.uint8), K).astype(bool)
            idx = np.flatnonzero(band)
            if len(idx) == 0:
                continue
            idx = rng.choice(idx, min(len(idx), 3000), replace=False)
            wrong = (m != heavy[t]).ravel()[idx]
            samples.append(
                pd.DataFrame({"gap": t - k, "unc": 1 - acc.ravel()[idx], "wrong": wrong})
            )
            if t - k == a.n - 1 and example is None and wrong.mean() > 0.05:
                example = (frames[t], m, acc, m != heavy[t])
    return pd.concat(samples).assign(seq=seq) if samples else None, example


def main():
    p = argparse.ArgumentParser()
    p.add_argument("davis_root")
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--n", type=int, default=9, help="keyframe spacing (gaps 1..n-1)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-fig", default="docs/stage2/confidence.jpg")
    a = p.parse_args()
    seqs = pd.read_csv(Path(a.run_root) / "sequences.csv")
    seqs = sorted(seqs[seqs.kept].seq)
    with Pool(a.workers) as pool:
        res = pool.map(run_seq, [(s, a) for s in seqs])
    df = pd.concat([r for r, _ in res if r is not None])
    rows = []
    for gap, g in list(df.groupby("gap")) + [("all", df)]:
        lo = g[g.unc > 0.5]
        hi = g[g.unc <= 0.5]
        rows.append(
            {
                "gap": gap,
                "pixels": len(g),
                "error_rate": g.wrong.mean(),
                "auroc": auroc(g.unc.values, g.wrong.values),
                "frac_low_conf": (g.unc > 0.5).mean(),
                "err_low_conf": lo.wrong.mean(),
                "err_high_conf": hi.wrong.mean(),
                "share_of_errors_flagged": (g.wrong & (g.unc > 0.5)).sum() / max(g.wrong.sum(), 1),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(Path(a.run_root) / "confidence.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(out.to_string(index=False))
    ex = next((e for _, e in res if e is not None), None)
    if ex is not None:
        frame, m, acc, wrong = ex
        a1 = frame.copy()
        a1[m] = (0.5 * a1[m] + (0, 100, 0)).astype(np.uint8)
        a2 = cv2.applyColorMap((acc * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        a3 = frame.copy()
        a3[wrong] = (0, 0, 255)
        for img, txt in (
            (a1, "warped mask (8 frames after keyframe)"),
            (a2, "accumulated fb confidence"),
            (a3, "wrong pixels vs big model"),
        ):
            cv2.putText(
                img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA
            )
        sheet = np.hstack([a1, a2, a3])
        sheet = cv2.resize(sheet, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        Path(a.out_fig).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.out_fig, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("wrote", a.out_fig)


if __name__ == "__main__":
    main()
