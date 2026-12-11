"""Stage 4: train the refiner and the keyframe trigger on DAVIS train sequences, evaluate on
DAVIS val sequences.

    python scripts/stage4.py data           # build training samples (runs/stage4/train.npz)
    python scripts/stage4.py train          # refiner -> runs/refiner/refiner.pt, trigger -> runs/stage4/trigger.npz
    python scripts/stage4.py eval --bench runs/bench.json   # -> runs/stage4/summary.csv

Only sequences kept by run_davis.py are used. Train/val is DAVIS 2017's own split, so no
clip is in both.
"""

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from keyframe_lab.cache import MaskCache
from keyframe_lab.davis import jpeg_dir, load_ids, person_gt, split
from keyframe_lab.evaluate import CostModel, evaluate
from keyframe_lab.flow import DISFlow, fb_confidence, warp
from keyframe_lab.learned import FEATURES, ConfChained, IoUPredictor, trigger_features
from keyframe_lab.masks import iou
from keyframe_lab.refiner import make_input
from keyframe_lab.strategies import (
    FlowStore,
    HeavyEveryFrame,
    HoldLast,
    Oracle,
    TinyEveryFrame,
    WarpChained,
)
from keyframe_lab.video import load_frames

HEAVY, TINY = "yolo11x-seg", "yolo11n-seg"
OUT = Path("runs/stage4")


def kept(a, which):
    seqs = pd.read_csv(Path(a.run_root) / "sequences.csv")
    s = set(seqs[seqs.kept].seq)
    return sorted(s & set(split(a.davis_root, which)))


def load_seq(a, seq):
    run = Path(a.run_root) / seq
    heavy = MaskCache.load(run / f"{HEAVY}.npz")
    tiny = MaskCache.load(run / f"{TINY}.npz")
    gt = person_gt(load_ids(a.davis_root, seq), heavy.masks).mask
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    return frames, heavy, tiny, gt


# ------------------------------------------------------------------ data
def data_seq(job):
    seq, a = job
    cv2.setNumThreads(1)
    frames, heavy, _, gt = load_seq(a, seq)
    dis = DISFlow(a.flow)
    T = len(frames)
    fwd = [None] + [dis(frames[t], frames[t - 1]).flow for t in range(1, T)]
    conf = [None] + [fb_confidence(fwd[t], dis(frames[t - 1], frames[t]).flow) for t in range(1, T)]
    X, Y, F, rows = [], [], [], []
    for k in range(0, T - 1, a.stride):
        soft = heavy.masks[k].astype(np.float32)
        acc = np.ones_like(soft)
        key_area = (soft > 0.5).sum()
        for t in range(k + 1, min(k + a.max_gap + 1, T)):
            soft = warp(soft, fwd[t])
            acc = warp(acc, fwd[t]) * conf[t]
            x = make_input(frames[t], soft, acc, a.size)
            lw, lh = x.shape[2], x.shape[1]
            y = cv2.resize(heavy.masks[t].astype(np.uint8), (lw, lh), interpolation=cv2.INTER_AREA)
            X.append((x * 255).round().clip(0, 255).astype(np.uint8))
            Y.append(y)
            feats = trigger_features(t - k, soft, acc, key_area, fwd[t])
            F.append(feats)
            rows.append(
                {
                    "seq": seq,
                    "k": k,
                    "t": t,
                    "gap": t - k,
                    "iou": iou(soft > 0.5, heavy.masks[t]),
                    "iou_davis": iou(soft > 0.5, gt[t]),
                }
            )
    return X, Y, F, rows


def cmd_data(a):
    seqs = kept(a, "train")
    print(len(seqs), "train sequences:", " ".join(seqs))
    with Pool(a.workers) as pool:
        res = pool.map(data_seq, [(s, a) for s in seqs], chunksize=1)
    # pad to a common low-res shape (sequences differ slightly in width)
    hh = max(x.shape[1] for r in res for x in r[0])
    ww = max(x.shape[2] for r in res for x in r[0])

    def pad(x):
        out = np.zeros(x.shape[:-2] + (hh, ww), x.dtype)
        out[..., : x.shape[-2], : x.shape[-1]] = x
        return out

    X = np.stack([pad(x) for r in res for x in r[0]])
    Y = np.stack([pad(y) for r in res for y in r[1]])
    M = np.stack([pad(np.ones(y.shape, np.uint8)) for r in res for y in r[1]])  # valid pixels
    F = np.stack([f for r in res for f in r[2]])
    rows = pd.DataFrame([row for r in res for row in r[3]])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "train.npz", X=X, Y=Y, M=M, F=F)
    rows.to_csv(OUT / "train_rows.csv", index=False)
    print("samples", X.shape, "-> runs/stage4/train.npz")


# ------------------------------------------------------------------ train
def cmd_train(a):
    import torch
    import torch.nn.functional as Fn

    from keyframe_lab.refiner import EPS, Refiner, TinyUNet

    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    z = np.load(OUT / "train.npz")
    X, Y, M, F = z["X"], z["Y"], z["M"], z["F"]
    rows = pd.read_csv(OUT / "train_rows.csv")
    # hold out whole sequences for early stopping
    seqs = sorted(rows.seq.unique())
    rng = np.random.default_rng(0)
    hold = set(rng.choice(seqs, max(2, len(seqs) // 6), replace=False))
    va = rows.seq.isin(hold).values
    tr = ~va
    print(f"refiner: {tr.sum()} train / {va.sum()} held-out samples ({len(hold)} sequences)")

    net = TinyUNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Xt, Yt, Mt = torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)

    def batch(idx):
        x = Xt[idx].float() / 255
        y = Yt[idx].float()[:, None]
        m = Mt[idx].float()[:, None]
        p = x[:, 3:4].clamp(EPS, 1 - EPS)
        return x, y, m, torch.log(p / (1 - p))

    def loss_on(idx):
        x, y, m, base = batch(idx)
        logit = base + net(x)
        bce = Fn.binary_cross_entropy_with_logits(logit, y, reduction="none")
        return (bce * m).sum() / m.sum(), logit, y, m

    def val_iou():
        net.eval()
        inter = union = inter0 = union0 = 0.0
        with torch.no_grad():
            for i in range(0, va.sum(), 64):
                idx = np.where(va)[0][i : i + 64]
                _, logit, y, m = loss_on(idx)
                x, _, _, base = batch(idx)
                pr, p0, yy = (logit > 0) & (m > 0), (base > 0) & (m > 0), y > 0.5
                inter += (pr & yy).sum().item()
                union += (pr | yy).sum().item()
                inter0 += (p0 & yy).sum().item()
                union0 += (p0 | yy).sum().item()
        net.train()
        return inter / union, inter0 / union0

    best, best_state = -1, None
    tr_idx = np.where(tr)[0]
    for ep in range(a.epochs):
        rng.shuffle(tr_idx)
        tot = 0
        t_ep = time.time()
        for i in range(0, len(tr_idx), a.batch):
            idx = tr_idx[i : i + a.batch]
            if i == a.batch * 10:
                print(
                    f"  ~{(time.time() - t_ep) / 10 * len(tr_idx) / a.batch / 60:.1f} min/epoch",
                    flush=True,
                )
            loss, *_ = loss_on(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        v, v0 = val_iou()
        print(
            f"epoch {ep}: train bce {tot / len(tr_idx):.4f} | held-out pooled IoU {v:.4f} (warped input {v0:.4f})",
            flush=True,
        )
        if v > best:
            best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
            Refiner(net, a.size).save("runs/refiner/refiner.pt")  # checkpoint the best so far
    net.load_state_dict(best_state)
    r = Refiner(net, a.size)
    r.save("runs/refiner/refiner.pt")
    print(f"refiner: {r.params} params, best held-out IoU {best:.4f} -> runs/refiner/refiner.pt")

    pred = IoUPredictor().fit(F[tr], rows.iou.values[tr])
    p = np.array([pred(f) for f in F[va]])
    corr = np.corrcoef(p, rows.iou.values[va])[0, 1]
    mae = np.abs(p - rows.iou.values[va]).mean()
    pred = IoUPredictor().fit(F, rows.iou.values)  # refit on all train sequences
    np.savez(OUT / "trigger.npz", w=pred.w)
    (OUT / "trigger_fit.json").write_text(
        json.dumps(
            {
                "held_out_corr": corr,
                "held_out_mae": mae,
                "features": FEATURES,
                "w": pred.w.tolist(),
            },
            indent=2,
        )
    )
    print(f"trigger IoU predictor: held-out corr {corr:.3f}, MAE {mae:.3f}")


# ------------------------------------------------------------------ eval
def eval_seq(job):
    seq, a = job
    import torch

    from keyframe_lab.refiner import Refiner

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    frames, heavy, tiny, gt = load_seq(a, seq)
    ref = Refiner.load("runs/refiner/refiner.pt")
    trig = IoUPredictor(np.load(OUT / "trigger.npz")["w"])
    store = FlowStore(frames, DISFlow(a.flow), max_items=400)
    ns = [2, 3, 4, 6, 8, 12, 16]
    plan = (
        [HeavyEveryFrame(), TinyEveryFrame()]
        + [HoldLast(n) for n in ns]
        + [WarpChained(n) for n in ns]
    )
    plan += [ConfChained(n=n, refiner=ref) for n in ns]
    plan += [ConfChained(trigger=trig, tau=tau) for tau in a.taus]
    plan += [ConfChained(trigger=trig, tau=tau, refiner=ref) for tau in a.taus]
    rows, pfs = [], []
    for s in plan:
        o = Oracle(heavy.masks, tiny.masks, frames, store)
        summ, pf = evaluate(s, o, heavy.masks, CostModel(0), heavy.meta.fps, extra_gt={"davis": gt})
        name = (
            s.name
            + ("+refiner" if getattr(s, "refiner", None) is not None else "")
            + ("+trigger" if getattr(s, "trigger", None) is not None else "")
        )
        rows.append({**summ, "strategy": name, "seq": seq, "frames": len(pf)})
        pfs.append(
            pf.assign(
                seq=seq, strategy=name, N=s.params.get("N", np.nan), tau=s.params.get("tau", np.nan)
            )
        )
    return rows, pd.concat(pfs)


def cmd_eval(a):
    seqs = kept(a, "val")
    print(len(seqs), "val sequences:", " ".join(seqs))
    with Pool(a.workers) as pool:
        res = pool.map(eval_seq, [(s, a) for s in seqs], chunksize=1)
    per_seq = pd.DataFrame([r for rows, _ in res for r in rows])
    pf = pd.concat([p for _, p in res])
    b = json.loads(Path(a.bench).read_text())
    cost = CostModel(
        b["heavy_ms"], b["tiny_ms"], b["flow_ms"][a.flow], b["warp_ms"], b.get("refine_ms", 0.0)
    )
    per_seq["compute_ms"] = (
        per_seq.heavy_calls * cost.heavy_ms
        + per_seq.tiny_calls * cost.tiny_ms
        + per_seq.flow_calls * cost.flow_ms
        + per_seq.warp_calls * cost.warp_ms
        + per_seq.refine_calls * cost.refine_ms
    )
    for c in ("N", "tau"):
        per_seq[c] = per_seq[c].fillna(-1) if c in per_seq else -1
        pf[c] = pf[c].fillna(-1)
    keys = ["strategy", "N", "tau"]
    fps = 24.0
    seconds = per_seq.drop_duplicates("seq").frames.sum() / fps
    g = per_seq.groupby(keys)
    summ = g[
        ["heavy_calls", "tiny_calls", "flow_calls", "warp_calls", "refine_calls", "compute_ms"]
    ].sum()
    summ["compute_ms_per_s"] = summ.compute_ms / seconds
    summ["ms_per_frame"] = summ.compute_ms / (seconds * fps)
    summ["heavy_per_100"] = 100 * summ.heavy_calls / (seconds * fps)
    fg = pf.groupby(keys)
    summ["mean_iou"] = fg.iou.mean()
    summ["p10_iou"] = fg.iou.quantile(0.10)
    ne = pf[~pf.gt_empty_davis].groupby(keys)
    summ["mean_iou_davis"] = ne.iou_davis.mean()
    summ["p10_iou_davis"] = ne.iou_davis.quantile(0.10)
    summ = summ.reset_index().replace({"N": {-1: np.nan}, "tau": {-1: np.nan}})
    summ.to_csv(OUT / "summary.csv", index=False)
    per_seq.to_csv(OUT / "per_seq.csv", index=False)
    pf.to_csv(OUT / "per_frame.csv.gz", index=False)
    with pd.option_context(
        "display.width", 220, "display.max_rows", 200, "display.float_format", "{:.3f}".format
    ):
        print(summ.to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["data", "train", "eval"])
    p.add_argument("--davis-root", default="data/DAVIS")
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--flow", default="medium")
    p.add_argument("--size", type=int, default=256, help="refiner input long side")
    p.add_argument(
        "--stride", type=int, default=3, help="keyframe spacing when sampling training chains"
    )
    p.add_argument("--max-gap", type=int, default=16)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--taus", type=float, nargs="+", default=[0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93])
    p.add_argument("--bench", default="runs/bench.json")
    a = p.parse_args()
    {"data": cmd_data, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
