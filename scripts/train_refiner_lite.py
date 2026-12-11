"""Train RefinerLite on DAVIS train clips (kept person clips only), evaluate later on val.

    python scripts/train_refiner_lite.py data --flow ultrafast@1+roi   # runs/lean/refiner_train.npz
    python scripts/train_refiner_lite.py train --epochs 20                # models/refiner_lite.pt + .onnx

Samples: chained lean warp from a keyframe every `stride` frames, up to `max_gap` steps, the
input crop at each step, and the big model's mask on that frame (pseudo-GT) cropped the same
way. Loss: BCE on the edge band only, since the correction is zeroed outside it.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OUT = Path("runs/lean/refiner_train.npz")  # --data-out overrides


def data_seq(job):
    seq, a = job
    from keyframe_lab.cache import MaskCache
    from keyframe_lab.davis import jpeg_dir
    from keyframe_lab.lean import CropFlow, LeanChained
    from keyframe_lab.refiner_lite import crop_input
    from keyframe_lab.video import load_frames

    cv2.setNumThreads(1)
    heavy = MaskCache.load(Path(a.run_root) / seq / "yolo11x-seg.npz").masks
    keys = (
        MaskCache.load(Path(a.run_root) / seq / f"{a.keyframes}.npz").masks
        if a.keyframes
        else heavy
    )
    if a.target == "davis":  # DAVIS hand labels of the person objects (train split only)
        from keyframe_lab.davis import load_ids, person_gt

        heavy = person_gt(load_ids(a.davis_root, seq), heavy, 0.5).mask
    frames = load_frames(str(jpeg_dir(a.davis_root, seq)))
    roi = a.flow.endswith("+roi")
    preset, _, scale = a.flow.removesuffix("+roi").partition("@")
    lc = LeanChained(preset=preset, scale=float(scale or 1), roi=roi)
    flow = CropFlow(lc.preset, lc.scale)
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    if a.snap:  # train on the edge-snapped chain (keyframe_lab/eff.py), the input it will see
        from keyframe_lab.eff import Dis, EffChained

        ec = EffChained(snap=1e-3, snap_r=8, snap_key=True)
        ec.flow = Dis(lc.preset, lc.scale)
    X, Y, B = [], [], []
    for k in range(0, len(frames) - 1, a.stride):
        soft = keys[k].astype(np.float32)
        if a.snap:
            soft = ec._snap_full(soft, grey[k])
        for t in range(k + 1, min(k + a.max_gap + 1, len(frames))):
            if a.snap:
                soft = ec._step(soft, grey[t], grey[t - 1])[0]
            else:
                soft, _ = lc._step(soft, grey[t], grey[t - 1], flow)
            r = crop_input(frames[t], soft, a.size)
            if r is None:
                break
            x, band, (y0, y1, x0, x1) = r
            y = cv2.resize(
                heavy[t][y0:y1, x0:x1].astype(np.float32),
                (a.size, a.size),
                interpolation=cv2.INTER_AREA,
            )
            X.append((x * 255).round().astype(np.uint8))
            Y.append((y * 255).round().astype(np.uint8))
            B.append(band.astype(np.uint8))
    return X, Y, B


def cmd_data(a):
    from keyframe_lab.davis import split

    sp = Path(a.run_root) / "sequences.csv"
    seqs = pd.read_csv(sp if sp.exists() else "docs/stage2/sequences.csv")
    train = sorted(set(seqs[seqs.kept].seq) & set(split(a.davis_root, "train")))
    print(len(train), "train clips")
    with Pool(a.workers) as p:
        res = p.map(data_seq, [(s, a) for s in train], chunksize=1)
    X = np.stack([x for r in res for x in r[0]])
    Y = np.stack([y for r in res for y in r[1]])
    B = np.stack([b for r in res for b in r[2]])
    S = np.concatenate(
        [np.full(len(r[0]), i) for i, r in enumerate(res)]
    )  # clip index, for a held-out split
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.data_out, X=X, Y=Y, B=B, S=S)
    print(X.shape, "->", a.data_out)


def cmd_train(a):
    import torch
    import torch.nn.functional as F

    from keyframe_lab.refiner import EPS
    from keyframe_lab.refiner_lite import RefinerLite

    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    z = np.load(a.data_out)
    X = torch.from_numpy(z["X"]).float() / 255
    Y = torch.from_numpy(z["Y"]).float() / 255
    B = torch.from_numpy(z["B"]).float()
    S = z["S"]
    rng = np.random.default_rng(0)
    hold = rng.choice(np.unique(S), max(2, len(np.unique(S)) // 6), replace=False)
    va = np.isin(S, hold)
    tr_i, va_i = np.where(~va)[0], np.where(va)[0]
    r = RefinerLite.new(a.size)
    print("params", r.params, "train", len(tr_i), "val", len(va_i))
    opt = torch.optim.AdamW(r.net.parameters(), 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 3e-3, total_steps=a.epochs * (len(tr_i) // a.bs + 1)
    )

    def loss_on(idx, train):
        x, y, b = X[idx], Y[idx], B[idx]
        if train and np.random.rand() < 0.5:  # horizontal flip
            x, y, b = x.flip(-1), y.flip(-1), b.flip(-1)
        m = x[:, 3].clamp(EPS, 1 - EPS)
        base = torch.log(m / (1 - m))
        d = r.net(x)[:, 0] * b
        lo = F.binary_cross_entropy_with_logits(base + d, y, reduction="none")
        l0 = F.binary_cross_entropy_with_logits(base, y, reduction="none")
        w = b.sum().clamp(min=1)
        hard = lambda z: (((z > 0) == (y > 0.5)).float() * b).sum() / w  # noqa: E731  band pixel accuracy
        return (lo * b).sum() / w, (l0 * b).sum() / w, hard(base + d), hard(base)

    best = None
    for ep in range(a.epochs):
        r.net.train()
        perm = np.random.default_rng(ep).permutation(tr_i)
        for i in range(0, len(perm), a.bs):
            loss = loss_on(perm[i : i + a.bs], True)[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        r.net.eval()
        with torch.no_grad():
            vals = np.array(
                [
                    [v.item() for v in loss_on(va_i[i : i + 512], False)]
                    for i in range(0, len(va_i), 512)
                ]
            )
        v = vals.mean(0)
        print(
            f"epoch {ep}: val band BCE {v[0]:.4f} (warp only {v[1]:.4f}), band acc {v[2]:.4f} (warp only {v[3]:.4f})",
            flush=True,
        )
        if best is None or v[0] < best:
            best = v[0]
            r.save(a.out)
    r = RefinerLite.load(a.out)
    r.export_onnx(Path(a.out).with_suffix(".onnx"))
    print("saved", a.out, "and .onnx")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["data", "train"])
    p.add_argument("--davis-root", default="data/DAVIS")
    p.add_argument("--run-root", default="runs/davis")
    p.add_argument("--flow", default="ultrafast@1+roi")
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--max-gap", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--out", default="models/refiner_lite.pt")
    p.add_argument("--data-out", default=str(OUT))
    p.add_argument("--snap", action="store_true", help="edge-snapped chain as input")
    p.add_argument("--keyframes", help="cache name of the keyframe model (default: yolo11x-seg)")
    p.add_argument(
        "--target",
        choices=["x", "davis"],
        default="x",
        help="pseudo-GT from yolo11x-seg or DAVIS labels",
    )
    a = p.parse_args()
    {"data": cmd_data, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
