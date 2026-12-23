"""Train keyframe_lab/edge_net.py on many more people than DAVIS has.

The shipped refiner saw 24 DAVIS clips and does not help on unseen footage (docs/unseen). This
uses the person videos of the YouTube-VOS 2019 *training* set (every fifth frame, labelled; no
video in common with its test set, which docs/unseen reports on) and the 28 DAVIS training clips.

    $env:PYTHONPATH='.'
    .venv-npu\\Scripts\\python.exe   scripts/edge_net_train.py detect          # YOLO11m masks, NPU
    .venv-sched\\Scripts\\python.exe scripts/edge_net_train.py build --size 128
    python scripts/edge_net_train.py train --size 128 --widths 16 24 40 --out models/edge_net.pt
    .venv-npu\\Scripts\\python.exe   scripts/edge_net_train.py quantize --out models/edge_net.pt

A sample is the input the pipeline would produce and the hand label in the same box: fresh
detections (whole frame and zoomed), and detections carried over one or two labelled frames, a
sixth of a second each, or over one to six real frames on DAVIS.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from keyframe_lab.masks import pack, unpack
from keyframe_lab.video import _resized_size

ROOT = Path("data/YTVOS/train")
CACHE = Path("runs/ytvos_train")
LONG_SIDE = 854
WEIGHTS = "weights/yolo11m-seg_288x512_int8_npu_lean.onnx"
EPS = 1e-3


def names():
    return sorted(json.loads((ROOT / "meta.json").read_text())["videos"])


def labelled(video, limit):
    """Up to `limit` consecutive labelled frames from the middle of the video: (frames, labels)."""
    from PIL import Image

    objects = json.loads((ROOT / "meta.json").read_text())["videos"][video]["objects"]
    people = [int(k) for k, v in objects.items() if v["category"] == "person"]
    files = sorted((ROOT / "Annotations" / video).glob("*.png"))
    start = max(0, (len(files) - limit) // 2)
    frames, labels = [], []
    for p in files[start : start + limit]:
        f = cv2.imread(str(ROOT / "JPEGImages" / video / f"{p.stem}.jpg"))
        ids = np.array(Image.open(p))
        size = _resized_size(f.shape[1], f.shape[0], LONG_SIDE)
        if size != f.shape[1::-1]:
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
        m = np.isin(ids, people).astype(np.uint8)
        frames.append(f)
        labels.append(cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 0)
    return frames, labels


def detect(a):
    from keyframe_lab.ort_seg import OrtSegmenter
    from keyframe_lab.zoom import crop_for

    cv2.setNumThreads(1)
    seg = OrtSegmenter(WEIGHTS, "npu", threads=1)
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = names()
    for i, v in enumerate(todo):
        path = CACHE / f"{v}.npz"
        if path.exists():
            continue
        frames, _ = labelled(v, a.frames)
        whole = [seg(f).mask for f in frames]
        near = []
        for f, m in zip(frames, whole):
            r = crop_for(m, f.shape[:2])
            near.append(m if r is None else seg.mask(f, r))
        np.savez_compressed(
            path, whole=pack(np.stack(whole)), near=pack(np.stack(near)), width=whole[0].shape[1]
        )
        if i % 100 == 0:
            print(f"{i + 1}/{len(todo)}", flush=True)
    print("done", len(todo))


def usable(mask, label):
    """The label covers what the detector sees: no other, unlabelled people in the box."""
    if label.sum() < 150 or not mask.any():
        return False
    inter = (mask & label).sum()
    return inter / (mask | label).sum() >= 0.45 and inter / mask.sum() >= 0.75


def sample(pipe, frame, state, label, a, out):
    from keyframe_lab.edge_net import prepare

    if state.empty or not usable(pipe.painted(state, label.shape), label):
        return
    y0, y1, x0, x1 = (state.scale * v for v in state.box)
    x, edge = prepare(frame[y0:y1, x0:x1], state.soft, a.size, a.band)
    y = cv2.resize(
        label[y0:y1, x0:x1].astype(np.float32), (a.size, a.size), interpolation=cv2.INTER_AREA
    )
    for part, v in zip(out, (x * 255, y * 255, edge)):
        part.append(np.round(v).astype(np.uint8))


def carried(frames, labels, starts, a, first, steps, keep):
    """Samples from detections `starts[k]` (one per frame) carried over up to `steps` frames."""
    from keyframe_lab.adaptive import AdaptivePipeline

    pipe, out = AdaptivePipeline(None), ([], [], [])
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    for i in range(0, len(frames), first):
        state = pipe._detected(starts[i], grey[i])
        sample(pipe, frames[i], state, labels[i], a, out)
        for t in range(i + 1, min(i + steps + 1, len(frames))):
            state = pipe.step(state, grey[t], grey[t - 1])
            if state.empty:
                break
            if keep(t - i):
                sample(pipe, frames[t], state, labels[t], a, out)
    return out


def video_samples(job):
    v, a = job
    cv2.setNumThreads(1)
    frames, labels = labelled(v, a.frames)
    with np.load(CACHE / f"{v}.npz") as z:
        whole, near = (unpack(z[k], int(z["width"])) for k in ("whole", "near"))
    rng = np.random.default_rng(int(v, 36) % 2**32)
    starts = [near[i] if rng.random() < 0.5 else whole[i] for i in range(len(frames))]
    return carried(frames, labels, starts, a, 1, 2, lambda age: True)


def davis_samples(job):
    from keyframe_lab.cache import MaskCache
    from keyframe_lab.davis import jpeg_dir, load_ids, person_gt
    from keyframe_lab.video import load_frames

    s, a = job
    cv2.setNumThreads(1)
    frames = load_frames(str(jpeg_dir("data/DAVIS", s)))
    root = Path("runs/davis") / s
    det = MaskCache.load(root / (Path(WEIGHTS).stem + "@npu.npz")).masks
    ref = MaskCache.load(root / "yolo11x-seg.npz").masks
    label = person_gt(load_ids("data/DAVIS", s), ref, 0.5).mask
    return carried(frames, label, det, a, 3, 6, lambda age: age % 2 == 1)


def data_path(a):
    return Path(f"runs/edge_{a.size}_{a.band}.npz")


def build(a):
    from scripts.sched_live_check import clips

    videos = [v for v in names() if (CACHE / f"{v}.npz").exists()]
    with Pool(a.workers) as p:
        parts = p.map(video_samples, [(v, a) for v in videos], chunksize=8)
        parts += p.map(davis_samples, [(s, a) for s in clips()[0]], chunksize=1)
    X, Y, B = (np.stack([x for r in parts for x in r[i]]) for i in range(3))
    clip = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(parts)])
    np.savez(data_path(a), X=X, Y=Y, B=B, clip=clip)
    print(len(videos), "videos", X.shape, "->", data_path(a))


def train(a):
    import torch
    import torch.nn.functional as F

    from keyframe_lab.refiner import TinyUNet

    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    z = np.load(data_path(a))
    X, Y, B, clip = z["X"], z["Y"], z["B"], z["clip"]
    ids = np.random.default_rng(0).permutation(np.unique(clip))
    held = np.isin(clip, ids[: len(ids) // 14])  # whole videos
    tr, va = np.flatnonzero(~held), np.flatnonzero(held)
    net = TinyUNet(c_in=4, w=tuple(a.widths)).to(memory_format=torch.channels_last)
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    print("parameters", params, "training samples", len(tr), "held-out", len(va), flush=True)

    def batch(i, augment):
        x, y, b = (torch.from_numpy(v[np.sort(i)]) for v in (X, Y, B))
        x, y, b = x.float() / 255, y.float() / 255, b.float()
        if augment:
            if torch.rand(()) < 0.5:
                x, y, b = x.flip(-1), y.flip(-1), b.flip(-1)
            n = len(x)  # brightness, contrast and tint of the picture, not of the mask
            gain = 1 + 0.4 * (torch.rand(n, 3, 1, 1) - 0.5)
            shift = 0.2 * (torch.rand(n, 1, 1, 1) - 0.5)
            x = torch.cat([(x[:, :3] * gain + shift).clamp(0, 1), x[:, 3:]], 1)
        m = x[:, 3].clamp(EPS, 1 - EPS)
        return x.to(memory_format=torch.channels_last), y, b, torch.log(m / (1 - m))

    def forward(x):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=a.bf16):
            return net(x)[:, 0].float()

    def soft_iou(logits, y):
        p = torch.sigmoid(logits)
        i = (p * y).sum((1, 2))
        return i / ((p + y).sum((1, 2)) - i).clamp(min=1)

    def hard_iou(logits, y):
        p, t = logits > 0, y > 0.5
        return (p & t).sum((1, 2)) / (p | t).sum((1, 2)).clamp(min=1)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for ep in range(a.epochs):
        net.train()
        perm = np.random.default_rng(ep).permutation(tr)
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            x, y, b, base = batch(perm[i : i + a.bs], True)
            out = base + forward(x) * b
            bce = (F.binary_cross_entropy_with_logits(out, y, reduction="none") * b).sum() / b.sum()
            loss = bce + 2 * (1 - soft_iou(out, y)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            v = []
            for i in range(0, len(va), 256):
                x, y, b, base = batch(va[i : i + 256], False)
                v.append(torch.stack([hard_iou(base + forward(x) * b, y), hard_iou(base, y)]))
        after, before = torch.cat(v, 1).mean(1).tolist()
        print(f"epoch {ep}: held-out box IoU {before:.4f} -> {after:.4f}", flush=True)
        if after > best:
            best = after
            meta = dict(size=a.size, band=a.band, widths=a.widths, params=params)
            torch.save(dict(meta, state=net.state_dict()), a.out)
    ck = torch.load(a.out, weights_only=True)
    net = TinyUNet(c_in=4, w=tuple(a.widths)).eval()
    net.load_state_dict(ck.pop("state"))
    a.out.with_suffix(".json").write_text(json.dumps(ck) + "\n")
    torch.onnx.export(
        net,
        torch.zeros(1, 4, a.size, a.size),
        str(a.out.with_suffix(".onnx")),
        input_names=["x"],
        output_names=["delta"],
        opset_version=17,
        dynamo=False,
    )
    print("saved", a.out)


def quantize(a):
    from scripts.refiner_npu import quantize as to_int8

    X = np.load(data_path(a))["X"]
    pick = np.random.default_rng(0).choice(len(X), 300, replace=False)
    print(to_int8(a.out.with_suffix(".onnx"), X[np.sort(pick)].astype(np.float32) / 255))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=["detect", "build", "train", "quantize"])
    p.add_argument("--frames", type=int, default=16, help="labelled frames per video")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--band", type=int, default=4, help="reach of the correction, in input pixels")
    p.add_argument("--widths", type=int, nargs=3, default=[16, 24, 40])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.cmd in ("train", "quantize") and not a.out:
        p.error(f"{a.cmd} needs --out")
    {"detect": detect, "build": build, "train": train, "quantize": quantize}[a.cmd](a)


if __name__ == "__main__":
    main()
