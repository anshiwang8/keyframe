"""Run a segmenter over a clip once and cache masks + per-frame latency.

Every strategy is evaluated from these caches, so the slow model runs once per clip, not
once per (strategy, N) pair. Valid because YOLO inference is deterministic per frame.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .masks import pack, unpack
from .video import probe, read_frames


@dataclass
class CacheMeta:
    model: str
    video: str
    fps: float
    width: int
    height: int
    num_frames: int
    long_side: int | None
    torch_threads: int
    machine: str


def cache_path(run_dir: Path, model_name: str) -> Path:
    return Path(run_dir) / f"{model_name}.npz"


def build_cache(
    segmenter,
    video: str,
    run_dir: Path,
    max_frames: int | None = None,
    long_side: int | None = None,
    log_every: int = 50,
) -> Path:
    try:  # only for the metadata; ONNX-only envs (e.g. the NPU venv) have no torch
        import torch

        n_threads = torch.get_num_threads()
    except ImportError:
        n_threads = getattr(segmenter, "threads", None) or 0

    info = probe(video, max_frames, long_side)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    frames = read_frames(video, max_frames, long_side)
    first = next(frames)
    segmenter.warmup(first)  # first calls pay graph/alloc setup; keep them out of timings

    masks, ms = [], []
    for i, f in enumerate(_chain(first, frames)):
        r = segmenter(f)
        masks.append(r.mask)
        ms.append(r.ms)
        if log_every and i % log_every == 0:
            print(f"[{segmenter.name}] frame {i}/{info.num_frames}  {r.ms:.0f} ms")

    meta = CacheMeta(
        model=segmenter.name,
        video=str(video),
        fps=info.fps,
        width=first.shape[1],
        height=first.shape[0],
        num_frames=len(masks),
        long_side=long_side,
        torch_threads=n_threads,
        machine=f"{platform.processor() or platform.machine()} / {platform.system()}",
    )
    out = cache_path(run_dir, segmenter.name)
    np.savez_compressed(
        out, masks=pack(np.stack(masks)), ms=np.asarray(ms), meta=json.dumps(asdict(meta))
    )
    return out


def _chain(first, rest):
    yield first
    yield from rest


@dataclass
class MaskCache:
    masks: np.ndarray  # (T, H, W) bool
    ms: np.ndarray  # (T,) per-frame latency
    meta: CacheMeta

    @classmethod
    def load(cls, path: Path) -> "MaskCache":
        z = np.load(path)
        meta = CacheMeta(**json.loads(str(z["meta"])))
        return cls(unpack(z["masks"], meta.width), z["ms"], meta)

    @property
    def median_ms(self) -> float:
        return float(np.median(self.ms))
