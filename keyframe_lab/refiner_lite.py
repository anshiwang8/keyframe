"""A cheaper refiner for the lean pipeline.

Differences from Stage 4's refiner (refiner.py), each one a cost cut:

- No forward-backward confidence input, so no second (reverse) flow call per frame. Input is
  only the RGB frame and the warped soft mask: 4 channels.
- Runs on the ROI crop (mask bounding box + margin) resized to `size` x `size` (default 96),
  not the whole frame at 256.
- Narrower U-Net: widths (8, 12, 20), about 15k parameters instead of 118k.
- Output only counts in the mask's edge band: the logit correction is zeroed elsewhere, so
  the interior and the background are never touched, and the network only has to learn to
  move edges.

refined = sigmoid(logit(warped) + band * upsample(delta)), inside the crop; unchanged outside.

Runs with PyTorch, or with ONNX Runtime after `export_onnx` (smaller per-call overhead).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import scratch
from .lean import roi_box

EPS = 1e-3


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


WIDTHS = (8, 12, 20)
_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def crop_input(frame, soft, size, frac=0.1, px=8):
    """-> (x (4, size, size) float32, band (size, size) float32, box) or None if the mask is empty."""
    box = roi_box(soft > 0.5, frac, px)
    if box is None:
        return None
    y0, y1, x0, x1 = box
    rgb = cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    m = cv2.resize(soft[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    mb = (m > 0.5).astype(np.uint8)
    band = (cv2.dilate(mb, _K, iterations=3) - cv2.erode(mb, _K, iterations=3)).astype(np.float32)
    x = np.concatenate([rgb[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255, m[None]])
    return x, band, box


class RefinerLite:
    def __init__(self, net, size: int = 96):
        self.net, self.size = (net.eval() if net is not None else None), size
        self._ort = None

    @classmethod
    def new(cls, size=96, widths=WIDTHS):
        from .refiner import TinyUNet

        return cls(TinyUNet(c_in=4, w=widths), size)

    @classmethod
    def load(cls, path, onnx: bool = False) -> "RefinerLite":
        """onnx=True: ONNX Runtime only, PyTorch is never imported (saves ~500 MB of RSS)."""
        if onnx:
            meta = json.loads(Path(path).with_suffix(".json").read_text())
            r = cls(None, meta["size"])
            r.use_onnx(Path(path).with_suffix(".onnx"))
            return r
        import torch

        from .refiner import TinyUNet

        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = TinyUNet(c_in=4, w=tuple(ck["widths"]))
        net.load_state_dict(ck["state"])
        return cls(net, ck["size"])

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        widths = (
            self.net.e1[0].out_channels,
            self.net.e2[0].out_channels,
            self.net.e3[0].out_channels,
        )
        import torch

        torch.save({"state": self.net.state_dict(), "size": self.size, "widths": widths}, path)

    def export_onnx(self, path):
        import torch

        Path(path).with_suffix(".json").write_text(
            json.dumps({"size": self.size, "params": self.params})
        )
        x = torch.zeros(1, 4, self.size, self.size)
        torch.onnx.export(
            self.net.eval(),
            x,
            str(path),
            input_names=["x"],
            output_names=["delta"],
            opset_version=17,
            dynamo=False,
        )

    def use_onnx(self, path, threads: int = 1):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self._ort = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])

    @property
    def params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def delta(self, x: np.ndarray) -> np.ndarray:
        if self._ort is not None:
            return self._ort.run(None, {"x": x[None]})[0][0, 0]
        import torch

        with torch.inference_mode():
            return self.net(torch.from_numpy(x)[None])[0, 0].numpy()

    def __call__(self, frame, soft) -> np.ndarray:
        r = crop_input(frame, soft, self.size)
        if r is None:
            return soft
        x, band, (y0, y1, x0, x1) = r
        d = self.delta(x) * band
        size = scratch.take((y1 - y0, x1 - x0))
        d = cv2.resize(d, size.shape[::-1], size, interpolation=cv2.INTER_LINEAR)
        out = scratch.copy(soft)
        c = out[y0:y1, x0:x1]
        nz = d != 0
        # sigmoid(logit(p) + d) without the logarithm
        p = np.clip(c[nz], EPS, 1 - EPS)
        odds = p * np.exp(d[nz])
        c[nz] = odds / (1 - p + odds)
        return out

    def timed(self, frame, soft):
        t0 = time.perf_counter()
        out = self(frame, soft)
        return out, (time.perf_counter() - t0) * 1e3
