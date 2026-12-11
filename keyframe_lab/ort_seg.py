"""YOLO11-seg on ONNX Runtime, without Ultralytics or PyTorch at run time.

Why a separate wrapper: `models.YoloPersonSegmenter` keeps Ultralytics' pre/post-processing
and loads PyTorch, which costs ~1 GB of RSS and keeps CPU busy on every call. When the
network runs on the iGPU or NPU, that CPU-side overhead is what is left on the CPU, so it is
kept small here: letterbox in cv2, one session.run, then numpy for the person masks only.

Devices (ONNX Runtime execution providers):
  cpu  CPUExecutionProvider
  dml  DmlExecutionProvider, any DX12 GPU (Radeon 860M iGPU). `pip install onnxruntime-directml`.
  npu  VitisAIExecutionProvider, XDNA 2 NPU: Ryzen AI Software's conda env, or the provider
       Windows ML downloads (winml_eps.py; pip extra `npu`). Use `export_onnx.py --npu` models.
       FP32 model -> the EP compiles it to BF16. QDQ INT8 model (scripts/export_onnx.py
       --quantize) -> INT8 path. First session compiles and caches; that takes minutes.

Each call reports three timings so CPU work and accelerator work can be told apart:
pre_ms (letterbox, CPU), run_ms (session.run: device time plus transfers), post_ms (CPU).

Output matches models.YoloPersonSegmenter: the union of all instances of one COCO class as
an HxW bool mask at the frame's resolution (conf 0.25, NMS IoU 0.7, Ultralytics defaults).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import TARGETS, SegResult

DEVICES = ("cpu", "dml", "npu")


@dataclass
class OrtSegResult(SegResult):
    pre_ms: float = 0.0
    run_ms: float = 0.0
    post_ms: float = 0.0


def is_quantized(path: str) -> bool:
    import onnx

    m = onnx.load(path, load_external_data=False)
    return any(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in m.graph.node)


def make_session(path: str, device: str, threads: int | None = None, cache_dir: str | None = None):
    import onnxruntime as ort

    avail = ort.get_available_providers()
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    if device == "cpu":
        providers = ["CPUExecutionProvider"]
    elif device == "dml":
        if "DmlExecutionProvider" not in avail:
            raise RuntimeError(
                "DmlExecutionProvider missing: pip uninstall -y onnxruntime; pip install onnxruntime-directml"
            )
        opts.enable_mem_pattern = False  # required by the DirectML EP
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    elif device == "npu":
        cache_dir = str(Path(cache_dir or "runs/vitisai_cache").resolve())
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        # Which ops landed on the NPU vs fell back to CPU; read it after the first run.
        os.environ.setdefault(
            "XLNX_ONNX_EP_REPORT_FILE", str(Path(cache_dir) / f"{Path(path).stem}_report.json")
        )
        vai = {"cache_dir": cache_dir, "cache_key": Path(path).stem}
        if is_quantized(path):  # INT8 on STX/KRK: X2 backend, no xclbin
            vai |= {
                "enable_cache_file_io_in_mem": "0",
                "target": os.environ.get("KF_VAI_TARGET", "X2"),
            }
            vai["cache_key"] += "_" + vai["target"]
        if "VitisAIExecutionProvider" not in avail:
            # No Ryzen AI Software env: use the VitisAI EP that Windows ML downloads
            # (pip install onnxruntime-windowsml wasdk-Microsoft.Windows.AI.MachineLearning[all]).
            sess = _winml_npu_session(path, opts, vai)
            if sess is not None:
                return sess
            raise RuntimeError(
                "VitisAIExecutionProvider missing: use the Ryzen AI conda env or the Windows ML venv (see README)"
            )
        providers = [("VitisAIExecutionProvider", vai), "CPUExecutionProvider"]
    else:
        raise ValueError(f"device must be one of {DEVICES}")
    names = [p if isinstance(p, str) else p[0] for p in providers]
    popts = [{} if isinstance(p, str) else p[1] for p in providers]
    return ort.InferenceSession(path, opts, providers=names, provider_options=popts)


def _winml_npu_session(path: str, opts, vai: dict):
    """VitisAI EP as a Windows ML plugin EP (ORT >= 1.23). None if Windows ML isn't installed."""
    import onnxruntime as ort

    if not hasattr(ort, "get_ep_devices"):
        return None
    devs = [d for d in ort.get_ep_devices() if d.ep_name == "VitisAIExecutionProvider"]
    if not devs:
        try:
            from .winml_eps import register_winml_eps

            register_winml_eps()
        except Exception as e:  # winui3 / wasdk packages missing, or no NPU EP in the catalog
            print(f"[ort_seg] Windows ML EP registration failed: {e}")
            return None
        devs = [d for d in ort.get_ep_devices() if d.ep_name == "VitisAIExecutionProvider"]
    devs = [d for d in devs if d.device.type == ort.OrtHardwareDeviceType.NPU] or devs
    if not devs:
        return None
    opts.add_provider_for_devices(devs[:1], vai)
    return ort.InferenceSession(path, opts)


def letterbox(frame: np.ndarray, hw: tuple[int, int]):
    """Ultralytics-style letterbox: keep aspect, pad to hw with grey 114, centred.
    Returns (1,3,H,W) float32 RGB in [0,1], scale, (pad_left, pad_top)."""
    h0, w0 = frame.shape[:2]
    H, W = hw
    r = min(H / h0, W / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    img = (
        cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if (nw, nh) != (w0, h0)
        else frame
    )
    left, top = int(round((W - nw) / 2 - 0.1)), int(round((H - nh) / 2 - 0.1))
    img = cv2.copyMakeBorder(
        img, top, H - nh - top, left, W - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    x = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)  # NCHW float32 RGB
    return x, r, (left, top)


def person_mask(
    out0: np.ndarray,
    protos: np.ndarray,
    frame_hw,
    in_hw,
    r,
    pad,
    cls: int,
    conf: float = 0.25,
    iou_thr: float = 0.7,
) -> np.ndarray:
    """out0: (1, 4+nc+nm, N) raw head output (cx, cy, w, h in input pixels, class scores,
    mask coefficients). protos: (1, nm, mh, mw). Returns the union of all kept instances of
    `cls` as a bool mask of size frame_hw."""
    h0, w0 = frame_hw
    nm, mh, mw = protos.shape[1:]
    p = out0[0]
    nc = p.shape[0] - 4 - nm
    scores = p[4 + cls]
    keep = scores > conf
    if not keep.any():
        return np.zeros((h0, w0), bool)
    boxes = p[:4, keep].T  # cx cy w h
    sc = scores[keep]
    coef = p[4 + nc :, keep].T  # (K, nm)
    # Ultralytics only keeps a box under the class its score is highest for
    best = p[4 : 4 + nc, keep].argmax(0) == cls
    boxes, sc, coef = boxes[best], sc[best], coef[best]
    if not len(sc):
        return np.zeros((h0, w0), bool)
    xywh = np.c_[
        boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 2], boxes[:, 3]
    ]
    idx = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), sc.tolist(), conf, iou_thr), dtype=int).reshape(
        -1
    )
    xywh, coef = xywh[idx], coef[idx]
    logits = (coef @ protos[0].reshape(nm, -1)).reshape(-1, mh, mw)  # (K, mh, mw), >0 = inside
    # Decode each instance at frame resolution inside its own box only (Ultralytics'
    # retina_masks path: upsample, then crop to the box in frame pixels). Cropping on the
    # 4x-coarser proto grid instead shaves small people's edges and costs ~5 IoU points.
    sx, sy = mw / in_hw[1], mh / in_hw[0]
    left, top = pad
    out = np.zeros((h0, w0), bool)
    for lg, (x, y, w, h) in zip(logits, xywh):
        fx0, fy0 = (x - left) / r, (y - top) / r  # box in frame pixels
        fx1, fy1 = (x + w - left) / r, (y + h - top) / r
        X0, Y0 = max(int(np.floor(fx0)), 0), max(int(np.floor(fy0)), 0)
        X1, Y1 = min(int(np.ceil(fx1)), w0), min(int(np.ceil(fy1)), h0)
        if X1 <= X0 or Y1 <= Y0:
            continue
        # frame pixel (X, Y) centre -> proto coords: ((X + .5) * r + left) * sx - .5
        M = np.float32(
            [
                [r * sx, 0, ((X0 + 0.5) * r + left) * sx - 0.5],
                [0, r * sy, ((Y0 + 0.5) * r + top) * sy - 0.5],
            ]
        )
        roi = cv2.warpAffine(
            lg.astype(np.float32),
            M,
            (X1 - X0, Y1 - Y0),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        xs = np.arange(X0, X1) + 0.5
        ys = np.arange(Y0, Y1) + 0.5
        inside = (
            (roi > 0) & ((xs >= fx0) & (xs < fx1))[None, :] & ((ys >= fy0) & (ys < fy1))[:, None]
        )
        out[Y0:Y1, X0:X1] |= inside
    return out


class OrtSegmenter:
    """Callable like YoloPersonSegmenter: seg(frame) -> OrtSegResult."""

    def __init__(
        self,
        path: str,
        device: str = "cpu",
        target: str = "person",
        conf: float = 0.25,
        threads: int | None = None,
        cache_dir: str | None = None,
    ):
        self.path, self.device = path, device
        self.name = f"{Path(path).stem}@{device}"
        self.cls, self.conf = TARGETS[target], conf
        t0 = time.perf_counter()
        self.sess = make_session(path, device, threads, cache_dir)
        self.load_s = time.perf_counter() - t0  # NPU: includes compile on first run of a model
        self.providers = self.sess.get_providers()
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.in_hw = tuple(int(d) for d in inp.shape[2:])
        if not all(isinstance(d, int) and d > 0 for d in inp.shape[2:]):
            raise ValueError(f"{path}: dynamic input shape {inp.shape}; export with a fixed imgsz")

    def warmup(self, frame: np.ndarray, n: int = 3) -> None:
        for _ in range(n):
            self(frame)

    def __call__(self, frame: np.ndarray) -> OrtSegResult:
        t0 = time.perf_counter()
        x, r, pad = letterbox(frame, self.in_hw)
        t1 = time.perf_counter()
        out0, protos = self.sess.run(None, {self.input_name: x})[:2]
        t2 = time.perf_counter()
        mask = person_mask(out0, protos, frame.shape[:2], self.in_hw, r, pad, self.cls, self.conf)
        t3 = time.perf_counter()
        return OrtSegResult(
            mask, (t3 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3
        )
