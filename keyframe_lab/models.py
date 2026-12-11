"""Person segmenters. Each call returns the union of all person instances as one HxW bool mask."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

PERSON_CLASS = 0  # COCO
TARGETS = {
    "person": 0,
    "car": 2,
    "cat": 15,
    "dog": 16,
    "ball": 32,
    "bottle": 39,
    "cup": 41,
}  # COCO ids; ball = "sports ball"


@dataclass
class SegResult:
    mask: np.ndarray  # (H, W) bool, same size as the input frame
    ms: float  # wall-clock time of this call


class YoloPersonSegmenter:
    """Wraps an Ultralytics YOLO-seg model. Despite the name, `target="ball"` segments COCO
    sports balls instead (used for the soccer-ball demo and failure case).

    Assumptions (change here, they apply to heavy and tiny alike so only model size differs):
    - imgsz=640, conf=0.25, CPU, class filter = person.
    - retina_masks=True so masks come back at the frame's own resolution.
    - Instances are unioned. Stage 1-4 measure "person vs background", not per-instance.
    """

    def __init__(
        self,
        weights: str,
        imgsz: int = 640,
        conf: float = 0.25,
        device: str = "cpu",
        target: str = "person",
    ):
        from ultralytics import YOLO

        self.name = weights.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".pt")
        if imgsz != 640:  # cache files and cost-model keys carry the input size
            self.name += f"@{imgsz}"
        self.model = YOLO(weights, task="segment")
        self.imgsz, self.conf = imgsz, conf
        self.cls = TARGETS[target]
        self.dml = device == "dml"
        self.device = "cpu" if self.dml else device

    def _use_directml(self, frame: np.ndarray) -> None:
        """Swap Ultralytics' ONNX Runtime session for one on the DirectML provider (Windows,
        any DX12 GPU incl. the Radeon 860M iGPU). Needs an .onnx model exported at imgsz and
        `pip install onnxruntime-directml` in place of `onnxruntime`. Untested in the cloud:
        no DirectML there. Pre/post-processing stays Ultralytics', only the network moves."""
        import onnxruntime as ort

        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "DmlExecutionProvider missing: pip uninstall onnxruntime; pip install onnxruntime-directml"
            )
        self.model.predict(
            frame, imgsz=self.imgsz, device="cpu", verbose=False
        )  # builds predictor + backend
        backend = self.model.predictor.model.backend
        old = backend.session
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False  # required by the DirectML EP
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        backend.session = ort.InferenceSession(
            old._model_path, opts, providers=["DmlExecutionProvider", "CPUExecutionProvider"]
        )
        self.dml = False

    def warmup(self, frame: np.ndarray, n: int = 2) -> None:
        if self.dml:
            self._use_directml(frame)
        for _ in range(n):
            self(frame)

    def __call__(self, frame: np.ndarray) -> SegResult:
        t0 = time.perf_counter()
        r = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=[self.cls],
            retina_masks=True,
            device=self.device,
            verbose=False,
        )[0]
        h, w = frame.shape[:2]
        if r.masks is None or len(r.masks) == 0:
            mask = np.zeros((h, w), bool)
        else:
            m = r.masks.data.cpu().numpy() > 0.5  # (N, H, W)
            mask = m.any(axis=0)
            if mask.shape != (h, w):  # defensive; retina_masks should already match
                import cv2

                mask = cv2.resize(
                    mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
        return SegResult(mask, (time.perf_counter() - t0) * 1e3)
