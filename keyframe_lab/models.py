"""Person segmenters. Each call returns the union of all person instances as one HxW bool mask."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

PERSON_CLASS = 0  # COCO


@dataclass
class SegResult:
    mask: np.ndarray  # (H, W) bool, same size as the input frame
    ms: float  # wall-clock time of this call


class YoloPersonSegmenter:
    """Wraps an Ultralytics YOLO-seg model.

    Assumptions (change here, they apply to heavy and tiny alike so only model size differs):
    - imgsz=640, conf=0.25, CPU, class filter = person.
    - retina_masks=True so masks come back at the frame's own resolution.
    - Instances are unioned. Week 1-4 measure "person vs background", not per-instance.
    """

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.25, device: str = "cpu"):
        from ultralytics import YOLO

        self.name = weights.rsplit("/", 1)[-1].removesuffix(".pt")
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def warmup(self, frame: np.ndarray, n: int = 2) -> None:
        for _ in range(n):
            self(frame)

    def __call__(self, frame: np.ndarray) -> SegResult:
        t0 = time.perf_counter()
        r = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=[PERSON_CLASS],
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

                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        return SegResult(mask, (time.perf_counter() - t0) * 1e3)
