"""Refiner on the NPU: INT8 QDQ copy of a RefinerLite ONNX, per-call latency on CPU (FP32, INT8)
and on the NPU (INT8, VitisAI EP through Windows ML), and how far INT8 moves its output.

    python scripts/refiner_npu.py models/refiner_lite_m288.onnx --calib runs/eff/refiner_train_m288.npz

Prints JSON. Run on an idle machine (.venv-npu).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keyframe_lab.ort_seg import make_session  # noqa: E402


def quantize(src: Path, X: np.ndarray) -> Path:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    dst = src.with_name(src.stem + "_int8.onnx")

    class R(CalibrationDataReader):
        def __init__(self):
            self.it = iter(X)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"x": x[None]}

    quantize_static(
        str(src),
        str(dst),
        R(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    return dst


def bench(sess, X, n=500):
    for x in X[:20]:
        sess.run(None, {"x": x[None]})
    ts = []
    for x in X[:n]:
        t0 = time.perf_counter()
        sess.run(None, {"x": x[None]})
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("--calib", required=True)
    a = p.parse_args()
    z = np.load(a.calib)
    X = z["X"].astype(np.float32) / 255
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    cal, test = X[idx[:200]], X[idx[200:900]]
    src = Path(a.onnx)
    q = quantize(src, cal)
    res = {"model": str(src), "int8": str(q)}
    s32 = make_session(str(src), "cpu", threads=1)
    s8c = make_session(str(q), "cpu", threads=1)
    s8n = make_session(str(q), "npu")
    res["providers_npu"] = s8n.get_providers()
    for name, s in (("cpu_fp32", s32), ("cpu_int8", s8c), ("npu_int8", s8n)):
        res[f"{name}_ms_p50"], res[f"{name}_ms_p95"] = bench(s, test)
    d32 = np.stack([s32.run(None, {"x": x[None]})[0] for x in test[:300]])
    d8 = np.stack([s8n.run(None, {"x": x[None]})[0] for x in test[:300]])
    res["npu_vs_fp32_delta_mae"] = float(np.abs(d32 - d8).mean())
    res["fp32_delta_mean_abs"] = float(np.abs(d32).mean())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
