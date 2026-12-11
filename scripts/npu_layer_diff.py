"""Find where an INT8 QDQ model goes wrong on the NPU: run it on the CPU and on the NPU and
compare each YOLO block's quantized output (correlation, mean abs difference in int8 steps).

    python scripts/npu_layer_diff.py weights/yolo11m-seg_384x640_int8.onnx --clip data/DAVIS/JPEGImages/480p/shooting

On YOLO11m-seg with the VitisAI EP from Windows ML (driver 32.0.201), blocks 0-9 match
(corr > 0.998) and model.10 (C2PSA attention) drops to 0.51; everything after inherits it.
That is why `export_onnx.py --npu` keeps the attention block in float.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keyframe_lab.ort_seg import letterbox, make_session  # noqa: E402
from keyframe_lab.video import load_frames  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--clip", default="data/DAVIS/JPEGImages/480p/shooting")
p.add_argument("--frame", type=int, default=20)
a = p.parse_args()
ort.set_default_logger_severity(3)

m = onnx.load(a.model)
last = {}
for n in m.graph.node:  # last QuantizeLinear output of each /model.<i>/ block
    if n.op_type == "QuantizeLinear" and n.input[0].startswith("/model."):
        last[n.input[0].split("/")[1]] = n.output[0]
names = [last[k] for k in sorted(last, key=lambda s: int(s.split(".")[1]))]
for nm in names:
    m.graph.output.append(onnx.helper.make_tensor_value_info(nm, onnx.TensorProto.UINT8, None))
dbg = str(Path(a.model).with_name(Path(a.model).stem + "_dbg.onnx"))
onnx.save(m, dbg)

hw = tuple(
    int(d)
    for d in ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    .get_inputs()[0]
    .shape[2:]
)
x = letterbox(load_frames(a.clip)[a.frame], hw)[0]
cpu, npu = make_session(dbg, "cpu"), make_session(dbg, "npu")
inp = cpu.get_inputs()[0].name
for nm, c, n in zip(names, cpu.run(names, {inp: x}), npu.run(names, {inp: x})):
    c, n = c.astype(np.float32).ravel(), n.astype(np.float32).ravel()
    print(
        f"{nm.split('/')[1]:9s} corr {np.corrcoef(c, n)[0, 1]:.4f}  mean |diff| {np.abs(c - n).mean():.2f}"
    )
