"""Export YOLO11-seg models to ONNX for the iGPU / NPU heavy worker (scripts/run_accel.py).

    # FP32 ONNX, fixed 640x640 input: runs on cpu, dml (iGPU) and npu (EP compiles to BF16)
    python scripts/export_onnx.py --models x l m

    # DAVIS frames are 854x480: a 384x640 input does ~40% less work than 640x640 and loses no
    # pixels (480p letterboxes to 360 rows either way). Fixed shapes only; the NPU needs them.
    python scripts/export_onnx.py --models x l m --imgsz 384 640

    # + INT8 QDQ copies, calibrated on real frames (CPU)
    python scripts/export_onnx.py --models x l m --quantize --calib data/DAVIS/JPEGImages/480p/dance-twirl

    # NPU-safe INT8 (per-channel, attention + proto upsample in float): weights/*_int8_npu.onnx
    python scripts/export_onnx.py --models m --imgsz 384 640 --quantize --npu --calib data/DAVIS/JPEGImages/480p/dance-twirl

    # The same network with less CPU work per call (scripts/fast_upsample.py): the mask upsampling
    # runs on the NPU, and boxes are decoded only for candidates: weights/*_int8_npu_lean.onnx
    python scripts/export_onnx.py --models m --imgsz 288 512 --quantize --npu-lean --calib data/DAVIS/JPEGImages/480p/dance-twirl

Outputs go to --out (default weights/): yolo11x-seg.onnx, yolo11x-seg_384x640.onnx,
yolo11x-seg_int8.onnx, ... Export needs ultralytics + torch (any env). Quantization uses AMD
Quark (XINT8, power-of-two scales, the Ryzen AI default for CNNs) when it is importable,
which it is inside the Ryzen AI Software conda env; otherwise ONNX Runtime's static QDQ
quantizer (U8 activations / S8 weights), which the VitisAI EP also accepts but is usually a
bit less accurate on the NPU. Check the int8 model's IoU with run_accel.py before trusting it.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def export(size: str, imgsz: list[int], out: Path, opset: int) -> Path:
    import tempfile

    from ultralytics import YOLO

    pt = out / f"yolo11{size}-seg.pt"
    if not pt.exists():  # Ultralytics downloads known weights into the cwd
        YOLO(f"yolo11{size}-seg.pt")
        shutil.move(f"yolo11{size}-seg.pt", pt)
    hw = imgsz * 2 if len(imgsz) == 1 else imgsz
    suffix = "" if hw == [640, 640] else f"_{hw[0]}x{hw[1]}"
    dst = out / f"yolo11{size}-seg{suffix}.onnx"
    with (
        tempfile.TemporaryDirectory() as tmp
    ):  # export lands beside the .pt; keep other sizes intact
        src = Path(tmp) / pt.name
        shutil.copy(pt, src)
        produced = YOLO(str(src)).export(
            format="onnx", imgsz=hw, opset=opset, simplify=True, dynamic=False, half=False
        )
        shutil.move(str(produced), dst)
    print("exported", dst)
    return dst


class Calib:
    """ONNX Runtime CalibrationDataReader over letterboxed frames (Quark accepts the same)."""

    def __init__(self, onnx_path: Path, source: str, n: int):
        import onnxruntime as ort

        from keyframe_lab.ort_seg import letterbox
        from keyframe_lab.video import read_frames

        inp = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).get_inputs()[
            0
        ]
        hw = tuple(inp.shape[2:])
        frames = list(read_frames(source))
        pick = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(
            int
        )  # spread over the clip
        self.data = [{inp.name: letterbox(frames[i], hw)[0]} for i in pick]
        self.it = iter(self.data)

    def get_next(self):
        return next(self.it, None)

    def rewind(self):
        self.it = iter(self.data)


def decode_tail(fp32: Path) -> list[str]:
    """Nodes of the Detect/Segment head that decode boxes and scores (DFL, sigmoid, concat of
    boxes in pixels with scores in [0, 1]). Quantizing these to one int8 scale zeroes every
    class score, so they stay float; the head's convs (deeper names) are still quantized."""
    import onnx

    g = onnx.load(str(fp32), load_external_data=False).graph
    head = max(
        int(n.name.split("/")[1].split(".")[1]) for n in g.node if n.name.startswith("/model.")
    )
    pre = f"/model.{head}/"
    return [
        n.name
        for n in g.node
        if n.name.startswith(pre) and (n.name.count("/") == 2 or n.name.startswith(pre + "dfl/"))
    ]


def npu_float_prefixes(fp32: Path) -> tuple[str, ...]:
    """Blocks that the VitisAI NPU EP (Windows ML, X2 backend, driver 32.0.201) gets wrong in INT8,
    found by comparing per-block outputs with ONNX Runtime CPU on the same QDQ model:
    - the C2PSA attention block (model.10 in YOLO11): output correlation with CPU drops to 0.51 and
      every later block inherits it; NPU masks lose ~0.06 DAVIS IoU (0.36 vs 0.68 on hard clips);
    - the mask-prototype upsample (ConvTranspose): memtile overflow, protos output correlation 0.10.
    Both are small (20x12 and 48x80 maps), so running them in float on the CPU costs ~2 ms."""
    import onnx

    g = onnx.load(str(fp32), load_external_data=False).graph
    attn = sorted(
        {
            n.name.split("/")[1]
            for n in g.node
            if "/attn/" in n.name and n.name.startswith("/model.")
        }
    )
    head = max(
        int(n.name.split("/")[1].split(".")[1]) for n in g.node if n.name.startswith("/model.")
    )
    return tuple(f"/{b}/" for b in attn) + (f"/model.{head}/proto/upsample/",)


def quantize(
    fp32: Path, calib_src: str, n: int, float_prefixes=(), tag: str = "", per_channel: bool = False
) -> Path:
    """float_prefixes: node-name prefixes kept in float as well (e.g. "/model.23/proto/"); on the
    NPU the INT8 EP only takes QDQ nodes, so those run on the CPU."""
    import onnx

    dst = fp32.with_name(fp32.stem + "_int8" + tag + ".onnx")
    reader = Calib(fp32, calib_src, n)
    exclude = decode_tail(fp32)
    if float_prefixes:
        g = onnx.load(str(fp32), load_external_data=False).graph
        exclude += [nd.name for nd in g.node if nd.name.startswith(tuple(float_prefixes))]
    try:
        from quark.onnx import ModelQuantizer
    except ImportError:
        ModelQuantizer = None
    if ModelQuantizer is not None:
        try:  # Quark >= 0.10
            from quark.onnx import QConfig

            cfg = QConfig.get_default_config("XINT8")
        except ImportError:  # older Quark (Ryzen AI 1.4-1.6)
            from quark.onnx.quantization.config import Config, get_default_config

            cfg = Config(global_quant_config=get_default_config("XINT8"))
        # same exclusion as below; the attribute name has moved between Quark releases
        qc = getattr(cfg, "global_quant_config", cfg)
        for attr in ("nodes_to_exclude", "exclude_nodes"):
            if hasattr(qc, attr):
                setattr(qc, attr, list(getattr(qc, attr) or []) + exclude)
                break
        else:
            print("warning: could not tell Quark to keep the decode tail in float; check int8 IoU")
        ModelQuantizer(cfg).quantize_model(str(fp32), str(dst), reader)
        print("quantized (Quark XINT8)", dst)
        return dst
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class R(CalibrationDataReader):
        def get_next(self):
            return reader.get_next()

    pre = fp32.with_name(fp32.stem + "_pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(
        str(pre),
        str(dst),
        R(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        nodes_to_exclude=exclude,
    )
    pre.unlink()
    print("quantized (onnxruntime QDQ U8S8; Quark not found)", dst)
    return dst


def quantize_npu_lean(fp32: Path, calib_src: str, n: int) -> Path:
    """NPU-safe INT8 with the mask upsampling on the NPU and no box decoding in the graph. The
    upsampling is rewritten in floating point, where that is exact, so the only new rounding is
    INT8 on that one layer (per channel)."""
    import tempfile

    import onnx

    from fast_upsample import cut_decode, rewrite

    model = onnx.load(str(fp32))
    if not rewrite(model):
        raise SystemExit(f"{fp32}: no proto upsample to rewrite")
    onnx.checker.check_model(model)
    keep = tuple(p for p in npu_float_prefixes(fp32) if "/proto/upsample/" not in p)
    dst = fp32.with_name(fp32.stem + "_int8_npu_lean.onnx")
    with tempfile.TemporaryDirectory() as tmp:
        ps = Path(tmp) / f"{fp32.stem}.onnx"
        onnx.save(model, str(ps))
        model = onnx.load(str(quantize(ps, calib_src, n, keep, "_npu", per_channel=True)))
        cut_decode(model)
        onnx.checker.check_model(model)
        onnx.save(model, str(dst))
    print("wrote", dst)
    return dst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["x", "l", "m"], help="YOLO11 sizes: n s m l x")
    p.add_argument(
        "--imgsz", type=int, nargs="+", default=[640], help="640, or H W such as 384 640"
    )
    p.add_argument("--out", default="weights")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument(
        "--quantize", action="store_true", help="also write an INT8 QDQ copy for the NPU"
    )
    p.add_argument(
        "--calib", help="clip or image folder for INT8 calibration (required with --quantize)"
    )
    p.add_argument("--calib-n", type=int, default=100)
    p.add_argument(
        "--npu",
        action="store_true",
        help="NPU-safe INT8 (writes *_int8_npu.onnx): per-channel weights, and the attention block and "
        "proto upsample kept in float (see npu_float_prefixes). Plain INT8 loses accuracy on the NPU",
    )
    p.add_argument(
        "--npu-lean",
        action="store_true",
        help="like --npu, but the proto upsample is rewritten as Conv + DepthToSpace, which the NPU "
        "runs correctly in INT8, and the box decoding is left to keyframe_lab.ort_seg "
        "(writes *_int8_npu_lean.onnx)",
    )
    p.add_argument(
        "--reuse", action="store_true", help="quantize the FP32 ONNX files already in --out"
    )
    a = p.parse_args()
    if a.npu and a.npu_lean:
        p.error("choose --npu or --npu-lean")
    if a.quantize and not a.calib:
        p.error("--quantize needs --calib")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in a.models:
        if a.reuse:
            hw = a.imgsz * 2 if len(a.imgsz) == 1 else a.imgsz
            suffix = "" if hw == [640, 640] else f"_{hw[0]}x{hw[1]}"
            f = out / f"yolo11{s}-seg{suffix}.onnx"
        else:
            f = export(s, a.imgsz, out, a.opset)
        if a.quantize:
            if a.npu_lean:
                quantize_npu_lean(f, a.calib, a.calib_n)
            elif a.npu:
                quantize(f, a.calib, a.calib_n, npu_float_prefixes(f), "_npu", per_channel=True)
            else:
                quantize(f, a.calib, a.calib_n)


if __name__ == "__main__":
    main()
