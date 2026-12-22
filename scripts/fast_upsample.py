"""Two exact graph changes that take CPU work out of a YOLO-seg call on the NPU.

1. `rewrite`: the mask-prototype upsampling runs on the NPU instead of the CPU.
2. `cut_decode`: boxes are decoded for the few candidates that pass the score threshold
   (keyframe_lab.ort_seg.sparse_head), not for every anchor.

Upsampling.

`proto.upsample` is a ConvTranspose with a 2x2 kernel and stride 2. The VitisAI NPU backend
garbles that operator (docs/npu/README.md), so the NPU exports kept it in floating point on
the CPU, where it was the largest single CPU cost of a detector call. With kernel = stride the
output blocks do not overlap, so the layer is exactly

    1x1 Conv from C to 4C channels, then DepthToSpace (pixel shuffle)

with the same weights in another order. Both operators run on the NPU. DepthToSpace overflows
an NPU memory tile at 1024 channels (YOLO11m), so the layer is split into groups of at most
64 output channels that are concatenated again, which is also exact.

Rewrite the floating-point export *before* quantizing it (scripts/export_onnx.py --npu-lean
does both). Nothing is retrained: in floating point the outputs are identical.
"""

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _eligible(node, init):
    if node.op_type != "ConvTranspose" or node.input[1] not in init:
        return None
    at = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    w = numpy_helper.to_array(init[node.input[1]])  # (C_in, C_out, k, k)
    if w.ndim != 4 or w.shape[2] != w.shape[3]:
        return None
    k = w.shape[2]
    plain = (
        list(at.get("strides", [1, 1])) == [k, k]
        and at.get("group", 1) == 1
        and not any(at.get("pads", [0]))
        and not any(at.get("output_padding", [0]))
        and all(d == 1 for d in at.get("dilations", [1]))
        and at.get("auto_pad", b"NOTSET") in (b"NOTSET", b"VALID")
        and "output_shape" not in at
    )
    return w if plain else None


def rewrite(model, max_channels=64):
    """Replace every eligible ConvTranspose in place. Returns how many were replaced."""
    graph = model.graph
    init = {t.name: t for t in graph.initializer}
    count = 0
    for i, node in enumerate(list(graph.node)):
        w = _eligible(node, init)
        if w is None:
            continue
        k, c_out = w.shape[2], w.shape[1]
        bias = None
        if len(node.input) > 2 and node.input[2]:
            bias = numpy_helper.to_array(init[node.input[2]])
        base = node.name or f"convtranspose_{i}"
        new, parts = [], []
        for g, c0 in enumerate(range(0, c_out, max_channels)):
            part = w[:, c0 : c0 + max_channels]
            n = part.shape[1]
            # out[c, k*y + a, k*x + b] = sum_i w[i, c, a, b] * in[i, y, x]
            # DepthToSpace (DCR) reads channel (a*k + b) * n + c for that pixel.
            conv_w = np.ascontiguousarray(part.transpose(2, 3, 1, 0).reshape(k * k * n, -1, 1, 1))
            names = [f"{base}_w{g}"]
            graph.initializer.append(numpy_helper.from_array(conv_w, names[0]))
            if bias is not None:
                names.append(f"{base}_b{g}")
                tiled = np.tile(bias[c0 : c0 + max_channels], k * k)
                graph.initializer.append(numpy_helper.from_array(tiled, names[1]))
            new.append(
                helper.make_node(
                    "Conv",
                    [node.input[0], *names],
                    [f"{base}_blocks{g}"],
                    name=f"{base}_conv{g}",
                    kernel_shape=[1, 1],
                    strides=[1, 1],  # defaults, but the VitisAI compiler requires them
                    pads=[0, 0, 0, 0],
                    dilations=[1, 1],
                    group=1,
                )
            )
            parts.append(f"{base}_part{g}")
            new.append(
                helper.make_node(
                    "DepthToSpace",
                    [f"{base}_blocks{g}"],
                    [parts[-1]],
                    name=f"{base}_shuffle{g}",
                    blocksize=k,
                    mode="DCR",
                )
            )
        if len(parts) == 1:
            new[-1].output[0] = node.output[0]
        else:
            new.append(
                helper.make_node("Concat", parts, [node.output[0]], name=f"{base}_concat", axis=1)
            )
        at_index = list(graph.node).index(node)
        graph.node.remove(node)
        for j, n in enumerate(new):
            graph.node.insert(at_index + j, n)
        count += 1
    used = {name for n in graph.node for name in n.input}
    for t in [t for t in graph.initializer if t.name not in used]:
        graph.initializer.remove(t)
    return count


def cut_decode(model):
    """End the graph before the box decoding. New outputs: box distributions (1, 64, N), class
    logits (1, nc, N), mask coefficients (1, nm, N) and the mask prototypes."""
    graph = model.graph
    made = {o: n for n in graph.node for o in n.output}
    concat = made[graph.output[0].name]
    if concat.op_type != "Concat" or len(concat.input) != 3:
        raise ValueError("unexpected head: the first output is not a 3-way Concat")
    sigmoid = made[concat.input[1]]
    if sigmoid.op_type != "Sigmoid":
        raise ValueError("unexpected head: class scores do not come from a Sigmoid")
    dfl = [n for n in graph.node if "/dfl/" in n.name and n.op_type == "Reshape"]
    dfl = [n for n in dfl if "/dfl/" not in made[n.input[0]].name]
    if len(dfl) != 1:
        raise ValueError("unexpected head: cannot find the box distributions")
    protos = graph.output[1]
    names = [dfl[0].input[0], sigmoid.input[0], concat.input[2]]
    keep, stack = set(), [*names, protos.name]
    while stack:
        node = made.get(stack.pop())
        if node is not None and id(node) not in keep:
            keep.add(id(node))
            stack += node.input
    for node in [n for n in graph.node if id(n) not in keep]:
        graph.node.remove(node)
    used = {name for n in graph.node for name in n.input}
    for t in [t for t in graph.initializer if t.name not in used]:
        graph.initializer.remove(t)
    dims = [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim]
    coef = protos.type.tensor_type.shape.dim[1].dim_value
    sizes = (64, dims[1] - 4 - coef, coef)
    del graph.output[:]
    for name, c in zip(names, sizes):
        graph.output.append(
            helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, c, dims[2]])
        )
    graph.output.append(protos)
