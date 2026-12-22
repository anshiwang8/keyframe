"""scripts/fast_upsample.py: the rewritten upsampling computes the same function."""

import sys
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ReferenceEvaluator = pytest.importorskip("onnx.reference").ReferenceEvaluator
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from fast_upsample import cut_decode, rewrite  # noqa: E402


def model(c_in=6, c_out=10, k=2, bias=True, **attrs):
    rng = np.random.default_rng(0)
    init = [numpy_helper.from_array(rng.normal(size=(c_in, c_out, k, k)).astype(np.float32), "w")]
    if bias:
        init.append(numpy_helper.from_array(rng.normal(size=c_out).astype(np.float32), "b"))
    attrs = {"kernel_shape": [k, k], "strides": [k, k], **attrs}
    node = helper.make_node(
        "ConvTranspose", ["x", *(t.name for t in init)], ["up"], name="up", **attrs
    )
    relu = helper.make_node("Relu", ["up"], ["y"])
    value = [
        helper.make_tensor_value_info(n, TensorProto.FLOAT, ["n", "c", "h", "w"])
        if n == "y"
        else helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, c_in, 5, 7])
        for n in ("x", "y")
    ]
    graph = helper.make_graph([node, relu], "g", value[:1], value[1:], init)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def run(m):
    x = np.random.default_rng(1).normal(size=(1, 6, 5, 7)).astype(np.float32)
    return ReferenceEvaluator(m).run(None, {"x": x})[0]


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("groups", [64, 10, 4, 1])
def test_same_output_for_any_channel_grouping(bias, groups):
    m = model(bias=bias)
    want = run(m)
    assert rewrite(m, max_channels=groups) == 1
    onnx.checker.check_model(m)
    kinds = [n.op_type for n in m.graph.node]
    assert "ConvTranspose" not in kinds and kinds.count("DepthToSpace") == -(-10 // groups)
    assert ("Concat" in kinds) == (groups < 10)
    assert {t.name for t in m.graph.initializer}.isdisjoint({"w", "b"})
    np.testing.assert_allclose(run(m), want, atol=1e-5)


@pytest.mark.parametrize("attrs", [dict(strides=[1, 1]), dict(pads=[1, 1, 1, 1])])
def test_overlapping_or_padded_layers_are_left_alone(attrs):
    m = model(**attrs)
    assert rewrite(m) == 0 and m.graph.node[0].op_type == "ConvTranspose"


def head_graph(n=21, nc=5, nm=3):
    """The end of a YOLO-seg export: three raw tensors, decoding, one Concat, prototypes."""
    f = TensorProto.FLOAT
    node = helper.make_node
    nodes = [
        node("Split", ["x", "split"], ["dist", "logits", "coef"], name="/m/split", axis=1),
        node("Reshape", ["dist", "s1"], ["r"], name="/m/dfl/Reshape"),
        node("Softmax", ["r"], ["sm"], name="/m/dfl/Softmax", axis=2),
        node("ReduceSum", ["sm", "ax"], ["box"], name="/m/dfl/sum", keepdims=0),
        node("Sigmoid", ["logits"], ["scores"], name="/m/Sigmoid"),
        node("Concat", ["box", "scores", "coef"], ["output0"], name="/m/Concat", axis=1),
        node("Relu", ["p"], ["output1"], name="/m/proto"),
    ]
    init = [
        numpy_helper.from_array(np.array(v, np.int64), k)
        for k, v in dict(split=[64, nc, nm], s1=[1, 4, 16, n], ax=[2]).items()
    ]
    info = helper.make_tensor_value_info
    graph = helper.make_graph(
        nodes,
        "g",
        [info("x", f, [1, 64 + nc + nm, n]), info("p", f, [1, nm, 4, 6])],
        [info("output0", f, [1, 4 + nc + nm, n]), info("output1", f, [1, nm, 4, 6])],
        init,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_cut_decode_returns_the_raw_head():
    m = head_graph()
    cut_decode(m)
    onnx.checker.check_model(m, full_check=True)
    assert [o.name for o in m.graph.output] == ["dist", "logits", "coef", "output1"]
    assert {n.op_type for n in m.graph.node} == {"Split", "Relu"}
    rng = np.random.default_rng(0)
    x, p = (rng.normal(size=s).astype(np.float32) for s in ((1, 72, 21), (1, 3, 4, 6)))
    out = ReferenceEvaluator(m).run(None, {"x": x, "p": p})
    np.testing.assert_array_equal(np.concatenate(out[:3], axis=1), x)
    with pytest.raises(ValueError):
        cut_decode(model())
