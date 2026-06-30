#!/usr/bin/env python3
"""Task 102 minimal rebuild: fill enclosed SQUARE holes with color 2.

Rule (verified 267/267 in numpy): the grid has rectangular wall outlines
(color 5) on background 0. A maximal axis-aligned block of 0s that is
(a) not touching the grid border, (b) a perfect filled rectangle, and
(c) square (height == width) is recoloured to 2. Non-square enclosed holes
(4x3, L-shapes, 1x2, ...) and border-touching 0s stay 0; walls (5) unchanged.
Filled square sizes observed 1..4; grids 12x12; colours only {0,2,5}.

Local test (267/267): a kxk all-zero block whose surrounding (k+2)x(k+2) ring is
entirely 5 is an enclosed square hole. Detected with one grouped 6x6 conv (4
output channels, size k=1..4), thresholded per size, then spread to interiors
with one grouped 4x4 depthwise conv. fp16 convs, bool masks, free Concat output.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task102.onnx"
TASK = 102
KS = [1, 2, 3, 4]
F16 = TensorProto.FLOAT16


def build():
    init, nodes = [], []

    def ai(arr, name):
        init.append(numpy_helper.from_array(arr, name))

    ai(np.array([0], np.int64), "i0")
    ai(np.array([1], np.int64), "i1")
    ai(np.array([5], np.int64), "i5")
    ai(np.array([6], np.int64), "i6")
    ai(np.array([30], np.int64), "i30")
    ai(np.array([1], np.int64), "ax1")
    ai(np.array([2], np.int64), "ax2")
    ai(np.array([3], np.int64), "ax3")
    ai(np.array(0.5, np.float16), "half16")

    nodes.append(helper.make_node("Slice", ["input", "i0", "i1", "ax1"], ["Zf"]))
    nodes.append(helper.make_node("Slice", ["input", "i5", "i6", "ax1"], ["Ff"]))
    nodes.append(helper.make_node("Cast", ["Zf"], ["Z16"], to=F16))
    nodes.append(helper.make_node("Cast", ["Ff"], ["F16"], to=F16))
    nodes.append(helper.make_node("Concat", ["Z16", "F16"], ["ZF"], axis=1))

    wdet = np.zeros((4, 2, 6, 6), np.float16)
    for ci, k in enumerate(KS):
        kk = k + 2
        wdet[ci, 0, 1:1 + k, 1:1 + k] = 1.0
        ring = np.ones((kk, kk), np.float16)
        ring[1:1 + k, 1:1 + k] = 0.0
        wdet[ci, 1, :kk, :kk] = ring
    ai(wdet, "Wdet")
    nodes.append(helper.make_node(
        "Conv", ["ZF", "Wdet"], ["det"],
        kernel_shape=[6, 6], strides=[1, 1], pads=[0, 0, 5, 5]))
    tg = np.array([k * k + 4 * k + 4 for k in KS], np.float16).reshape(1, 4, 1, 1)
    ai(tg, "tgt")
    nodes.append(helper.make_node("Equal", ["det", "tgt"], ["vb"]))
    nodes.append(helper.make_node("Cast", ["vb"], ["vf"], to=F16))
    wsp = np.zeros((4, 1, 4, 4), np.float16)
    for ci, k in enumerate(KS):
        wsp[ci, 0, 4 - k:4, 4 - k:4] = 1.0
    ai(wsp, "Wsp")
    nodes.append(helper.make_node(
        "Conv", ["vf", "Wsp"], ["fl"],
        kernel_shape=[4, 4], strides=[1, 1], pads=[4, 4, 0, 0], group=4))
    nodes.append(helper.make_node("ReduceSum", ["fl"], ["fs"], axes=[1], keepdims=1))
    nodes.append(helper.make_node("Slice", ["fs", "i0", "i30", "ax2"], ["fc1"]))
    nodes.append(helper.make_node("Slice", ["fc1", "i0", "i30", "ax3"], ["fc"]))
    nodes.append(helper.make_node("Greater", ["fc", "half16"], ["cov"]))
    nodes.append(helper.make_node("Greater", ["Z16", "half16"], ["Z0"]))
    nodes.append(helper.make_node("Greater", ["F16", "half16"], ["F5"]))
    nodes.append(helper.make_node("And", ["cov", "Z0"], ["FILL"]))
    nodes.append(helper.make_node("Not", ["FILL"], ["NF"]))
    nodes.append(helper.make_node("And", ["Z0", "NF"], ["out0"]))
    nodes.append(helper.make_node("Xor", ["FILL", "FILL"], ["FALSE"]))
    order = ["out0", "FALSE", "FILL", "FALSE", "FALSE", "F5",
             "FALSE", "FALSE", "FALSE", "FALSE"]
    nodes.append(helper.make_node("Concat", order, ["output"], axis=1))

    graph = helper.make_graph(
        nodes, "t102_square_fill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
