#!/usr/bin/env python3
"""Task 169 minimal rebuild: recolor 5-components by cell count.

Rule (verified 266/266 across train+test+arc-gen): every 4-connected component
of color-5 cells is recolored by its size -> color: size2->3, size3->2,
size4->1 (color = 5 - size). Sizes are always {2,3,4}; components are separated
(a 3x3 window never spans two of them). Every grid is exactly 10x10, so the
in-grid region is the fixed top-left 10x10 block (confirmed across all 266
examples) and can be hard-cropped, keeping every intermediate tiny.

Size detection without labeling, on the 10x10 crop:
  p1m = mask * conv_plus(mask)
  p2m = mask * conv_plus(p1m)
  v   = mask * maxpool3(p2m)
per-component max(v): size2->4, size3->7, size4->{8,9,10}.

color (uint8) = ge8?1 : ge6?2 : mask?3 : 0   (background -> 0)
M = Pad(color, top-left 10x10, value 99)      (everything outside grid -> 99)
output[c] = (M == c)  for c in 0..9            (bool, free output tensor)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task169.onnx"
TASK = 169

F16 = TensorProto.FLOAT16


def build():
    plus = np.array([[[[0, 1, 0], [1, 1, 1], [0, 1, 0]]]], np.float16)
    init = [
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "cstart"),
        numpy_helper.from_array(np.array([6, 10, 10], np.int64), "cend"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "cax"),
        numpy_helper.from_array(plus, "pk"),
        numpy_helper.from_array(np.array(6.0, np.float16), "t6"),
        numpy_helper.from_array(np.array(8.0, np.float16), "t8"),
        numpy_helper.from_array(np.array(0.0, np.float16), "z0"),
        numpy_helper.from_array(np.array(1, np.uint8), "u1"),
        numpy_helper.from_array(np.array(2, np.uint8), "u2"),
        numpy_helper.from_array(np.array(3, np.uint8), "u3"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        # Pad the 10x10 color block up to 30x30; pad cells = 99 (no channel)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(99, np.uint8), "u99"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # crop to channel 5, top-left 10x10
        helper.make_node("Slice", ["input", "cstart", "cend", "cax"],
                         ["mask32"]),
        helper.make_node("Cast", ["mask32"], ["mask"], to=F16),
        # masked plus-conv twice
        helper.make_node("Conv", ["mask", "pk"], ["p1"], pads=[1, 1, 1, 1]),
        helper.make_node("Mul", ["p1", "mask"], ["p1m"]),
        helper.make_node("Conv", ["p1m", "pk"], ["p2"], pads=[1, 1, 1, 1]),
        helper.make_node("Mul", ["p2", "mask"], ["p2m"]),
        # broadcast component max, re-mask
        helper.make_node("MaxPool", ["p2m"], ["vmax"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        # color thresholds (on unmasked vmax; mask gate applied last)
        helper.make_node("GreaterOrEqual", ["vmax", "t6"], ["ge6"]),
        helper.make_node("GreaterOrEqual", ["vmax", "t8"], ["ge8"]),
        helper.make_node("Greater", ["mask", "z0"], ["maskb"]),
        helper.make_node("Where", ["ge6", "u2", "u3"], ["sc0"]),
        helper.make_node("Where", ["ge8", "u1", "sc0"], ["sc"]),
        helper.make_node("Where", ["maskb", "sc", "u0"], ["color"]),
        # pad to 30x30 with sentinel 99
        helper.make_node("Pad", ["color", "pads", "u99"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t169_recolor_by_size",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
