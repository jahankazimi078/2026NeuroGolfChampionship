#!/usr/bin/env python3
"""Task 125 minimal rebuild: outline + fill rectangular shapes.

Rule (verified 265/265 in numpy): grids are 15x15, bg=8, only colors 6 and 8
appear. For each present cell:
  - 6 stays 6.
  - a cell with a 6 somewhere to its left AND right AND up AND down (enclosed by
    the shape) becomes 4 (interior fill).
  - a cell 8-adjacent (3x3) to a 6 and NOT interior becomes 3 (border ring).
  - everything else present stays 8.
Padding (cells with no channel set) stays unfired.

Directional "6 present strictly to the L/R/U/D" is a prefix/suffix-any: with the
strict-upper 0/1 matrix T and its transpose Tt,
  left = six @ T,  right = six @ Tt,  down = T @ six,  up = Tt @ six.
The 3x3 dilation is a MaxPool. A present-mask (any channel set) restricts every
recolor to the real grid. fp16 numeric in 4D (1,1,30,30); sums <=30 are exact.
Four masks pick a uint8 label map M (sentinel 99 elsewhere) and the output is
Equal(M, arange(10)) -> BOOL (free output).

Graph (opset 12, ir_version 8).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task125.onnx"
TASK = 125
N = 30
F16 = TensorProto.FLOAT16


def build():
    idx = np.arange(N)
    T = (idx[:, None] < idx[None, :]).astype(np.float16)   # strict upper
    Tt = T.T.copy()

    init = [
        numpy_helper.from_array(np.array([6], np.int64), "i6"),
        numpy_helper.from_array(np.array([7], np.int64), "i7"),
        numpy_helper.from_array(np.array([1], np.int64), "axc"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(T, "T"),
        numpy_helper.from_array(Tt, "Tt"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(3, np.uint8), "c3"),
        numpy_helper.from_array(np.array(4, np.uint8), "c4"),
        numpy_helper.from_array(np.array(6, np.uint8), "c6"),
        numpy_helper.from_array(np.array(99, np.uint8), "csent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        helper.make_node("Slice", ["input", "i6", "i7", "axc"], ["six4f"]),
        helper.make_node("Cast", ["six4f"], ["six"], to=F16),
        # present = any channel set (1,1,30,30) f16
        helper.make_node("ReduceMax", ["inh"], ["present"], axes=[1],
                         keepdims=1),
        helper.make_node("Cast", ["input"], ["inh"], to=F16),
        helper.make_node("Greater", ["present", "zero"], ["P"]),  # bool
        # directional 6-presence
        helper.make_node("MatMul", ["six", "T"], ["lm"]),
        helper.make_node("MatMul", ["six", "Tt"], ["rm"]),
        helper.make_node("MatMul", ["T", "six"], ["dm"]),
        helper.make_node("MatMul", ["Tt", "six"], ["um"]),
        helper.make_node("Min", ["lm", "rm", "um", "dm"], ["imin"]),
        helper.make_node("Greater", ["imin", "zero"], ["ib"]),
        helper.make_node("And", ["ib", "P"], ["interior"]),
        # dilation
        helper.make_node("MaxPool", ["six"], ["dil"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1]),
        helper.make_node("Greater", ["dil", "zero"], ["DIL"]),
        helper.make_node("Not", ["interior"], ["notint"]),
        helper.make_node("And", ["DIL", "P"], ["dp"]),
        helper.make_node("And", ["dp", "notint"], ["border"]),
        helper.make_node("Greater", ["six", "zero"], ["SIX"]),
        # label map: sentinel -> 8(present) -> 3 -> 4 -> 6
        helper.make_node("Where", ["P", "c8", "csent"], ["m1"]),
        helper.make_node("Where", ["border", "c3", "m1"], ["m2"]),
        helper.make_node("Where", ["interior", "c4", "m2"], ["m3"]),
        helper.make_node("Where", ["SIX", "c6", "m3"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t125_outline_fill",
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
