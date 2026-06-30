#!/usr/bin/env python3
"""Task 299 minimal rebuild: cross from an 8-column marker and a 2-row marker.

Rule (verified 21/21 in numpy): input (always 6x6, padded to 30x30) contains a
2-cell vertical segment of color 8 in exactly one column c, and a 2-cell
horizontal segment of color 2 in exactly one row r. Output fills the WHOLE
column c with 8, the WHOLE row r with 2, and puts 4 at their intersection.
Background stays 0; pad region (outside the 6x6 grid) stays all-0.

Graph (opset 12) operates on the 6x6 grid (like the baseline, which is also
6x6 size-locked via its Pad) and pads up:
  x8   = Slice(input, ch 8, rows 0:6, cols 0:6)   (1,1,6,6)
  x2   = Slice(input, ch 2, rows 0:6, cols 0:6)   (1,1,6,6)
  col8 = ReduceMax(x8, axis=H)                     (1,1,1,6)  column has an 8
  row2 = ReduceMax(x2, axis=W)                     (1,1,6,1)  row has a 2
  code = col8 + 2*row2                             (1,1,6,6)  0/1/2/3
  y6   = Equal(code, [0,9,2,9,3,9,9,9,1,9])        (1,10,6,6) bool
  out  = Pad(y6, [0,0,0,0, 0,0,24,24])             (1,10,30,30) bool (FREE)
Channel 0 fires on background (code 0), 2 on the row (code 2), 4 on the
intersection (code 3), 8 on the column (code 1); other channels never match.
Pad on a bool tensor requires opset>=13.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task299.onnx"
TASK = 299
N = 6


def build():
    init = [
        # Slice channel 8 + 6x6 spatial (axes 1,2,3)
        numpy_helper.from_array(np.array([8, 0, 0], np.int64), "s8_st"),
        numpy_helper.from_array(np.array([9, N, N], np.int64), "s8_en"),
        # Slice channel 2 + 6x6 spatial
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "s2_st"),
        numpy_helper.from_array(np.array([3, N, N], np.int64), "s2_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array([2.0], np.float32), "w2"),
        # code = col8 + 2*row2 -> bg 0, col-only 1, row-only 2, intersection 3
        numpy_helper.from_array(
            np.array([0, 9, 2, 9, 3, 9, 9, 9, 1, 9], np.float32).reshape(1, 10, 1, 1),
            "codes"),
        # pad y6 (1,10,6,6) -> (1,10,30,30): pad H,W ends by 24
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s8_st", "s8_en", "axes"], ["x8"]),
        helper.make_node("Slice", ["input", "s2_st", "s2_en", "axes"], ["x2"]),
        helper.make_node("ReduceMax", ["x8"], ["col8"], axes=[2], keepdims=1),
        helper.make_node("ReduceMax", ["x2"], ["row2"], axes=[3], keepdims=1),
        helper.make_node("Mul", ["row2", "w2"], ["t2"]),
        helper.make_node("Add", ["col8", "t2"], ["code"]),
        helper.make_node("Equal", ["code", "codes"], ["y6"]),
        helper.make_node("Pad", ["y6", "pads"], ["output"], mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t299_cross",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={points if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
