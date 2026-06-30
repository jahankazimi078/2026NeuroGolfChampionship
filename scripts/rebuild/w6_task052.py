#!/usr/bin/env python3
"""Task 052 minimal rebuild: uniform-row detector on a 3x3 grid.

Rule (verified 267/267 in numpy): all inputs are 3x3, colors 1-9. A row whose
three cells share the same color becomes all-5 in the output; every other row
becomes all-0. Output one-hot: channel 5 fires on uniform-row cells, channel 0
fires on non-uniform grid cells, everything outside the 3x3 grid is all-zero.

Everything is computed on the 3x3 core with tiny (mostly uint8/bool)
intermediates, then Pad expands to 30x30 as the FREE output tensor.

Graph (opset 12):
  core   = Slice(input, rows0:3, cols0:3)           (1,10,3,3)  fp
  cnt    = ReduceSum(core, axis=cols)               (1,10,3,1)  per-color count/row
  umax   = ReduceMax(cnt, axis=channels)            (1,1,3,1)   max count in row
  urb    = Equal(umax, 3)                            (1,1,3,1)  bool: row is uniform
  chans  = Where(urb, chan5, chan0)                  (1,10,3,1)  uint8 one-hot column
  coreo  = Mul(chans, ones3)                         (1,10,3,3)  uint8: replicate 3 cols
  output = Pad(coreo, ->30x30, val 0)                (1,10,30,30) uint8 FREE
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task052.onnx"
TASK = 52


def build():
    chan0 = np.zeros((1, 10, 1, 1), np.uint8)
    chan0[0, 0, 0, 0] = 1
    chan5 = np.zeros((1, 10, 1, 1), np.uint8)
    chan5[0, 5, 0, 0] = 1
    ones3 = np.ones((1, 1, 1, 3), np.uint8)
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "ends"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "axes23"),
        numpy_helper.from_array(np.array(3.0, np.float32), "three"),
        numpy_helper.from_array(chan0, "chan0"),
        numpy_helper.from_array(chan5, "chan5"),
        numpy_helper.from_array(np.array([1, 1, 1, 3], np.int64), "reps"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "starts", "ends", "axes23"],
                         ["core"]),
        helper.make_node("ReduceSum", ["core"], ["cnt"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["cnt"], ["umax"], axes=[1], keepdims=1),
        helper.make_node("Equal", ["umax", "three"], ["urb"]),
        helper.make_node("Where", ["urb", "chan5", "chan0"], ["chans"]),
        helper.make_node("Tile", ["chans", "reps"], ["coreo"]),
        helper.make_node("Pad", ["coreo", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t052_uniform_row",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
