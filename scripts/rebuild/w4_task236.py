#!/usr/bin/env python3
"""Task 236 minimal rebuild: XOR of two stacked 4x4 binary grids.

Rule (verified 267/267 in numpy): the 9x4 input is two 4x4 grids separated by a
row of 4s (input rows 0-3 use color 1, row 4 is the separator, rows 5-8 use
color 2). Output (4x4) = XOR of the two grids' nonzero masks, drawn in color 3.

In one-hot terms: color 1 lives on channel 1 at H rows 0-3, color 2 on channel 2
at H rows 5-8. XOR of those two presence masks goes to output channel 3, rows
0-3, cols 0-3.

Graph (opset 12):
  top = Slice(input, ch1 rows0:4 cols0:4)   (1,1,4,4) f32 0/1
  bot = Slice(input, ch2 rows5:9 cols0:4)   (1,1,4,4) f32 0/1
  bt  = Cast(top -> bool)
  bb  = Cast(bot -> bool)
  x   = Xor(bt, bb)                          (1,1,4,4) bool
  out = Pad(x, [0,3,0,0, 0,6,26,26], 0)      (1,10,30,30) bool  (FREE output)
Channel 3 fires exactly where XOR is true (rows/cols 0-3); all else false.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task236.onnx"
TASK = 236


def build():
    init = [
        # top grid: channel 1, H 0:4, W 0:4
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "ts"),
        numpy_helper.from_array(np.array([2, 4, 4], np.int64), "te"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "tax"),
        # bottom grid: channel 2, H 5:9, W 0:4
        numpy_helper.from_array(np.array([2, 5, 0], np.int64), "bs"),
        numpy_helper.from_array(np.array([3, 9, 4], np.int64), "be"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "bax"),
        # m = 3*xor; pad with sentinel 99 (matches no channel) to 30x30 H/W
        numpy_helper.from_array(np.array(3, np.uint8), "three"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        # channel index vector 0..9 as (1,10,1,1) uint8
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        # pad H/W only to 30x30 (channels already 10)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 26, 26], np.int64), "phw"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "ts", "te", "tax"], ["top"]),
        helper.make_node("Slice", ["input", "bs", "be", "bax"], ["bot"]),
        helper.make_node("Cast", ["top"], ["bt"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["bot"], ["bb"], to=TensorProto.BOOL),
        helper.make_node("Xor", ["bt", "bb"], ["x"]),         # (1,1,4,4) bool
        helper.make_node("Where", ["x", "three", "zero"], ["m"]),  # 0 or 3
        helper.make_node("Equal", ["m", "rng"], ["e"]),       # (1,10,4,4) bool
        helper.make_node("Pad", ["e", "phw"], ["output"], mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t236_xor",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
