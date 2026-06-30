#!/usr/bin/env python3
"""Task 356 minimal rebuild: connect co-linear marks.

Rule (verified 266/266 in numpy): single color 8 on a 10x10 grid. For every
pair of 8-cells sharing a row, fill the horizontal segment between them; for
every pair sharing a column, fill the vertical segment. Equivalently a cell is
filled iff (a mark exists at col<=c AND col>=c in its row) OR (a mark exists at
row<=r AND row>=r in its column).

Prefix "exists a mark on the left/right/up/down" is computed with CumSum on the
10x10 marker mask (all arc-gen grids are exactly 10x10, so the whole 10x10 is
real and channel 0 needs no separate present mask):
  P    = input[:,8:9,:10,:10]                     (1,1,10,10) f32  marker mask
  pl   = CumSum(P, axis=3)        -> marks at col<=c   >0
  pr   = CumSum(P, axis=3, rev)   -> marks at col>=c   >0
  cu   = CumSum(P, axis=2)        -> marks at row<=r   >0
  cd   = CumSum(P, axis=2, rev)   -> marks at row>=r   >0
  F    = (pl&pr) | (cu&cd)                         filled cells (bool)
  M    = where F -> 8 else 0                       (1,1,10,10) uint8
  Mp   = Pad(M, 30x30) with 255 (sentinel)         (1,1,30,30)
  out  = Equal(Mp, rng[0..9])                      (1,10,30,30) bool (FREE)
Channel 8 fires where filled; channel 0 fires where 0 (unfilled in 10x10);
sentinel 255 in pad region matches no channel -> all pad cells 0 everywhere.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task356.onnx"
TASK = 356
N = 10


def build():
    init = [
        numpy_helper.from_array(np.array([8, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([9, N, N], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array(2, np.int64), "a2"),
        numpy_helper.from_array(np.array(3, np.int64), "a3"),
        numpy_helper.from_array(np.array(8, np.uint8), "v8"),
        numpy_helper.from_array(np.array(0, np.uint8), "v0"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # marker mask P = input[:,8:9,:10,:10] -> (1,1,10,10) in ONE slice
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["P"]),
        # directional prefix "is there a mark on this side" via CumSum
        helper.make_node("CumSum", ["P", "a3"], ["pl"]),               # left
        helper.make_node("CumSum", ["P", "a3"], ["pr"], reverse=1),    # right
        helper.make_node("CumSum", ["P", "a2"], ["cu"]),               # up
        helper.make_node("CumSum", ["P", "a2"], ["cd"], reverse=1),    # down
        helper.make_node("Cast", ["pl"], ["plb"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["pr"], ["prb"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["cu"], ["cub"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["cd"], ["cdb"], to=TensorProto.BOOL),
        helper.make_node("And", ["plb", "prb"], ["rowF"]),
        helper.make_node("And", ["cub", "cdb"], ["colF"]),
        helper.make_node("Or", ["rowF", "colF"], ["F"]),
        # all 10x10 cells are real -> M = where F -> 8 else 0
        helper.make_node("Where", ["F", "v8", "v0"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t356_connect",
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
