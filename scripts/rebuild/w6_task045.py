#!/usr/bin/env python3
"""Task 045 minimal rebuild: endpoint-match row fill.

Rule (verified 265/265 in numpy on train+test+arc-gen): all inputs are 10x10.
For each row r, if the leftmost cell (col 0) and rightmost cell (col 9) have the
SAME nonzero color k, the entire row is filled with color k; otherwise the row is
unchanged. Background (0) endpoints do not trigger a fill.

Graph (opset 12): compute the 10x10 color-index map, fill matching rows, pad the
padding region to sentinel 255, then Equal against [0..9] to emit the one-hot bool
output (output tensor is FREE).

  Xc      = Slice(input, 2:3 -> [0:10,0:10])           (1,10,10,10) f32
  cidx    = ReduceSum(Xc * w[0..9], axis=1, keep)      (1,1,10,10)  f32  color index
  fillcol = Slice(cidx, col 0)                          (1,1,10,1)
  lastcol = Slice(cidx, col 9)                          (1,1,10,1)
  cond    = And(Equal(fillcol,lastcol), Greater(fillcol,0.5))   (1,1,10,1) bool
  M       = Where(cond, fillcol, cidx)                  (1,1,10,10)  f32
  Mu      = Cast(M -> uint8)                            (1,1,10,10)
  Mp      = Pad(Mu, [.. 0:20, 0:20], 255)               (1,1,30,30)  uint8
  out     = Equal(Mp, rng[0..9])                        (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task045.onnx"
TASK = 45


def build():
    init = [
        # Conv kernel: 1x1, channel weights [0..9] -> color index map
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "s0"),
        numpy_helper.from_array(np.array([10, 10], np.int64), "e10"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array([0], np.int64), "c0"),
        numpy_helper.from_array(np.array([1], np.int64), "c1"),
        numpy_helper.from_array(np.array([9], np.int64), "c9"),
        numpy_helper.from_array(np.array([10], np.int64), "c10"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w"], ["cidx30"]),
        helper.make_node("Slice", ["cidx30", "s0", "e10", "ax23"], ["cf"]),
        helper.make_node("Cast", ["cf"], ["cu"], to=TensorProto.UINT8),
        helper.make_node("Slice", ["cu", "c0", "c1", "ax3"], ["fillcol"]),
        helper.make_node("Slice", ["cu", "c9", "c10", "ax3"], ["lastcol"]),
        helper.make_node("Equal", ["fillcol", "lastcol"], ["eq"]),
        helper.make_node("Greater", ["fillcol", "zero"], ["nz"]),
        helper.make_node("And", ["eq", "nz"], ["cond"]),
        helper.make_node("Where", ["cond", "fillcol", "cu"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t045_endpoint_fill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
