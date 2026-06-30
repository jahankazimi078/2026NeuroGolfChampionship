#!/usr/bin/env python3
"""Task 043 minimal rebuild: marker x pattern outer product recolor.

Rule (verified 266/266 in numpy):
  All grids are 10x10, colors {0,5} in -> {0,2,5} out. Row 0 holds a "pattern"
  of 5s; the last column (col 9) holds row "markers" (5s). Every row r that has
  a marker (X[r,9]==5) gets, at every pattern column c (X[0,c]==5), a value 2.
  The 5s are unchanged; pattern never includes col 9 and row 0 is never a marker,
  so the new 2s never collide with the 5s.

  output[r,c] = 5            if input[r,c] == 5
              = 2            if marker[r] and pattern[c]
              = 0            otherwise (in-grid background)

Graph (opset 12). Build a 10x10 label map L in {0,2,5}, pad to 30x30 with a
sentinel 99 (so the pad region matches no channel), then one-hot via Equal
against the channel range [0..9] -> FREE bool output.

  x5   = Slice(X, ch5, rows0:10, cols0:10)        (1,1,10,10) f32
  pat  = Slice(x5, row0)                           (1,1,1,10)  f32   pattern cols
  mar  = Slice(x5, col9)                           (1,1,10,1)  f32   marker rows
  patH = Cast(pat -> f16); marH = Cast(mar -> f16)
  outer= MatMul(marH, patH)                        (1,1,10,10) f16   marker(x)pattern
  ob   = Cast(outer -> bool)                       (1,1,10,10) bool
  x5b  = Cast(x5    -> bool)                        (1,1,10,10) bool
  L5   = Where(x5b, 5, 0)                          (1,1,10,10) u8
  L    = Where(ob,  2, L5)                          (1,1,10,10) u8    label map
  Lp   = Pad(L, [..14,20..], 99)                    (1,1,30,30) u8    sentinel pad
  out  = Equal(Lp, range[0..9] (1,10,1,1))          (1,10,30,30) bool FREE
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task043.onnx"
TASK = 43


def build():
    init = [
        # slice X -> ch5, 10x10 area: starts/ends/axes over dims [1,2,3]
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "x5_st"),
        numpy_helper.from_array(np.array([6, 10, 10], np.int64), "x5_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "x5_ax"),
        # pattern = row 0 over axis 2
        numpy_helper.from_array(np.array([0], np.int64), "r0_st"),
        numpy_helper.from_array(np.array([1], np.int64), "r0_en"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        # marker = col 9 over axis 3
        numpy_helper.from_array(np.array([9], np.int64), "c9_st"),
        numpy_helper.from_array(np.array([10], np.int64), "c9_en"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        # scalars for label map
        numpy_helper.from_array(np.array(5, np.uint8), "v5"),
        numpy_helper.from_array(np.array(2, np.uint8), "v2"),
        numpy_helper.from_array(np.array(0, np.uint8), "v0"),
        numpy_helper.from_array(np.array(99, np.uint8), "vsent"),
        # pad 10x10 -> 30x30 (pad bottom rows + right cols)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        # channel range [0..9]
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "x5_st", "x5_en", "x5_ax"], ["x5"]),
        helper.make_node("Slice", ["x5", "r0_st", "r0_en", "ax2"], ["pat"]),
        helper.make_node("Slice", ["x5", "c9_st", "c9_en", "ax3"], ["mar"]),
        helper.make_node("Cast", ["pat"], ["patH"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["mar"], ["marH"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["marH", "patH"], ["outer"]),
        helper.make_node("Cast", ["outer"], ["ob"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["x5"], ["x5b"], to=TensorProto.BOOL),
        helper.make_node("Where", ["x5b", "v5", "v0"], ["L5"]),
        helper.make_node("Where", ["ob", "v2", "L5"], ["L"]),
        helper.make_node("Pad", ["L", "pads", "vsent"], ["Lp"]),
        helper.make_node("Equal", ["Lp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t043_outer",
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
          f"points={points if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
