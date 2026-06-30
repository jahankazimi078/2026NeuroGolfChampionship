#!/usr/bin/env python3
"""Task 129 minimal rebuild: fill 3x3 grid with the most-frequent color.

Rule (verified 265/265 in numpy): the output is the same 3x3 shape as the
input, every cell set to the single most-frequent color in the input
(the plurality / mode). All inputs are 3x3 with a unique mode (9 odd cells
with a clear plurality -> no ties; confirmed 0 tie examples across all splits).

Graph (opset 12):
  cnt   = ReduceSum(input, axes=[0,2,3], keepdims=1)   (1,10,1,1) f32
          (input is zero-padded outside 3x3, so summing all H,W = per-color count)
  maxc  = ReduceMax(cnt, axes=[1], keepdims=1)          (1,1,1,1) f32
  mask  = Equal(cnt, maxc)                              (1,10,1,1) bool
          (true only for the mode channel)
  m8    = Cast(mask -> uint8)                           (1,10,1,1) uint8
  tile  = Mul(m8, ones)  ones=(1,1,3,3) uint8           (1,10,3,3) uint8
          (broadcast mode channel across the 3x3 grid)
  padded= Pad(tile, [0,0,0,0, 0,0,27,27], 0)            (1,10,30,30) uint8
  out   = Greater(padded, 0)                            (1,10,30,30) bool (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task129.onnx"
TASK = 129


def build():
    init = [
        numpy_helper.from_array(
            np.array([1, 1, 3, 3], np.int64), "reps"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=1),
        helper.make_node("ReduceMax", ["cnt"], ["maxc"],
                         axes=[1], keepdims=1),
        helper.make_node("Equal", ["cnt", "maxc"], ["mask"]),
        helper.make_node("Cast", ["mask"], ["m8"], to=TensorProto.UINT8),
        helper.make_node("Tile", ["m8", "reps"], ["t8"]),
        helper.make_node("Pad", ["t8", "pads", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t129_mode_fill",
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
