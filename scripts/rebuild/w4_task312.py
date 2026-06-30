#!/usr/bin/env python3
"""Task 312 minimal rebuild: recolor 5-cells by their row's column-0 key.

Rule (verified 265/265 in numpy): every cell == 5 is replaced by the color
found in column 0 of its own row; all other cells unchanged. Grids 12x12.

One-hot algebra: out = Where(is5, key, input), where
  is5 = input[:,5:6,:,:]      (1,1,30,30) bool, broadcast over channels
  key = input[:,:,:,0:1]      (1,10,30,1) one-hot color at col0, broadcast over width

Graph (opset 12):
  is5f = Slice(input, ch 5:6)          (1,1,30,30) f32
  is5  = Cast(is5f -> bool)            (1,1,30,30) bool
  key  = Slice(input, width 0:1)       (1,10,30,1) f32
  out  = Where(is5, key, input)        (1,10,30,30) bool (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task312.onnx"
TASK = 312


def build():
    init = [
        numpy_helper.from_array(np.array([5], np.int64), "c5"),
        numpy_helper.from_array(np.array([6], np.int64), "c6"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([0], np.int64), "z0"),
        numpy_helper.from_array(np.array([1], np.int64), "w1"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
    ]
    nodes = [
        # is5 = input channel 5  -> (1,1,30,30)
        helper.make_node("Slice", ["input", "c5", "c6", "ax1"], ["is5f"]),
        helper.make_node("Cast", ["is5f"], ["is5"], to=TensorProto.BOOL),
        # key = input at width col 0 -> (1,10,30,1)
        helper.make_node("Slice", ["input", "z0", "w1", "ax3"], ["key"]),
        # out = is5 ? key : input  (bool output, free)
        helper.make_node("Where", ["is5", "key", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t312_rowkey_recolor",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
