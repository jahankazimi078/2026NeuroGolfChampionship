#!/usr/bin/env python3
"""Task 395 minimal rebuild: NOR of two stacked 3x3 grids.

Rule (verified 268/268 in numpy): input is always 6x3 = two stacked 3x3 grids
(top uses color 9, bottom uses color 1, background 0). Output is 3x3 where
out[r,c] = 2 iff BOTH top[r,c] and bottom[r,c] are background (color 0), else 0.
i.e. output color 2 = NOR of the two binary masks.

A grid cell is background iff its one-hot channel 0 == 1. So:
  top0 = input[:, 0, 0:3, 0:3]   (1,1,3,3)  1 where top cell is bg
  bot0 = input[:, 0, 3:6, 0:3]   (1,1,3,3)  1 where bottom cell is bg
  both = top0 * bot0             (1,1,3,3)  1 where both bg -> color 2
  M    = Where(both>0, 2, 0)     (1,1,3,3) uint8
  Mp   = Pad(M, ...)             (1,1,30,30) uint8, pad value 0 (bg)
  out  = Equal(Mp, arange(10))   (1,10,30,30) bool   (FREE output)
channel 0 fires where Mp==0 (bg), channel 2 fires where Mp==2; arange ensures no
other channel ever matches the only two occurring values 0 and 2.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task395.onnx"
TASK = 395


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "t_s"),
        numpy_helper.from_array(np.array([1, 1, 3, 3], np.int64), "t_e"),
        numpy_helper.from_array(np.array([0, 0, 3, 0], np.int64), "b_s"),
        numpy_helper.from_array(np.array([1, 1, 6, 3], np.int64), "b_e"),
        numpy_helper.from_array(np.array(2, np.uint8), "two"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 27, 27],
                                        np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "t_s", "t_e"], ["top0"]),
        helper.make_node("Slice", ["input", "b_s", "b_e"], ["bot0"]),
        helper.make_node("Mul", ["top0", "bot0"], ["both"]),
        helper.make_node("Cast", ["both"], ["bothb"], to=TensorProto.BOOL),
        helper.make_node("Where", ["bothb", "two", "zero"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["eq"]),
        helper.make_node("Cast", ["eq"], ["equ8"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["equ8", "pads", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t395_nor",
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
