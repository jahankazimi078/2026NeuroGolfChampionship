#!/usr/bin/env python3
"""Task 103 minimal rebuild: left-right symmetry classifier.

Rule (verified 223/223 in numpy): input is always 3x3 with colors {0,2},
output is always 1x1. Output color = 1 if the grid is left-right symmetric
(column 0 == column 2 for the value-2 mask), else 7.

Graph (opset 12):
  c2    = Slice(input, ch 2:3 on axis1)          (1,1,30,30)
  left  = Slice(c2, w 0:1)                        (1,1,3,1)   rows 0:3 col 0
  right = Slice(c2, w 2:3)                        (1,1,3,1)   rows 0:3 col 2
  diff  = Sub(left, right)                        (1,1,3,1)   in {-1,0,1}
  s     = ReduceSum(diff*diff)                    () scalar   0 iff symmetric
  v     = a*s + b                                 (10,)       v[1]=1-s, v[7]=s, else -1
  vr    = Reshape(v, (1,10,1,1))
  out   = Pad(vr, top/left so [0,0] holds vr; rest 0)  (1,10,30,30) FLOAT (FREE output)
Harness thresholds out>0: at [0,0] channel 1 fires iff symmetric (s==0),
channel 7 fires iff asymmetric (s>=1); all other cells/channels <=0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task103.onnx"
TASK = 103


def build():
    a = np.zeros((1, 10, 1, 1), np.float32); a[0, 7, 0, 0] = 1.0; a[0, 1, 0, 0] = -1.0
    b = -np.ones((1, 10, 1, 1), np.float32); b[0, 1, 0, 0] = 1.0; b[0, 7, 0, 0] = 0.0
    init = [
        # one Slice: channel 2, rows 0:3, col 0  (axes 1,2,3)
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "Ls"),
        numpy_helper.from_array(np.array([3, 3, 1], np.int64), "Le"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "Lax"),
        # one Slice: channel 2, rows 0:3, col 2
        numpy_helper.from_array(np.array([2, 0, 2], np.int64), "Rs"),
        numpy_helper.from_array(np.array([3, 3, 3], np.int64), "Re"),
        numpy_helper.from_array(a, "a"),
        numpy_helper.from_array(b, "b"),
        numpy_helper.from_array(np.array([1, 10, 1, 1], np.int64), "shp"),
        # pad: [b0,c0,h0,w0, b1,c1,h1,w1] -> place vr at [0,0], pad to 30x30
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 29, 29], np.int64), "pads"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "Ls", "Le", "Lax"], ["left"]),
        helper.make_node("Slice", ["input", "Rs", "Re", "Lax"], ["right"]),
        helper.make_node("Sub", ["left", "right"], ["diff"]),
        helper.make_node("Mul", ["diff", "diff"], ["sq"]),
        helper.make_node("ReduceSum", ["sq"], ["s"], keepdims=0),
        helper.make_node("Mul", ["a", "s"], ["as"]),
        helper.make_node("Add", ["as", "b"], ["v"]),
        helper.make_node("Reshape", ["v", "shp"], ["vr"]),
        helper.make_node("Pad", ["vr", "pads", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t103_symmetry",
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
