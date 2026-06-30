#!/usr/bin/env python3
"""Task 350 minimal rebuild: connect aligned 1s with 8 bridges.

Rule (verified 267/267 in numpy): inputs contain only colors 0 and 1. A
background cell (0) becomes 8 iff it lies strictly between two 1s in its row
(a 1 to the left AND a 1 to the right) OR strictly between two 1s in its
column. 1-cells are kept, everything else stays 0, pad stays empty.

Directional "is there a 1 to the {left,right,up,down}" reach is computed with
four uint8 MaxPools (kernel spanning the whole 30-wide axis, asymmetric pad)
so every working tensor is uint8 (900 B) rather than fp32. A cell is "between"
in an axis iff both directional reaches fire (Min). It is a fill-8 cell iff it
is between (either axis, Max) AND it is a background 0-cell (ch1==0); pad cells
are excluded automatically because a pad cell never has a 1 on both sides.

Output = Where(fill broadcast over channels, one-hot(8), input): fill cells
become color 8, every other cell (incl. pad) keeps its original one-hot. The
output tensor is FREE so its fp32 dtype costs nothing.

Graph (opset 12):
  ch1   = Slice(input, ch1)            (1,1,30,30) f32
  u     = Cast(ch1 -> uint8)
  hL/hR = MaxPool(u, [1,30], pad L/R)  reach left / right        uint8
  vU/vD = MaxPool(u, [30,1], pad U/D)  reach up / down           uint8
  hspan = Min(hL,hR)  vspan = Min(vU,vD)  span = Max(hspan,vspan) uint8
  spanb = span > 0                          bg = Equal(u,0)       bool
  fill  = And(spanb, bg)                                          bool
  output= Where(fill, oh8(1,10,1,1), input)  (FREE)              f32
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task350.onnx"
TASK = 350


def build():
    oh8 = np.zeros((1, 10, 1, 1), np.float32)
    oh8[0, 8, 0, 0] = 1.0
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([2], np.int64), "e2"),
        numpy_helper.from_array(np.array([1], np.int64), "cax"),
        numpy_helper.from_array(oh8, "oh8"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s1", "e2", "cax"], ["ch1"]),
        helper.make_node("Cast", ["ch1"], ["u"], to=TensorProto.UINT8),
        # directional reaches: kernel spans whole 30 axis, asymmetric padding
        helper.make_node("MaxPool", ["u"], ["hL"],
                         kernel_shape=[1, 30], strides=[1, 1], pads=[0, 29, 0, 0]),
        helper.make_node("MaxPool", ["u"], ["hR"],
                         kernel_shape=[1, 30], strides=[1, 1], pads=[0, 0, 0, 29]),
        helper.make_node("MaxPool", ["u"], ["vU"],
                         kernel_shape=[30, 1], strides=[1, 1], pads=[29, 0, 0, 0]),
        helper.make_node("MaxPool", ["u"], ["vD"],
                         kernel_shape=[30, 1], strides=[1, 1], pads=[0, 0, 29, 0]),
        helper.make_node("Min", ["hL", "hR"], ["hspan"]),
        helper.make_node("Min", ["vU", "vD"], ["vspan"]),
        helper.make_node("Max", ["hspan", "vspan"], ["span"]),
        # fill iff span reaches but the cell itself is background:
        # span(0/1) > u(0/1)  is true only for between-bg cells.
        helper.make_node("Greater", ["span", "u"], ["fill"]),
        helper.make_node("Where", ["fill", "oh8", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t350_bridge",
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
