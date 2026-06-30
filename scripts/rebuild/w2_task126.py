#!/usr/bin/env python3
"""Task 126 minimal rebuild: project each table-shape's hole down to the last row.

Rule (verified 266/266 in numpy): the output equals the input except that every
"hole" column gains a color-4 cell on the grid's LAST row.  A hole is a
background cell (color 0) whose LEFT, RIGHT and ABOVE neighbours are all nonzero
(the open mouth of a U/table shape).  Each hole is unique within its column and
never sits on the last row, so "project the hole's column down to the last grid
row, paint 4" is exact.  Grid sizes vary 5-10 rows x 5-20 cols; colors 0-9.

Graph (opset 12).  Two Convs straight off the one-hot input, two ReduceMax/Greater
gates, an And, and a free Where into the output:

  s   = Conv(input, Wh (1,10,3,3), pads 1,1,1,1)   (1,1,30,30) f32
        Wh: center reads ch0 (=x0); up/left/right read ch1..9 (=nonzero).
        s == 4  <=>  cell is background with nonzero up+left+right  =>  a hole.
  smax= ReduceMax(s, axes=[2])                      (1,1,1,30) f32   per-column
  col = Greater(smax, 3.5)                          (1,1,1,30) bool  column has a hole
  rp  = ReduceMax(input, axes=[1,3])                (1,1,30,1) f32   row in grid?
  lr  = Conv(rp, Wl (1,1,2,1), pads 0,0,1,0)        (1,1,30,1) f32
        Wl=[1,-1]: in-grid here minus in-grid one row below.
        lr > 0.5  <=>  in-grid here and NOT in-grid one row below  =>  last grid row.
  last= Greater(lr, 0.5)                            (1,1,30,1) bool
  mark= And(last, col)                              (1,1,30,30) bool  (broadcast)
  out = Where(mark, e4 (1,10,1,1), input)           (1,10,30,30)  FREE output

e4 = one-hot of color 4.  Where paints channel 4 (rest 0) at every marked cell,
copies the input everywhere else.  Output tensor is free; intermediates total
~4920 B, params ~104  =>  cost ~5024 vs current 58221.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task126.onnx"
TASK = 126


def build():
    # hole-detect conv weight (1,10,3,3)
    Wh = np.zeros((1, 10, 3, 3), np.float32)
    Wh[0, 0, 1, 1] = 1.0                # center: background indicator x0
    for ch in range(1, 10):
        Wh[0, ch, 0, 1] = 1.0           # up  : nonzero
        Wh[0, ch, 1, 0] = 1.0           # left: nonzero
        Wh[0, ch, 1, 2] = 1.0           # right: nonzero
    # last-row-detect conv weight (1,1,2,1): rowpresent(r) - rowpresent(r+1)
    Wl = np.array([1.0, -1.0], np.float32).reshape(1, 1, 2, 1)

    e4 = np.zeros((1, 10, 1, 1), np.float32)
    e4[0, 4, 0, 0] = 1.0

    init = [
        numpy_helper.from_array(Wh, "Wh"),
        numpy_helper.from_array(Wl, "Wl"),
        numpy_helper.from_array(np.array(3.5, np.float32), "t35"),
        numpy_helper.from_array(np.array(0.5, np.float32), "t05"),
        numpy_helper.from_array(e4, "e4"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "Wh"], ["s"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("ReduceMax", ["s"], ["smax"], axes=[2], keepdims=1),
        helper.make_node("Greater", ["smax", "t35"], ["col"]),
        helper.make_node("ReduceMax", ["input"], ["rp"], axes=[1, 3],
                         keepdims=1),
        helper.make_node("Conv", ["rp", "Wl"], ["lr"],
                         kernel_shape=[2, 1], pads=[0, 0, 1, 0]),
        helper.make_node("Greater", ["lr", "t05"], ["last"]),
        helper.make_node("And", ["last", "col"], ["mark"]),
        helper.make_node("Where", ["mark", "e4", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t126_hole_project",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
