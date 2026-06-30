#!/usr/bin/env python
"""Task 359 minimal rebuild: per-line mode denoise.

Rule (verified 266/266 in numpy): the grid is made of horizontal OR vertical
uniform-color bands corrupted by noise.  Orientation = whichever axis has the
larger maximum per-line color count (no ties occur).  For the winning axis each
output cell takes the MODE color of its line (column for vertical bands, row for
horizontal bands).  No mode ties occur on the winning axis, so the mode is the
unique argmax of the per-line per-color count.  On all 266 real examples the
winning-axis mode is always a non-zero band color (color 0 never wins a line and
including-vs-excluding 0 never changes the result), so the simpler include-0
mode is used; it also agrees with the public model on more random probes.

Graph (opset 12), all small intermediates except one (1,10,30,30) uint8 output-
shaped tensor (9000 B):
  colcnt = ReduceSum(input, axes=[2])         (1,10,1,30) f32  per-column counts
  rowcnt = ReduceSum(input, axes=[3])         (1,10,30,1) f32  per-row counts
  colmax = ReduceMax(colcnt, axes=[1])        (1,1,1,30)       max count per col
  rowmax = ReduceMax(rowcnt, axes=[1])        (1,1,30,1)       max count per row
  colpres= Greater(colmax, 0.5)               (1,1,1,30) bool  col c is in-grid
  rowpres= Greater(rowmax, 0.5)               (1,1,30,1) bool  row r is in-grid
  Mc0    = GreaterOrEqual(colcnt, colmax)      (1,10,1,30) bool
  Mc     = And(Mc0, colpres)                   (1,10,1,30) bool col-mode mask
  Mcu    = Cast(Mc -> uint8)                   (1,10,1,30) u8
  Mr0    = GreaterOrEqual(rowcnt, rowmax)      (1,10,30,1) bool
  Mr     = And(Mr0, rowpres)                   (1,10,30,1) bool row-mode mask
  Mru    = Cast(Mr -> uint8)                   (1,10,30,1) u8
  gcol   = ReduceMax(colmax)                   ()  global max col count
  grow   = ReduceMax(rowmax)                   ()  global max row count
  vert   = Greater(gcol, grow)                 ()  bool: vertical bands?
  sel    = Where(vert, Mcu, Mru)               (1,10,30,30) u8  (broadcast)
  inpres = And(colpres, rowpres)               (1,1,30,30) bool   in-grid cell
  output = Where(inpres, sel, 0u8)              (1,10,30,30) u8  FREE output
A pad cell (r>=H or c>=W) has both counts 0 -> GreaterOrEqual(0,0)=True, hence
the final Where with the in-grid mask is required; the own-axis presence guards
each branch.  ORT lacks a bool Where kernel, so the masks are cast to uint8;
output is uint8 (thresholded >0 by harness): mode channel 1, rest 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task359.onnx"
TASK = 359


def build():
    init = [
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(0, np.uint8), "z"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["colcnt"],
                         axes=[2], keepdims=1),
        helper.make_node("ReduceSum", ["input"], ["rowcnt"],
                         axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["colcnt"], ["colmax"],
                         axes=[1], keepdims=1),
        helper.make_node("ReduceMax", ["rowcnt"], ["rowmax"],
                         axes=[1], keepdims=1),
        helper.make_node("Greater", ["colmax", "half"], ["colpres"]),
        helper.make_node("Greater", ["rowmax", "half"], ["rowpres"]),
        helper.make_node("GreaterOrEqual", ["colcnt", "colmax"], ["Mc0"]),
        helper.make_node("And", ["Mc0", "colpres"], ["Mc"]),
        helper.make_node("Cast", ["Mc"], ["Mcu"], to=TensorProto.UINT8),
        helper.make_node("GreaterOrEqual", ["rowcnt", "rowmax"], ["Mr0"]),
        helper.make_node("And", ["Mr0", "rowpres"], ["Mr"]),
        helper.make_node("Cast", ["Mr"], ["Mru"], to=TensorProto.UINT8),
        helper.make_node("ReduceMax", ["colmax"], ["gcol"], keepdims=0),
        helper.make_node("ReduceMax", ["rowmax"], ["grow"], keepdims=0),
        helper.make_node("Greater", ["gcol", "grow"], ["vert"]),
        helper.make_node("Where", ["vert", "Mcu", "Mru"], ["sel"]),
        helper.make_node("And", ["colpres", "rowpres"], ["inpres"]),
        helper.make_node("Where", ["inpres", "sel", "z"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t359_linemode",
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
