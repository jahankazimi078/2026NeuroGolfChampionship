#!/usr/bin/env python3
"""Task 335 minimal rebuild: draw a 4-colored L-path from the single 8 to the
single 2.

Rule (verified 266/266 in numpy): inputs contain exactly one cell of color 8 at
(r8,c8) and one cell of color 2 at (r2,c2); only colors {0,2,8} occur, and the 8
and 2 never share a row or column. The output adds color 4 along an L-shaped path
connecting them: a vertical leg in the 8's column (rows strictly/inclusively
between r8 and r2) and a horizontal leg along the 2's row (cols inclusively
between c8 and c2). The two endpoints keep their colors (8 and 2); every other
cell is unchanged. The legs never touch the other endpoint because 8 and 2 share
neither row nor column, so the 4-cells are exactly the path minus the endpoints.

Construction (no dynamic shapes):
  rowmax = ReduceMax(input, axis=3)  (1,10,30,1) ; colmax = ReduceMax(.., axis=2)
  r8/r2  = channel 8/2 of rowmax  -> row indicators (1,1,30,1)
  c8/c2  = channel 8/2 of colmax  -> col indicators (1,1,1,30)
  betweenR = the inclusive row-band between r8 and r2 via CumSum>0 (prefix) AND
             CumSum(reverse)>0 (suffix) of max(r8,r2); same for betweenC.
  vert  = betweenR(30,1) AND c8(1,30)       -> vertical leg  (1,1,30,30)
  horiz = r2(30,1)       AND betweenC(1,30)  -> horizontal leg
  path  = vert OR horiz
  ch8b  = r8 AND c8  (the single 8 cell);  ch2b = r2 AND c2 (the single 2 cell)

Label map M (uint8): path->4, then 2 on ch2b, then 8 on ch8b (endpoints win over
the path), then sentinel 255 on padding cells (present = any channel set, which is
1 inside the real grid, 0 outside). Output = Equal(M, range(10)) -> (1,10,30,30)
bool (the output tensor is FREE). Cells outside the grid map to 255 -> no channel
matches -> all-false, matching the harness one-hot which is zero outside the grid.

All fp32 footprint is the two (1,10,30,1)/(1,10,1,30) projections; everything else
is bool or uint8.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task335.onnx"
TASK = 335


def build():
    init = [
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([3], np.int64), "i3"),
        numpy_helper.from_array(np.array([8], np.int64), "i8"),
        numpy_helper.from_array(np.array([9], np.int64), "i9"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array(2, np.int64), "axR"),
        numpy_helper.from_array(np.array(3, np.int64), "axC"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(2, np.uint8), "u2"),
        numpy_helper.from_array(np.array(4, np.uint8), "u4"),
        numpy_helper.from_array(np.array(8, np.uint8), "u8"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # row / col projections of the one-hot input
        helper.make_node("ReduceMax", ["input"], ["rowmax"],
                         axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["input"], ["colmax"],
                         axes=[2], keepdims=1),
        # present = inside real grid = full h x w rectangle. Every in-grid cell
        # has exactly one channel set (color 0/2/8), so a row is present iff it
        # holds any content and a col likewise; present = rowP AND colP. Built
        # from the small projections to avoid a full (1,1,30,30) fp32 plane.
        helper.make_node("ReduceMax", ["rowmax"], ["rowP"],
                         axes=[1], keepdims=1),
        helper.make_node("ReduceMax", ["colmax"], ["colP"],
                         axes=[1], keepdims=1),
        helper.make_node("Greater", ["rowP", "zero"], ["rowPb"]),
        helper.make_node("Greater", ["colP", "zero"], ["colPb"]),
        helper.make_node("And", ["rowPb", "colPb"], ["present"]),
        # channel-8 / channel-2 row & col indicators
        helper.make_node("Slice", ["rowmax", "i8", "i9", "ax1"], ["r8"]),
        helper.make_node("Slice", ["rowmax", "i2", "i3", "ax1"], ["r2"]),
        helper.make_node("Slice", ["colmax", "i8", "i9", "ax1"], ["c8"]),
        helper.make_node("Slice", ["colmax", "i2", "i3", "ax1"], ["c2"]),
        helper.make_node("Greater", ["r8", "zero"], ["r8b"]),
        helper.make_node("Greater", ["r2", "zero"], ["r2b"]),
        helper.make_node("Greater", ["c8", "zero"], ["c8b"]),
        helper.make_node("Greater", ["c2", "zero"], ["c2b"]),
        # inclusive row-band between the 8-row and the 2-row
        helper.make_node("Max", ["r8", "r2"], ["rmark"]),
        helper.make_node("CumSum", ["rmark", "axR"], ["rpre"]),
        helper.make_node("CumSum", ["rmark", "axR"], ["rrev"], reverse=1),
        helper.make_node("Greater", ["rpre", "zero"], ["rpreb"]),
        helper.make_node("Greater", ["rrev", "zero"], ["rrevb"]),
        helper.make_node("And", ["rpreb", "rrevb"], ["betweenR"]),
        # inclusive col-band between the 8-col and the 2-col
        helper.make_node("Max", ["c8", "c2"], ["cmark"]),
        helper.make_node("CumSum", ["cmark", "axC"], ["cpre"]),
        helper.make_node("CumSum", ["cmark", "axC"], ["crev"], reverse=1),
        helper.make_node("Greater", ["cpre", "zero"], ["cpreb"]),
        helper.make_node("Greater", ["crev", "zero"], ["crevb"]),
        helper.make_node("And", ["cpreb", "crevb"], ["betweenC"]),
        # legs and full path
        helper.make_node("And", ["betweenR", "c8b"], ["vert"]),
        helper.make_node("And", ["r2b", "betweenC"], ["horiz"]),
        helper.make_node("Or", ["vert", "horiz"], ["path"]),
        # endpoint cells via outer products of their row & col indicators
        helper.make_node("And", ["r8b", "c8b"], ["ch8b"]),
        helper.make_node("And", ["r2b", "c2b"], ["ch2b"]),
        # label map: path->4, endpoints win (2, then 8), padding -> 255
        helper.make_node("Where", ["path", "u4", "u0"], ["t4"]),
        helper.make_node("Where", ["ch2b", "u2", "t4"], ["t2"]),
        helper.make_node("Where", ["ch8b", "u8", "t2"], ["t8"]),
        helper.make_node("Where", ["present", "t8", "sent"], ["M"]),
        # one-hot of the label map -> (1,10,30,30) bool output (FREE)
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t335_Lpath",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
