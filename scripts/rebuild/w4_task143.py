#!/usr/bin/env python3
"""Task 143 minimal rebuild: recolor the shape matching the template to color 5.

Rule (verified 266/266 in numpy on train+test+arc-gen):
  The grid is always 10x10. A color-5 L-border sits at rows0-3/cols0-3; inside the
  top-left 3x3 box (rows0-2,cols0-2) is a small monochrome "template" shape. Exactly
  one other scattered monochrome shape is congruent (translation only) to the template
  and gets recolored to 5 (all its cells -> 5); everything else is unchanged.

  Detection by a translation-invariant fingerprint: for each color k, normalize its
  cells to their own bounding-box top-left (subtract per-color minrow/mincol) and form
  the 9-bit pattern bitmask = sum_cells 2^(relrow*3 + relcol). The template color is the
  (non bg/border) color present in the box; the matched color is the other (!=5) color
  with the same bitmask. Recolor that color's cells to 5 (corner box masked so the
  template itself is never recolored). Over-sized shapes get a bitmask >= 2^9 > any
  template bitmask (<=2^8), so they never match; fp16 inf from absent/background colors
  is harmless because those colors are excluded by the keep/box gates.

  The weight 2^(relrow*3+relcol) is factored as 2^(3*relrow) * 2^relcol so the per-cell
  exponent grids stay (1,10,10,1) and (1,10,1,10); only their broadcast product and the
  one-hot grid live at full (1,10,10,10). All shapes static; opset 12, ir_version 8.
"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task143.onnx"
TASK = 143
H16 = TensorProto.FLOAT16
BOOL = TensorProto.BOOL


def f16(arr, name):
    return numpy_helper.from_array(np.asarray(arr, np.float16), name)


def build():
    row = np.arange(10, dtype=np.float16).reshape(1, 1, 10, 1)
    col = np.arange(10, dtype=np.float16).reshape(1, 1, 1, 10)
    keep = np.ones((1, 10, 1, 1), np.float16)   # candidacy: drop bg(0) and border(5)
    keep[0, 0, 0, 0] = 0.0
    keep[0, 5, 0, 0] = 0.0
    corner = np.ones((1, 1, 10, 10), np.bool_)  # rows0-3 & cols0-3 never recolored
    corner[0, 0, 0:4, 0:4] = False
    oh5 = np.zeros((1, 10, 1, 1), np.float16)    # channel-5 one-hot (fp16)
    oh5[0, 5, 0, 0] = 1.0

    init = [
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([1, 10, 10, 10], np.int64), "ends"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "axes"),
        f16(row, "row"),
        f16(col, "col"),
        f16(99.0, "BIG"),
        f16(2.0, "two"),
        f16(3.0, "three"),
        f16(0.0, "zero"),
        f16(60000.0, "cap"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        f16(keep, "keep"),
        numpy_helper.from_array(corner, "corner"),
        f16(oh5, "oh5"),
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "bstart"),
        numpy_helper.from_array(np.array([1, 10, 3, 3], np.int64), "bend"),
    ]

    nodes = [
        # one-hot grid cropped to 10x10 (float32 from input), and bool copy
        helper.make_node("Slice", ["input", "starts", "ends", "axes"], ["M32"]),
        helper.make_node("Cast", ["M32"], ["Mb"], to=BOOL),
        # per-color bbox top-left via small row/col occupancy reductions
        helper.make_node("ReduceMax", ["M32"], ["rmax"], axes=[3], keepdims=1),
        helper.make_node("Cast", ["rmax"], ["rhasb"], to=BOOL),
        helper.make_node("Where", ["rhasb", "row", "BIG"], ["rvs"]),
        helper.make_node("ReduceMin", ["rvs"], ["minr"], axes=[2], keepdims=1),
        helper.make_node("ReduceMax", ["M32"], ["cmax"], axes=[2], keepdims=1),
        helper.make_node("Cast", ["cmax"], ["chasb"], to=BOOL),
        helper.make_node("Where", ["chasb", "col", "BIG"], ["cvs"]),
        helper.make_node("ReduceMin", ["cvs"], ["minc"], axes=[3], keepdims=1),
        # separable weights wr=2^(3*relr) (1,10,10,1), wc=2^relc (1,10,1,10),
        # both clamped to a finite cap so absent cells never form 0*inf=nan; real
        # shapes (bbox<=3) keep exact small weights, over-sized shapes get a row
        # weight >=512 -> bitmask > any template bitmask (<=511), so never match.
        helper.make_node("Sub", ["row", "minr"], ["relr"]),
        helper.make_node("Sub", ["col", "minc"], ["relc"]),
        helper.make_node("Mul", ["relr", "three"], ["relr3"]),
        helper.make_node("Pow", ["two", "relr3"], ["wr0"]),
        helper.make_node("Min", ["wr0", "cap"], ["wr"]),
        helper.make_node("Pow", ["two", "relc"], ["wc0"]),
        helper.make_node("Min", ["wc0", "cap"], ["wc"]),
        # bitmask per color = sum_r wr_r * sum_c [cell on] * wc_c (separable, one big tensor)
        helper.make_node("Where", ["Mb", "wc", "zero"], ["cwc"]),  # (1,10,10,10)
        helper.make_node("ReduceSum", ["cwc"], ["partial"], axes=[3], keepdims=1),
        helper.make_node("Mul", ["partial", "wr"], ["bmpart"]),
        helper.make_node("ReduceSum", ["bmpart"], ["bm"], axes=[2], keepdims=1),
        # template bitmask = bm of the (non bg/border) color present in the box
        helper.make_node("Slice", ["M32", "bstart", "bend", "axes"], ["box"]),
        helper.make_node("ReduceSum", ["box"], ["boxcnt"], axes=[2, 3], keepdims=1),
        helper.make_node("Less", ["zerof", "boxcnt"], ["inbox"]),
        helper.make_node("Cast", ["keep"], ["keepb"], to=BOOL),
        helper.make_node("And", ["inbox", "keepb"], ["istmpl"]),
        helper.make_node("Where", ["istmpl", "bm", "zero"], ["tbmsel"]),
        helper.make_node("ReduceSum", ["tbmsel"], ["tbm"], axes=[1], keepdims=1),
        # matched colors: equal bitmask, candidate, not the box color
        helper.make_node("Equal", ["bm", "tbm"], ["eqbm"]),
        helper.make_node("Not", ["inbox"], ["notbox"]),
        helper.make_node("And", ["eqbm", "keepb"], ["mm1"]),
        helper.make_node("And", ["mm1", "notbox"], ["match"]),     # (1,10,1,1) bool
        # recolor mask R (1,1,10,10): a matched color present, minus corner box
        helper.make_node("Where", ["Mb", "matchf", "zero"], ["selmf"]),
        helper.make_node("ReduceMax", ["selmf"], ["Rf"], axes=[1], keepdims=1),
        helper.make_node("Cast", ["Rf"], ["Rrb"], to=BOOL),
        helper.make_node("And", ["Rrb", "corner"], ["R"]),
        # output: at recolored cells emit one-hot channel 5; elsewhere keep input
        helper.make_node("Cast", ["M32"], ["Mf"], to=H16),
        helper.make_node("Where", ["R", "oh5", "Mf"], ["out10f"]),
        helper.make_node("Pad", ["out10f", "pads"], ["output"]),
    ]
    # matchf: cast match(bool) -> fp16 for the masked select
    nodes.insert([n.output[0] for n in nodes].index("match") + 1,
                 helper.make_node("Cast", ["match"], ["matchf"], to=H16))

    graph = helper.make_graph(
        nodes, "t143",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", H16, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


if __name__ == "__main__":
    build()
