#!/usr/bin/env python3
"""Task 55 minimal rebuild: tic-tac-toe band fill from two 8-rows and two 8-cols.

Rule (verified exact on all 263 in-range examples; 2 examples are >30 so skipped
by the harness): the input (colors {0,8} only) has exactly two full-8 rows and
two full-8 columns dividing the grid into a 3x3 band layout.  Classify every row
and every column as before(0) / between(1) / after(2) / line(3).  The output
color at (r,c) is LUT[rowclass(r)][colclass(c)] with:

    rowcls\\colcls   before  between  after  line
    before            0       2       0      8     (N band = 2)
    between           4       6       3      8     (W=4, center=6, E=3)
    after             0       1       0      8     (S band = 1)
    line              8       8       8      8

Corners (before/after x before/after) stay 0 (= background).  Cells outside the
grid (pad region) stay 0 on every channel.

Grid extent must be recovered from the 8-lines alone, because the input's in-grid
background (0) is indistinguishable from pad (0): a full row/col spans the whole
grid, so W = max over rows of (#8 in row) and H = max over cols of (#8 in col).

Graph (opset 12).  Intermediates kept tiny (uint8 / bool / 1-D):
  ch8   = Slice(input, ch 8)                      (1,1,30,30) f32  3600B
  rs    = ReduceSum(ch8, axes=[1,3])              (1,30)      f32  120B   row 8-counts
  cs    = ReduceSum(ch8, axes=[1,2])              (1,30)      f32  120B   col 8-counts
  Wm    = ReduceMax(rs)                           ()                grid width
  Hm    = ReduceMax(cs)                           ()                grid height
  rl    = Equal(rs, Wm)            (1,30) bool -> Cast int32         row-is-line
  cl    = Equal(cs, Hm)            (1,30) bool -> Cast int32         col-is-line
  rcum  = CumSum(rl, axis=1, exclusive=1)         (1,30) int32      lines before row
  ccum  = CumSum(cl, axis=1, exclusive=1)         (1,30) int32      lines before col
  ri    = Where(rlb, 3, rcum) -> Cast int64       (1,30)            row class 0..3
  cj    = Where(clb, 3, ccum) -> Cast int64       (1,30)            col class 0..3
  code  = Add(4*ri reshaped (30,1), cj reshaped (1,30))  (30,30) i64  7200B
  M     = Gather(LUT16 uint8, code)               (30,30) uint8     900B
  ingrid= And(rowidx<Hm, colidx<Wm)               (30,30) bool      900B
  Msel  = Where(ingrid, M, 250)                   (30,30) uint8     900B   250 = outside sentinel
  out   = Equal(Msel, colvec(1,10,1,1))           (1,10,30,30) bool  FREE output
Channel c fires iff Msel == c (colors 0..9); sentinel 250 matches nothing so the
pad region and any out-of-grid cell are all-false on every channel.
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task055.onnx"
TASK = 55

# Vertical mid-column band color by rowclass (ri): N=2,center=6,S=1 (line ri=3 unused).
VTAB = np.array([2, 6, 1, 0], dtype=np.uint8)
# Horizontal mid-row band color by colclass (cj): W=4,E=3 (cj=1 -> center via VTAB; 3 unused).
WTAB = np.array([4, 0, 3, 0], dtype=np.uint8)


def build():
    # Conv weights that read channel 8 of the (free) input and reduce one axis:
    #   Wr (1,10,1,30): full-width kernel -> rowsum of ch8 -> (1,1,30,1)
    #   Wc (1,10,30,1): full-height kernel -> colsum of ch8 -> (1,1,1,30)
    Wr = np.zeros((1, 10, 1, 30), np.float32)
    Wr[0, 8, 0, :] = 1.0
    Wc = np.zeros((1, 10, 30, 1), np.float32)
    Wc[0, 8, :, 0] = 1.0
    init = [
        numpy_helper.from_array(Wr, "Wr"),
        numpy_helper.from_array(Wc, "Wc"),
        numpy_helper.from_array(np.array(2, np.int64), "ax2"),
        numpy_helper.from_array(np.array(3, np.int64), "ax3"),
        numpy_helper.from_array(np.array(3, np.int32), "three"),
        numpy_helper.from_array(np.array(1, np.int32), "one"),
        numpy_helper.from_array(VTAB, "vtab"),
        numpy_helper.from_array(WTAB, "wtab"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(np.array(8, np.uint8), "eight"),
        numpy_helper.from_array(np.array(0.0, np.float32), "fzero"),
        numpy_helper.from_array(np.array(250, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "colvec"),
    ]
    nodes = [
        # ch8 row/col counts via Conv on the free input
        helper.make_node("Conv", ["input", "Wr"], ["rs"]),   # (1,1,30,1)
        helper.make_node("Conv", ["input", "Wc"], ["cs"]),   # (1,1,1,30)
        helper.make_node("ReduceMax", ["rs"], ["Wm"], keepdims=0),
        helper.make_node("ReduceMax", ["cs"], ["Hm"], keepdims=0),
        helper.make_node("Equal", ["rs", "Wm"], ["rlb"]),    # (1,1,30,1) bool  row-is-line
        helper.make_node("Equal", ["cs", "Hm"], ["clb"]),    # (1,1,1,30) bool  col-is-line
        helper.make_node("Cast", ["rlb"], ["rli"], to=TensorProto.INT32),
        helper.make_node("Cast", ["clb"], ["cli"], to=TensorProto.INT32),
        helper.make_node("CumSum", ["rli", "ax2"], ["rcum"], exclusive=1),
        helper.make_node("CumSum", ["cli", "ax3"], ["ccum"], exclusive=1),
        helper.make_node("Where", ["rlb", "three", "rcum"], ["ri"]),  # (1,1,30,1) class 0..3
        helper.make_node("Where", ["clb", "three", "ccum"], ["cj"]),  # (1,1,1,30)
        # 1-D band-color lookups + mid-band flags (all tiny)
        helper.make_node("Gather", ["vtab", "ri"], ["vrow"]),  # (1,1,30,1) uint8
        helper.make_node("Gather", ["wtab", "cj"], ["wcol"]),  # (1,1,1,30) uint8
        helper.make_node("Equal", ["ri", "one"], ["rowmid"]),  # (1,1,30,1) bool
        helper.make_node("Equal", ["cj", "one"], ["colmid"]),  # (1,1,1,30) bool
        # assemble color plane (broadcasts to (1,1,30,30))
        helper.make_node("Where", ["rowmid", "wcol", "zero"], ["inner1"]),
        helper.make_node("Where", ["colmid", "vrow", "inner1"], ["inner"]),
        helper.make_node("Or", ["rlb", "clb"], ["line"]),
        helper.make_node("Where", ["line", "eight", "inner"], ["body"]),
        # in-grid mask: a row/col is in-grid iff it contains any 8 (every in-grid
        # row crosses both vertical 8-lines -> >=2 eights; out-of-grid -> 0).
        helper.make_node("Greater", ["rs", "fzero"], ["rin"]),  # (1,1,30,1) bool
        helper.make_node("Greater", ["cs", "fzero"], ["cin"]),  # (1,1,1,30) bool
        helper.make_node("And", ["rin", "cin"], ["ingrid"]),    # (1,1,30,30) bool
        helper.make_node("Where", ["ingrid", "body", "sent"], ["final"]),
        helper.make_node("Equal", ["final", "colvec"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t055_tictactoe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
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
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
