#!/usr/bin/env python3
"""Task 348 minimal rebuild: upward alternating triangle from a vertical bar.

Rule (verified 265/265 in numpy): input is a single vertical bar of color 7 in
column c, rows 0..H-1 (bar height H). The tip is at row H-1. Above the tip a
triangle expands: at row r the half-width is d = (H-1)-r, filling columns
c-d..c+d (clipped to the grid). Within the triangle a cell at column j is color 7
if (j-c) is even, color 8 if (j-c) is odd. Everything else (and all padding)
stays background.

Active(r,j)  := ((H-1)-r) - |j-c| >= 0   AND   cell is inside the real grid.
even(j-c)    := parity(j) == parity(c)   (column-only constant compared to scalar)

Quantities are all derived generally from the input (no hard-coded sizes/colors):
  c, H from the bar channel; present mask from the channel sum (channel 0 marks
  real background, padding is all-zero) so the triangle is masked to the grid and
  never leaks into padding columns.

Graph (opset 12). All per-column intermediates are (1,1,1,30); only the broadcast
combinations and masks are (1,1,30,30) bool. Output built by Pad(Concat[m7,m8]).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task348.onnx"
TASK = 348


def build():
    Jcol = np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30)   # column index
    Jpar = (np.arange(30) % 2).astype(np.float32).reshape(1, 1, 1, 30)  # j parity
    Rcol = np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1)   # row index

    init = [
        numpy_helper.from_array(Jcol, "Jcol"),
        numpy_helper.from_array(Jpar, "Jpar"),
        numpy_helper.from_array(Rcol, "Rcol"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.array(99.0, np.float32), "big"),
        numpy_helper.from_array(np.array(7, np.uint8), "c7"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(0, np.uint8), "c0"),
        numpy_helper.from_array(np.array(250, np.uint8), "sent"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    # Conv that sums channel-7 (the bar) over all 30 rows -> per-column bar count.
    convw = np.zeros((1, 10, 30, 1), np.float32)
    convw[0, 7, :, 0] = 1.0
    init.append(numpy_helper.from_array(convw, "convw"))

    nodes = [
        # per-column bar count (value H at column c, 0 elsewhere) -> (1,1,1,30)
        helper.make_node("Conv", ["input", "convw"], ["col7"]),
        # total cells per column = grid height for real columns, 0 for padding
        helper.make_node("ReduceSum", ["input"], ["totc"], axes=[1, 2], keepdims=1),  # (1,1,1,30)
        # H = max bar count ; c = sum(j*count)/H
        helper.make_node("ReduceMax", ["col7"], ["H"], axes=[3], keepdims=1),        # (1,1,1,1)
        helper.make_node("Mul", ["col7", "Jcol"], ["jw"]),
        helper.make_node("ReduceSum", ["jw"], ["jsum"], axes=[3], keepdims=1),
        helper.make_node("Div", ["jsum", "H"], ["c"]),                               # (1,1,1,1)
        # |j-c|  (per-column); columns outside the grid get |.|=99 so they never fire
        helper.make_node("Sub", ["Jcol", "c"], ["diff"]),                            # (1,1,1,30)
        helper.make_node("Abs", ["diff"], ["ad0"]),
        # column presence: total cells per column > 0
        helper.make_node("Greater", ["totc", "zero"], ["colp"]),                     # (1,1,1,30) bool
        helper.make_node("Where", ["colp", "ad0", "big"], ["ad"]),                   # (1,1,1,30)
        # triangle (clipped to grid columns): (H-1) - r >= |j-c|
        helper.make_node("Sub", ["H", "one"], ["Hm1"]),
        helper.make_node("Sub", ["Hm1", "Rcol"], ["trow"]),                          # (1,1,30,1)
        helper.make_node("GreaterOrEqual", ["trow", "ad"], ["pact"]),                # (1,1,30,30) bool
        # row presence: number of real rows = grid height = max total cells over columns
        helper.make_node("ReduceMax", ["totc"], ["Hg"], axes=[3], keepdims=1),       # (1,1,1,1)
        helper.make_node("Less", ["Rcol", "Hg"], ["rowp"]),                          # (1,1,30,1) bool
        # base label: 0(bg, present) / 250(padding); built from tiny column base + row mask
        helper.make_node("Where", ["colp", "c0", "sent"], ["colbase"]),              # (1,1,1,30) uint8
        helper.make_node("Where", ["rowp", "colbase", "sent"], ["base"]),            # (1,1,30,30) uint8
        # parity: even(j-c) <=> parity(j)==parity(c) ; per-column color 7/8 (tiny)
        helper.make_node("Mod", ["c", "two"], ["cpar"], fmod=1),
        helper.make_node("Equal", ["Jpar", "cpar"], ["even"]),                       # (1,1,1,30)
        helper.make_node("Where", ["even", "c7", "c8"], ["pcolor"]),                 # (1,1,1,30) uint8
        # overlay triangle colors onto base
        helper.make_node("Where", ["pact", "pcolor", "base"], ["lab"]),              # (1,1,30,30) uint8
        helper.make_node("Equal", ["lab", "rng"], ["output"]),                       # (1,10,30,30)
    ]

    graph = helper.make_graph(
        nodes, "t348_triangle",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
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
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
