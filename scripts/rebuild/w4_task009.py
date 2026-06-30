#!/usr/bin/env python3
"""Task 009 minimal rebuild: connect same-colored cells in a grid-of-cells.

Rule (verified 265/265 in numpy on train+test+arc-gen):
The grid is a lattice of 2x2 colored cells separated by 1-wide grid lines
(line color varies per grid: 1 or 8). Cell (r,c) sits at pixels
(3r+{0,1}, 3c+{0,1}); grid lines occupy rows/cols == 2 (mod 3). For every
content color (1..9) and every row-band, if that color appears in >=2 cells
of the band, fill all cells between the leftmost and rightmost occurrence
with that color; likewise per column-band. Grid lines and background (0)
unchanged. ("Connect each pair of same-colored cells with a bar.")

Graph (opset 12). To golf memory, everything that can be bool is bool; the
only float work is two CumSum's (one per axis) over the small (1,10,10,10)
cell tensor; the at-or-after test reuses ReduceSum so no reverse CumSum.
  inb      = input>0  (bool, reused for cell sampling and grid-line restore)
  C        = inb sampled at the cell lattice (rows/cols 0::3) -> (1,10,10,10)
  fill[ch] = (exists-before AND exists-after) along cellcol OR cellrow,
             forced False on channel 0
  newC[ch>=1] = C OR fill ; newC[0] = C[0] AND NOT(any fill in cell)
  up       = newC gathered back to 30x30 (cell index per pixel)
  output   = (up AND content) OR (inb AND grid-line)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task009.onnx"
TASK = 9

RIDX = np.array([i // 3 if i % 3 < 2 else 0 for i in range(30)], np.int64)
CONTENT = np.array([[(i % 3 < 2 and j % 3 < 2)
                     for j in range(30)] for i in range(30)], np.bool_)
CHMASK = np.zeros((1, 10, 1, 1), np.bool_)
CHMASK[0, 1:, 0, 0] = True


def build():
    init = [
        numpy_helper.from_array(np.array([0], np.int64), "z0"),
        numpy_helper.from_array(np.array([30], np.int64), "e30"),
        numpy_helper.from_array(np.array([3], np.int64), "st3"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2v"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3v"),
        numpy_helper.from_array(np.array(2, np.int64), "ax2"),
        numpy_helper.from_array(np.array(3, np.int64), "ax3"),
        numpy_helper.from_array(np.array(0.0, np.float32), "fz"),
        numpy_helper.from_array(RIDX, "ridx"),
        numpy_helper.from_array(CONTENT.reshape(1, 1, 30, 30), "content"),
        numpy_helper.from_array(CHMASK, "chmask"),
    ]
    n = []

    # input (float 0/1) -> uint8 directly (reused for grid-line restore & cells)
    n += [
        helper.make_node("Cast", ["input"], ["inb"], to=TensorProto.UINT8),
        helper.make_node("Slice", ["inb", "z0", "e30", "ax2v", "st3"], ["cr"]),
        helper.make_node("Slice", ["cr", "z0", "e30", "ax3v", "st3"], ["Cu"]),
        helper.make_node("Cast", ["Cu"], ["C"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["Cu"], ["Cflt"], to=TensorProto.FLOAT),
    ]

    # per-axis fill via one CumSum + ReduceSum (suffix = total - prefix + C)
    def line_fill(axis_scalar, p):
        # forward cumsum (exists at-or-before) and reverse cumsum (at-or-after)
        n.append(helper.make_node("CumSum", ["Cflt", axis_scalar], [p + "cs"]))
        n.append(helper.make_node("Greater", [p + "cs", "fz"], [p + "le"]))
        n.append(helper.make_node("CumSum", ["Cflt", axis_scalar], [p + "rs"],
                                  reverse=1))
        n.append(helper.make_node("Greater", [p + "rs", "fz"], [p + "re"]))
        n.append(helper.make_node("And", [p + "le", p + "re"], [p + "fill"]))
        return p + "fill"

    rf = line_fill("ax3", "row")
    cf = line_fill("ax2", "col")
    n.append(helper.make_node("Or", [rf, cf], ["fraw"]))
    n.append(helper.make_node("And", ["fraw", "chmask"], ["fill"]))

    # anyfill (over channels) bool (1,1,10,10)
    n.append(helper.make_node("Cast", ["fill"], ["fillu"], to=TensorProto.UINT8))
    n.append(helper.make_node("ReduceMax", ["fillu"], ["anyu"],
                              axes=[1], keepdims=1))
    n.append(helper.make_node("Cast", ["anyu"], ["anyfill"], to=TensorProto.BOOL))
    n.append(helper.make_node("Not", ["anyfill"], ["noany"]))

    # newC = (C OR fill) AND (NOT anyfill OR chmask)
    n.append(helper.make_node("Or", ["C", "fill"], ["cf2"]))
    n.append(helper.make_node("Or", ["noany", "chmask"], ["keepmask"]))
    n.append(helper.make_node("And", ["cf2", "keepmask"], ["newC"]))

    # newC -> uint8, upsample to 30x30
    n.append(helper.make_node("Cast", ["newC"], ["newCu"], to=TensorProto.UINT8))
    n.append(helper.make_node("Gather", ["newCu", "ridx"], ["ur"], axis=2))
    n.append(helper.make_node("Gather", ["ur", "ridx"], ["up"], axis=3))

    # output = content ? up : inb   (uint8, thresholded >0 by harness; FREE)
    n.append(helper.make_node("Where", ["content", "up", "inb"], ["output"]))

    graph = helper.make_graph(
        n, "t009_connect",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
