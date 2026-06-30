#!/usr/bin/env python3
"""Task 213 minimal rebuild: stripe -> NxN color square.

Rule (verified 265/265 in numpy mirroring the exact graph ops):
The grid contains evenly-spaced (period 3) monochrome stripes -- horizontal rows
OR vertical columns -- each a single color in {1,2,3,4,6,7,8,9} (colors 0 and 5
never appear in the output; a color-5 rectangle is decorative and is ignored).
Project the grid to a value line (per-row / per-col max, treating colors 0 and 5
as 0).  Orientation is horizontal iff there are fewer nonzero rows than nonzero
cols.  MaxPool the chosen 30-line in groups of 3 -> 10 cells, the leading N of
which are the stripe colors in order (rest 0, N<=7, period is always exactly 3).
Output is N x N filled so (horizontal) row r has color seq[r], else col c has
color seq[c].

Graph (opset 12).  Everything is (1,1,...) so the final broadcast Equal IS the
graph output (free).  Colour grids are fp16; biggest intermediates are five
(1,1,30,30) fp16 maps + the fp32 value plane.

  vp     = Conv(input, cidx 1x1, 10 params)            (1,1,30,30) fp32
  rmax   = ReduceMax(vp, axis=3)                        (1,1,30,1)
  cmax   = ReduceMax(vp, axis=2)                        (1,1,1,30)
  Rp     = MaxPool(rmax, k=(3,1), s=(3,1))              (1,1,10,1) row colours
  Cp     = MaxPool(cmax, k=(1,3), s=(1,3))              (1,1,1,10) col colours
  nrz/ncz= ReduceSum(rmax>0)/(cmax>0) ; h = nrz < ncz   scalars (horizontal)
  Nh/Nv  = #nz(Rp)/#nz(Cp) ; N = Where(h,Nh,Nv)         scalar box size
  pmR    = arange30col < N        (1,1,30,1) bool ; pmC = arange30row < N (1,1,1,30)
  Rrow   = Pad(Rp, axis2 +20)     (1,1,30,1)   row colour per r
  Ccol   = Pad(Cp, axis3 +20)     (1,1,1,30)   col colour per c
  Gh     = Rrow * pmC   (1,1,30,30) ; Gv = Ccol * pmR (1,1,30,30)
  G      = Where(h, Gh, Gv)        (1,1,30,30)
  Gs     = Where(G>0, G, -1)       (1,1,30,30)   sentinel where no colour
  output = Equal(Gs, chan (1,10,1,1))  (1,10,30,30) bool   <- graph output (free)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task213.onnx"
TASK = 213

F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT


def build():
    cidx = np.array([0, 1, 2, 3, 4, 0, 6, 7, 8, 9], np.float32).reshape(1, 10, 1, 1)
    arange_col = np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1)  # along rows
    arange_row = np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30)  # along cols
    init = [
        numpy_helper.from_array(cidx, "cidx"),
        numpy_helper.from_array(arange_col, "arCol"),
        numpy_helper.from_array(arange_row, "arRow"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 0], np.int64), "padR"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 0, 20], np.int64), "padC"),
        numpy_helper.from_array(np.array(0.0, np.float16), "z16"),
        # channel 0 maps to sentinel 100 (never matched) so background G==0 fires
        # no channel; colours 1..9 map to themselves. Output never contains 0 or 5.
        numpy_helper.from_array(
            np.array([100, 1, 2, 3, 4, 5, 6, 7, 8, 9], np.float16).reshape(1, 10, 1, 1),
            "chan"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "cidx"], ["vp"]),               # (1,1,30,30) f32
        helper.make_node("ReduceMax", ["vp"], ["rmax32"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["vp"], ["cmax32"], axes=[2], keepdims=1),
        helper.make_node("Cast", ["rmax32"], ["rmax"], to=F16),            # (1,1,30,1)
        helper.make_node("Cast", ["cmax32"], ["cmax"], to=F16),            # (1,1,1,30)
        helper.make_node("MaxPool", ["rmax"], ["Rp"],
                         kernel_shape=[3, 1], strides=[3, 1]),             # (1,1,10,1)
        helper.make_node("MaxPool", ["cmax"], ["Cp"],
                         kernel_shape=[1, 3], strides=[1, 3]),             # (1,1,1,10)
        # orientation
        helper.make_node("Greater", ["rmax", "z16"], ["rnz"]),
        helper.make_node("Greater", ["cmax", "z16"], ["cnz"]),
        helper.make_node("Cast", ["rnz"], ["rnzf"], to=F16),
        helper.make_node("Cast", ["cnz"], ["cnzf"], to=F16),
        helper.make_node("ReduceSum", ["rnzf"], ["nrz"], axes=[0, 1, 2, 3], keepdims=0),
        helper.make_node("ReduceSum", ["cnzf"], ["ncz"], axes=[0, 1, 2, 3], keepdims=0),
        helper.make_node("Less", ["nrz", "ncz"], ["h"]),                   # scalar bool
        # N (box size)
        helper.make_node("Greater", ["Rp", "z16"], ["Rpnz"]),
        helper.make_node("Greater", ["Cp", "z16"], ["Cpnz"]),
        helper.make_node("Cast", ["Rpnz"], ["Rpnzf"], to=F16),
        helper.make_node("Cast", ["Cpnz"], ["Cpnzf"], to=F16),
        helper.make_node("ReduceSum", ["Rpnzf"], ["Nh"], axes=[0, 1, 2, 3], keepdims=0),
        helper.make_node("ReduceSum", ["Cpnzf"], ["Nv"], axes=[0, 1, 2, 3], keepdims=0),
        helper.make_node("Where", ["h", "Nh", "Nv"], ["N"]),               # scalar
        # box masks: 1.0 where index < N (rows along axis2, cols along axis3)
        helper.make_node("Less", ["arCol", "N"], ["pmR"]),                 # (1,1,30,1) bool
        helper.make_node("Less", ["arRow", "N"], ["pmC"]),                 # (1,1,1,30) bool
        helper.make_node("Cast", ["pmR"], ["pmRf"], to=F16),
        helper.make_node("Cast", ["pmC"], ["pmCf"], to=F16),
        # colour vectors padded to length 30
        helper.make_node("Pad", ["Rp", "padR", "z16"], ["Rrow"]),          # (1,1,30,1)
        helper.make_node("Pad", ["Cp", "padC", "z16"], ["Ccol"]),          # (1,1,1,30)
        # single-grid colour field: U(rows) * V(cols).
        #   horizontal: U=Rrow (0 for r>=N), V=col-in-box  -> Rseq[r] inside box
        #   vertical  : U=row-in-box, V=Ccol (0 for c>=N)  -> Cseq[c] inside box
        helper.make_node("Where", ["h", "Rrow", "pmRf"], ["U"]),           # (1,1,30,1)
        helper.make_node("Where", ["h", "pmCf", "Ccol"], ["V"]),           # (1,1,1,30)
        helper.make_node("Mul", ["U", "V"], ["G"]),                        # (1,1,30,30)
        helper.make_node("Equal", ["G", "chan"], ["output"]),              # (1,10,30,30)
    ]
    graph = helper.make_graph(
        nodes, "t213_stripe",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
