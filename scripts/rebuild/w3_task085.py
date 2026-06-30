#!/usr/bin/env python3
"""Task 85 minimal rebuild: punch alternating holes in rectangle middle rows.

Rule (verified 265/265 in numpy): the grid holds several axis-aligned solid
rectangles (each 3 rows tall, odd width, single color; never two rectangles
share a row, rectangles may touch vertically but then differ in color). For
every rectangle the MIDDLE row is rewritten to an alternating color/0 pattern
that starts with color at the rectangle's left edge (offset 0 kept, offset 1
cleared, offset 2 kept, ...). Everything else is unchanged.

A cell (r,c) is cleared to 0 iff
  middle: g[r,c] != 0 and g[r,c] == g[r-1,c] == g[r+1,c]   (same-colour above & below)
  odd   : its 0-based offset from the left edge of its same-colour run is odd.
Because exactly one rectangle occupies any given middle row, the offset equals
the cumulative count along the row of the "continues-run" indicator
  cont[r,c] = (g[r,c] != 0) and (g[r,c] == g[r,c-1]),
so parity(offset) = parity( sum_{c'<=c} cont[r,c'] ), computed as a single
MatMul against a lower-triangular ones matrix.

Graph (opset 12, ir_version 8):
  g32 = Conv1x1(input, [0..9])                 (1,1,30,30) f32  value grid
  g   = Cast(g32 -> uint8)                      (1,1,30,30) u8
  ab  = Pad(Slice(g, h 0:29), top=1, 0)         (1,1,30,30) u8   g[r-1,c]
  be  = Pad(Slice(g, h 1:30), bot=1, 0)         (1,1,30,30) u8   g[r+1,c]
  le  = Pad(Slice(g, w 0:29), left=1, 0)        (1,1,30,30) u8   g[r,c-1]
  nz  = Greater(g32, 0.5)                        (1,1,30,30) bool present mask
  mEa = Equal(g, ab); mEb = Equal(g, be)         (1,1,30,30) bool vertical match
  mid = And(And(nz, mEa), mEb)                   (1,1,30,30) bool middle-row cell
  cEl = Equal(g, le); cont = And(nz, cEl)        (1,1,30,30) bool continues run
  contf = Cast(cont -> f16)                      (1,1,30,30) f16
  cs  = MatMul(contf, Tri)                       (1,1,30,30) f16  offset = sum cont
  odd = Cast(Mod(Cast(cs,i32), 2) -> bool)       (1,1,30,30) bool offset odd
  clr = And(mid, odd)                            (1,1,30,30) bool cell to clear
  out = Where(clr, e0(1,10,1,1), inputBool)      (1,10,30,30) bool FREE output
where inputBool = Cast(input -> bool) and e0 = [1,0,..,0]^T one-hot of colour 0.
Clearing a cell flips it to colour 0; channels 1..9 turn off, channel 0 turns on.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task085.onnx"
TASK = 85


def build():
    Tri = np.triu(np.ones((30, 30), np.float16))  # Tri[c', c]=1 if c'<=c
    # cs[r,c] = sum_{c'} contf[r,c']*Tri[c',c] = sum_{c'<=c} cont -> offset incl.
    e0 = np.zeros((1, 10, 1, 1), np.float32)
    e0[0, 0] = 1.0

    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w_val"),
        numpy_helper.from_array(Tri.reshape(1, 1, 30, 30), "Tri"),
        numpy_helper.from_array(np.array(2, np.uint8), "two"),
        numpy_helper.from_array(e0, "e0"),
        # slice/pad helpers
        numpy_helper.from_array(np.array([0], np.int64), "z"),
        numpy_helper.from_array(np.array([29], np.int64), "k29"),
        numpy_helper.from_array(np.array([1], np.int64), "o1"),
        numpy_helper.from_array(np.array([30], np.int64), "k30"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(
            np.array([0, 0, 1, 0, 0, 0, 0, 0], np.int64), "pad_top"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 1, 0], np.int64), "pad_bot"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 1, 0, 0, 0, 0], np.int64), "pad_left"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w_val"], ["g32"]),
        helper.make_node("Cast", ["g32"], ["g"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["g"], ["nz"], to=TensorProto.BOOL),
        # above: g[r-1,c]  = slice rows 0:29, pad a row on top
        helper.make_node("Slice", ["g", "z", "k29", "ax2"], ["g_h0"]),
        helper.make_node("Pad", ["g_h0", "pad_top", "u0"], ["ab"]),
        # below: g[r+1,c] = slice rows 1:30, pad a row on bottom
        helper.make_node("Slice", ["g", "o1", "k30", "ax2"], ["g_h1"]),
        helper.make_node("Pad", ["g_h1", "pad_bot", "u0"], ["be"]),
        # left: g[r,c-1] = slice cols 0:29, pad a col on left
        helper.make_node("Slice", ["g", "z", "k29", "ax3"], ["g_w0"]),
        helper.make_node("Pad", ["g_w0", "pad_left", "u0"], ["le"]),
        helper.make_node("Equal", ["g", "ab"], ["mEa"]),
        helper.make_node("Equal", ["g", "be"], ["mEb"]),
        helper.make_node("And", ["nz", "mEa"], ["t1"]),
        helper.make_node("And", ["t1", "mEb"], ["mid"]),
        helper.make_node("Equal", ["g", "le"], ["cEl"]),
        helper.make_node("And", ["nz", "cEl"], ["cont"]),
        helper.make_node("Cast", ["cont"], ["contf"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["contf", "Tri"], ["cs"]),
        helper.make_node("Cast", ["cs"], ["csu"], to=TensorProto.UINT8),
        helper.make_node("Mod", ["csu", "two"], ["par"]),
        helper.make_node("Cast", ["par"], ["odd"], to=TensorProto.BOOL),
        helper.make_node("And", ["mid", "odd"], ["clr"]),
        helper.make_node("Where", ["clr", "e0", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t085_alt_middle",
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
