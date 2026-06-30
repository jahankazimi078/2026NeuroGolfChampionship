#!/usr/bin/env python3
"""Task 8 minimal rebuild: slide the 2-shape to the 8-block.

Rule (verified 266/266 in numpy): grids hold exactly one 2-shape and one solid
8-block (colors {0,2,8}, sizes 8..16 anchored top-left).  If the column ranges of
the two bounding boxes overlap, the 2-shape slides vertically; otherwise it
slides horizontally, in each case until it is edge-adjacent to the 8-block.  The
8-block never moves and the slid 2-shape never overlaps it.  So the whole map is
a pure translation of channel-2 by an integer vector (dr,dc) plus an unchanged
channel-8.

Construction (no per-example lookup; bbox-extreme + selection-matrix math, all
on 16x16 fp16 tensors; grids are anchored top-left within 16x16):
  X2,X8   = input channels 2,8 cropped to 16x16  (direct channel+spatial Slice)
  present = sum over channels cropped to 16x16  (1 inside grid, 0 in pad)
  bbox extremes (r2a..c8b) via ReduceMax/ReduceMin of masked index vectors
  cov  = colranges overlap = min(c2b,c8b) >= max(c2a,c8a)
  dr   = cov ? (2 above 8 ? r8a-1-r2b : r8b+1-r2a) : 0
  dc   = cov ? 0 : (2 left of 8 ? c8a-1-c2b : c8b+1-c2a)
  A[i,g]    = (i-dr == g)        row-shift selection (16,16)
  Bcol[c,j] = (c == j-dc)        col-shift selection (16,16)
  T    = (A @ X2) @ Bcol         translated channel-2
  V    = where(present, 2*T + 8*X8, -1)     value plane, -1 sentinel outside grid
  out  = Equal(Pad(V,-1 -> 30x30), arange10)  (free bool output)
Graph is opset 12, ir_version 8.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task008.onnx"
TASK = 8
F16 = TensorProto.FLOAT16
N = 16


def build():
    ar = np.arange(N, dtype=np.float16)
    init = [
        # direct channel+spatial slices (1,1,16,16) from input
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "x0s"),
        numpy_helper.from_array(np.array([1, N, N], np.int64), "x0e"),
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "x2s"),
        numpy_helper.from_array(np.array([3, N, N], np.int64), "x2e"),
        numpy_helper.from_array(np.array([8, 0, 0], np.int64), "x8s"),
        numpy_helper.from_array(np.array([9, N, N], np.int64), "x8e"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "csax"),
        # index vectors
        numpy_helper.from_array(ar, "ar1d"),                   # (16,)
        numpy_helper.from_array(ar.reshape(N, 1), "rc"),       # (16,1)
        numpy_helper.from_array(ar.reshape(1, N), "gr"),       # (1,16)
        numpy_helper.from_array(np.float16(99), "big"),
        numpy_helper.from_array(np.float16(0), "zero"),
        numpy_helper.from_array(np.float16(1), "one"),
        numpy_helper.from_array(np.float16(2), "two"),
        numpy_helper.from_array(np.float16(8), "eight"),
        numpy_helper.from_array(np.uint8(200), "sent"),   # out-of-grid sentinel
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "ar10"),
    ]

    nodes = [
        # ---- channels 0,2,8 cropped to 16x16 (colors are only {0,2,8}) ----
        helper.make_node("Slice", ["input", "x0s", "x0e", "csax"], ["X0c"]),
        helper.make_node("Slice", ["input", "x2s", "x2e", "csax"], ["X2c"]),
        helper.make_node("Slice", ["input", "x8s", "x8e", "csax"], ["X8c"]),
        helper.make_node("Cast", ["X0c"], ["X0c16"], to=F16),
        helper.make_node("Cast", ["X2c"], ["X2c16"], to=F16),
        helper.make_node("Cast", ["X8c"], ["X8c16"], to=F16),
        helper.make_node("Squeeze", ["X0c16"], ["X0"], axes=[0, 1]),  # (16,16)
        helper.make_node("Squeeze", ["X2c16"], ["X2"], axes=[0, 1]),  # (16,16)
        helper.make_node("Squeeze", ["X8c16"], ["X8"], axes=[0, 1]),  # (16,16)
        # present (1 inside grid) = X0 | X2 | X8  (every in-grid cell is 0/2/8)
        helper.make_node("Add", ["X0", "X2"], ["p02"]),
        helper.make_node("Add", ["p02", "X8"], ["psum"]),            # (16,16)
        helper.make_node("Greater", ["psum", "zero"], ["presb"]),

        # ---- bbox extremes of X2 ----
        helper.make_node("ReduceMax", ["X2"], ["rh2"], axes=[1], keepdims=0),
        helper.make_node("ReduceMax", ["X2"], ["ch2"], axes=[0], keepdims=0),
        helper.make_node("Mul", ["rh2", "ar1d"], ["rh2i"]),
        helper.make_node("Mul", ["ch2", "ar1d"], ["ch2i"]),
        helper.make_node("ReduceMax", ["rh2i"], ["r2b"], keepdims=0),
        helper.make_node("ReduceMax", ["ch2i"], ["c2b"], keepdims=0),
        helper.make_node("Greater", ["rh2", "zero"], ["rh2b"]),
        helper.make_node("Greater", ["ch2", "zero"], ["ch2b"]),
        helper.make_node("Where", ["rh2b", "ar1d", "big"], ["rh2w"]),
        helper.make_node("Where", ["ch2b", "ar1d", "big"], ["ch2w"]),
        helper.make_node("ReduceMin", ["rh2w"], ["r2a"], keepdims=0),
        helper.make_node("ReduceMin", ["ch2w"], ["c2a"], keepdims=0),

        # ---- bbox extremes of X8 ----
        helper.make_node("ReduceMax", ["X8"], ["rh8"], axes=[1], keepdims=0),
        helper.make_node("ReduceMax", ["X8"], ["ch8"], axes=[0], keepdims=0),
        helper.make_node("Mul", ["rh8", "ar1d"], ["rh8i"]),
        helper.make_node("Mul", ["ch8", "ar1d"], ["ch8i"]),
        helper.make_node("ReduceMax", ["rh8i"], ["r8b"], keepdims=0),
        helper.make_node("ReduceMax", ["ch8i"], ["c8b"], keepdims=0),
        helper.make_node("Greater", ["rh8", "zero"], ["rh8b"]),
        helper.make_node("Greater", ["ch8", "zero"], ["ch8b"]),
        helper.make_node("Where", ["rh8b", "ar1d", "big"], ["rh8w"]),
        helper.make_node("Where", ["ch8b", "ar1d", "big"], ["ch8w"]),
        helper.make_node("ReduceMin", ["rh8w"], ["r8a"], keepdims=0),
        helper.make_node("ReduceMin", ["ch8w"], ["c8a"], keepdims=0),

        # ---- cov = colranges overlap = min(c2b,c8b) >= max(c2a,c8a) ----
        helper.make_node("Min", ["c2b", "c8b"], ["cbmin"]),
        helper.make_node("Max", ["c2a", "c8a"], ["camax"]),
        helper.make_node("GreaterOrEqual", ["cbmin", "camax"], ["cov"]),

        # ---- dr (vertical move) ----
        helper.make_node("Less", ["r2b", "r8a"], ["above"]),   # 2 above 8
        helper.make_node("Sub", ["r8a", "one"], ["r8am1"]),
        helper.make_node("Sub", ["r8am1", "r2b"], ["dr_up"]),  # r8a-1-r2b
        helper.make_node("Add", ["r8b", "one"], ["r8bp1"]),
        helper.make_node("Sub", ["r8bp1", "r2a"], ["dr_dn"]),  # r8b+1-r2a
        helper.make_node("Where", ["above", "dr_up", "dr_dn"], ["dr_v"]),

        # ---- dc (horizontal move) ----
        helper.make_node("Less", ["c2b", "c8a"], ["leftf"]),   # 2 left of 8
        helper.make_node("Sub", ["c8a", "one"], ["c8am1"]),
        helper.make_node("Sub", ["c8am1", "c2b"], ["dc_l"]),   # c8a-1-c2b
        helper.make_node("Add", ["c8b", "one"], ["c8bp1"]),
        helper.make_node("Sub", ["c8bp1", "c2a"], ["dc_r"]),   # c8b+1-c2a
        helper.make_node("Where", ["leftf", "dc_l", "dc_r"], ["dc_h"]),

        helper.make_node("Where", ["cov", "dr_v", "zero"], ["dr"]),
        helper.make_node("Where", ["cov", "zero", "dc_h"], ["dc"]),

        # ---- selection matrices and translation ----
        helper.make_node("Sub", ["rc", "dr"], ["rcmdr"]),       # (16,1)
        helper.make_node("Equal", ["rcmdr", "gr"], ["Ab"]),     # (16,16)
        helper.make_node("Cast", ["Ab"], ["A"], to=F16),
        helper.make_node("Sub", ["gr", "dc"], ["grmdc"]),       # (1,16)
        helper.make_node("Equal", ["rc", "grmdc"], ["Bb"]),     # (16,16)
        helper.make_node("Cast", ["Bb"], ["Bcol"], to=F16),
        helper.make_node("MatMul", ["A", "X2"], ["AX2"]),       # (16,16)
        helper.make_node("MatMul", ["AX2", "Bcol"], ["T"]),     # (16,16)

        # ---- value plane V (uint8) = where(present, 2*T + 8*X8, 200) ----
        helper.make_node("Mul", ["T", "two"], ["T2"]),
        helper.make_node("Mul", ["X8", "eight"], ["X88"]),
        helper.make_node("Add", ["T2", "X88"], ["Vraw"]),       # (16,16) fp16 {0,2,8}
        helper.make_node("Cast", ["Vraw"], ["Vu"], to=TensorProto.UINT8),
        helper.make_node("Where", ["presb", "Vu", "sent"], ["V"]),  # 200 outside grid

        # ---- decode: unsqueeze, pad to 30x30 (sentinel 200), Equal arange10 ----
        helper.make_node("Unsqueeze", ["V"], ["V1"], axes=[0, 1]),  # (1,1,16,16)
        helper.make_node("Pad", ["V1", "pads", "sent"], ["Vp"]),    # (1,1,30,30) u8
        helper.make_node("Equal", ["Vp", "ar10"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t008_slide_to_8",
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
          f"cost={mem + params} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
