#!/usr/bin/env python3
"""Task 256 minimal rebuild: diagonal staircase from a 2-bar.

Rule (verified 266/266 in numpy and at the one-hot level): the input has a single
horizontal bar of color 2, length L, starting at column 0 in row R (only colors
{0,2} appear). The output colors every cell (r,c) with r+c < R+L; the color is
3 for rows above R, 2 on row R, and 1 below R. All other in-grid cells are
background 0; the pad region (outside the actual HxW grid) stays empty.

Let T = R + L (the diagonal threshold). Per in-grid cell:
  mask = (c < T - r)                            # equivalent to r + c < T
  col  = 3 - [r>=R] - [r>R]                      # 3 above / 2 on / 1 below the bar
  M    = mask ? col : 0
Outside the actual HxW grid, V is set to a sentinel (255) so no channel fires;
the output is the free bool one-hot Equal(V, [0..9]).

Graph (opset 12, ir_version 8). Full-size (30x30) tensors are kept bool / uint8
so memory stays small; the only float full-size tensor is the in-grid mask.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task256.onnx"
TASK = 256


def build():
    rowidx = np.arange(30, dtype=np.int32).reshape(30, 1)   # r
    colidx = np.arange(30, dtype=np.int32).reshape(1, 30)    # c
    init = [
        numpy_helper.from_array(rowidx, "rowidx"),
        numpy_helper.from_array(colidx, "colidx"),
        numpy_helper.from_array(np.array([2], np.int64), "s2"),
        numpy_helper.from_array(np.array([3], np.int64), "e3"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array(1, np.uint8), "one"),
        numpy_helper.from_array(np.array(2, np.uint8), "two"),
        numpy_helper.from_array(np.array(3, np.uint8), "three"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # bar row-sums in channel 2 -> R and L
        helper.make_node("ReduceSum", ["input"], ["colsum"],
                         axes=[3], keepdims=1),                 # (1,10,30,1)
        helper.make_node("Slice", ["colsum", "s2", "e3", "ax1"], ["rowB"]),
        helper.make_node("ReduceSum", ["rowB"], ["Lf"], keepdims=0),
        helper.make_node("Cast", ["Lf"], ["Li"], to=TensorProto.INT32),
        helper.make_node("ArgMax", ["rowB"], ["Rraw"], axis=2, keepdims=0),
        helper.make_node("ReduceMax", ["Rraw"], ["Rscalar"], keepdims=0),
        helper.make_node("Cast", ["Rscalar"], ["Ri"], to=TensorProto.INT32),
        helper.make_node("Add", ["Li", "Ri"], ["Ti"]),            # T = R + L
        # diagonal mask: c < T - r  (no 30x30 r+c tensor needed)
        helper.make_node("Sub", ["Ti", "rowidx"], ["thr"]),       # (30,1)
        helper.make_node("Less", ["colidx", "thr"], ["mask"]),    # (30,30) bool
        # color by row: 1 below R, 2 on R, 3 above R  -> uint8 {1,2,3}
        helper.make_node("Greater", ["rowidx", "Ri"], ["gt"]),    # r >  R
        helper.make_node("Less", ["rowidx", "Ri"], ["lt"]),       # r <  R
        helper.make_node("Where", ["gt", "one", "two"], ["c1"]),  # r>R:1 else 2
        helper.make_node("Where", ["lt", "three", "c1"], ["col"]),# r<R:3 (30,1) u8
        # in-grid mask = (row has content) AND (col has content); the grid is a
        # filled rectangle (every in-grid cell sets channel 0 or 2), so its
        # bounding box equals the grid.  Built from cheap 30-vectors, not a
        # full-size float reduction.
        helper.make_node("ReduceMax", ["input"], ["rowm"],
                         axes=[1, 3], keepdims=1),                 # (1,1,30,1)
        helper.make_node("ReduceMax", ["input"], ["colm"],
                         axes=[1, 2], keepdims=1),                 # (1,1,1,30)
        helper.make_node("Greater", ["rowm", "zerof"], ["rowb"]),
        helper.make_node("Greater", ["colm", "zerof"], ["colb"]),
        helper.make_node("And", ["rowb", "colb"], ["pres"]),      # (1,1,30,30)
        # assemble value map and decode to bool one-hot (free output)
        helper.make_node("Where", ["mask", "col", "zero"], ["Mi"]),   # u8 30x30
        helper.make_node("Where", ["pres", "Mi", "sent"], ["Vin"]),   # u8 1,1,30,30
        helper.make_node("Equal", ["Vin", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t256_staircase",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
