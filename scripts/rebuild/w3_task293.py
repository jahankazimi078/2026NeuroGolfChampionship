#!/usr/bin/env python3
"""Task 293 minimal rebuild: crossing band z-order swap.

Rule (VERIFIED 267/267 in numpy): the grid contains exactly two nonzero colors,
one forming one-or-more FULL rows (horizontal band, color B) and one forming
one-or-more FULL columns (vertical band, color A). Every other cell is 0. At the
OVERLAP cells (cell whose row is a full band AND whose column is a full band) the
shown color is swapped to the OTHER band's color: out = A + B - in (since in is
either A or B there). All non-overlap cells are unchanged.

Key facts exploited:
  - bg = input channel 0 is 1 only for in-grid color-0 cells (0 in pad, 0 for
    nonzero in-grid cells). A row is "full" iff it has no in-grid bg cell, i.e.
    ReduceMax(bg over its columns) == 0; same for a full column.
  - overlap(r,c) = rowfull(r) AND colfull(c). Pad rows are harmless because the
    final value plane is masked by ingrid = (bg OR nonzero), 0 in the pad.
  - S = A + B = sum over present nonzero colors (exactly two), computed once.
  - swapped value plane: vraw = Where(overlap, S - v, v); then set pad cells to a
    sentinel (200) so no output channel fires outside the grid; decode by Equal.

Graph (opset 12, ir_version 8), 23 nodes, cost 9519 (mem 9467 + params 52).
All spatial work cropped to 15x15 (max grid); value path in fp16 (exact ints):
  vfull   = Conv(input, w_idx[1,10,1,1]=[0..9])          (1,1,30,30) f32
  v       = Cast(Slice(vfull, 0:15,0:15), f16)           (1,1,15,15) f16
  bg32    = Slice(input, ch0, 0:15,0:15)                 (1,1,15,15) f32
  rmax/cmax = ReduceMax(bg32, axis 3 / 2)
  rowfull/colfull = Equal(rmax/cmax, 0)                  bool
  ovb     = And(rowfull, colfull)                        (1,1,15,15) bool  overlap
  ingrid  = Or(Greater(bg32,.5), Greater(v,.5))          (1,1,15,15) bool
  cnt     = ReduceSum(input, axes=[0,2,3])               (10,)
  S       = ReduceSum(Cast(Greater(cnt,.5),f16) * iota10)  scalar = A + B
  Sv      = S - v
  vraw    = Where(ovb, Sv, v)                            swap A<->B at crossing
  pvr     = Where(ingrid, vraw, 200)                     pad/out-of-grid -> 200
  out     = Equal(Pad(Cast(pvr,u8),->30x30,val=200), [0..9](1,10,1,1)) bool FREE
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task293.onnx"
TASK = 293
N = 15  # max grid side


def build():
    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w_idx"),
        # slice constants
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "v_starts"),
        numpy_helper.from_array(np.array([1, N, N], np.int64), "v_ends"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "v_axes"),
        # scalars / vectors
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half16"),
        numpy_helper.from_array(np.array(200.0, np.float16), "sent"),
        numpy_helper.from_array(np.arange(10, dtype=np.float16), "iota10"),
        # final pad + decode range (uint8 plane: in-grid color 0..9, else 200)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(np.array(200, np.uint8), "u200"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng2"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w_idx"], ["vfull"]),
        helper.make_node("Slice", ["vfull", "v_starts", "v_ends", "v_axes"],
                         ["v32"]),
        helper.make_node("Cast", ["v32"], ["v"], to=TensorProto.FLOAT16),
        helper.make_node("Slice", ["input", "v_starts", "v_ends", "v_axes"],
                         ["bg32"]),
        helper.make_node("ReduceMax", ["bg32"], ["rmax"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["bg32"], ["cmax"], axes=[2], keepdims=1),
        helper.make_node("Equal", ["rmax", "zero"], ["rowfull"]),
        helper.make_node("Equal", ["cmax", "zero"], ["colfull"]),
        helper.make_node("And", ["rowfull", "colfull"], ["ovb"]),
        # ingrid = (bg) OR (nonzero) : True in grid, False in pad
        helper.make_node("Greater", ["bg32", "half"], ["bgb"]),
        helper.make_node("Greater", ["v", "half16"], ["nzb"]),
        helper.make_node("Or", ["bgb", "nzb"], ["ingrid"]),
        # S = sum of present nonzero colors
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("Greater", ["cnt", "half"], ["cprez_b"]),
        helper.make_node("Cast", ["cprez_b"], ["cprez"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["cprez", "iota10"], ["cterm"]),
        helper.make_node("ReduceSum", ["cterm"], ["S"], keepdims=0),
        # vraw = Where(overlap, S - v, v)  (swap the two colors at the crossing)
        helper.make_node("Sub", ["S", "v"], ["Sv"]),
        helper.make_node("Where", ["ovb", "Sv", "v"], ["vraw"]),
        # pvr = ingrid ? color : sentinel(200)  -> in grid 0..9, else 200
        helper.make_node("Where", ["ingrid", "vraw", "sent"], ["pvr"]),
        helper.make_node("Cast", ["pvr"], ["pvr_u8"], to=TensorProto.UINT8),
        # pad to 30x30 with sentinel then decode color k via Equal(plane, k)
        helper.make_node("Pad", ["pvr_u8", "pads", "u200"], ["voutp"]),
        helper.make_node("Equal", ["voutp", "rng2"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t293_band_swap",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
