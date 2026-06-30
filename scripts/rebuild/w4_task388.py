#!/usr/bin/env python3
"""Task 388 minimal ONNX rebuild: 2x2 tiling of a column-shadow transform.

Rule (verified 266/266 in numpy on train+test+arc-gen): the input is a square
HxH grid (H in 2..6). Build a block B (HxH):
  - B[r,c] = input[r,c]            if input[r,c] != 0   (keep the color)
  - B[r,c] = 8                     if input[r,c] == 0 and column c has any nonzero
  - B[r,c] = 0                     otherwise
The output is B tiled 2x2 -> a (2H)x(2H) grid.

Construction (opset 12). Since H<=6 the whole grid lives in the top-left 6x6, so
everything is computed on a fixed (1,*,6,6) crop and the 12x12 result is padded
to the free (1,10,30,30) output. The block's pad rows never get gathered into the
valid 2Hx2H region, so no present mask is needed:
  in6    = Slice(input, top-left 6x6)            -> (1,10,6,6)
  colorf = Conv(in6, w=[0..9])                   -> (1,1,6,6) f32  color value
  coloru = Cast(colorf -> uint8)
  bg     = colorf <= 0                            -> background-cell mask
  colmax = ReduceMax(colorf, axis=2)             -> (1,1,1,6) max color per column
  colnz  = colmax > 0                            -> column has any nonzero
  is8    = bg AND colnz                           -> bg cell in a column with a nz
  block  = Where(is8, 8, coloru)                  -> (1,1,6,6) uint8 block value
  H      = ReduceSum(ReduceMax(in6, axes=[1,3]))  -> scalar number of present rows
  ri     = clip(iota12 - H*(iota12>=H), 0, 5)     -> row/col gather idx (modular tile)
  tiled  = Gather rows then cols of block by ri   -> (1,1,12,12) block[r%H][c%H]
  region = (iota12 < 2H) outer-AND itself         -> cells inside the 2Hx2H output
  masked = Where(region, tiled, 250)              -> 250 sentinel outside (no match)
  eq     = Equal(masked, iota10)                  -> (1,10,12,12) bool
  output = Pad(eq -> (1,10,30,30))                -> bool  (FREE output)
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task388.onnx"
TASK = 388

f32 = TensorProto.FLOAT
i64 = TensorProto.INT64
u8 = TensorProto.UINT8
b8 = TensorProto.BOOL
N = 6   # crop side (max grid size)
M = 12  # output side (2*N)


def build():
    init = [
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "sl_st"),      # ch,row,col start
        numpy_helper.from_array(np.array([10, N, N], np.int64), "sl_en"),     # ch,row,col end
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_ax"),      # channel,H,W axes
        numpy_helper.from_array(
            np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1), "convw"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(np.array(8, np.uint8), "eight"),
        numpy_helper.from_array(np.arange(M, dtype=np.int64), "iotaM"),
        numpy_helper.from_array(np.array(250, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "iota10"),
        numpy_helper.from_array(np.array([1, 1, M, 1], np.int64), "rs_r"),
        numpy_helper.from_array(np.array([1, 1, 1, M], np.int64), "rs_c"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - M, 30 - M], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sl_st", "sl_en", "sl_ax"], ["in6"]),       # f32 (1,9,6,6)
        helper.make_node("Conv", ["in6", "convw"], ["colorf"]),                         # f32 (1,1,6,6)
        helper.make_node("Cast", ["colorf"], ["coloru"], to=u8),                        # u8
        helper.make_node("LessOrEqual", ["colorf", "zerof"], ["bg"]),                   # bool
        helper.make_node("ReduceMax", ["colorf"], ["colmax"], axes=[2], keepdims=1),    # f32 (1,1,1,6)
        helper.make_node("Greater", ["colmax", "zerof"], ["colnz"]),                    # bool (1,1,1,6)
        helper.make_node("And", ["bg", "colnz"], ["is8"]),                              # bool (1,1,6,6)
        helper.make_node("Where", ["is8", "eight", "coloru"], ["block"]),               # u8 (1,1,6,6)
        # H = number of present rows (read from the full input, channel 0 included)
        helper.make_node("ReduceMax", ["input"], ["prowf"], axes=[1, 3], keepdims=0),   # f32 (1,30)
        helper.make_node("ReduceSum", ["prowf"], ["Hf"], keepdims=0),                   # f32 scalar
        helper.make_node("Cast", ["Hf"], ["H"], to=i64),
        # ri = iota mod H  (rows >= 2H are sentinel-masked later, so no clamp needed)
        helper.make_node("Mod", ["iotaM", "H"], ["ri"]),                               # (12,) i64
        helper.make_node("Gather", ["block", "ri"], ["g1"], axis=2),                   # u8 (1,1,12,6)
        helper.make_node("Gather", ["g1", "ri"], ["tiled"], axis=3),                   # u8 (1,1,12,12)
        # region mask r<2H & c<2H, sentinel 250 outside
        helper.make_node("Add", ["H", "H"], ["H2"]),
        helper.make_node("Less", ["iotaM", "H2"], ["rmask"]),                          # (12,) bool
        helper.make_node("Reshape", ["rmask", "rs_r"], ["rmask_r"]),
        helper.make_node("Reshape", ["rmask", "rs_c"], ["rmask_c"]),
        helper.make_node("And", ["rmask_r", "rmask_c"], ["region"]),                   # bool (1,1,12,12)
        helper.make_node("Where", ["region", "tiled", "sent"], ["masked"]),           # u8 (1,1,12,12)
        helper.make_node("Pad", ["masked", "pads", "sent"], ["mpad"]),                 # u8 (1,1,30,30) pad=250
        helper.make_node("Equal", ["mpad", "iota10"], ["output"]),                     # bool (1,10,30,30) FREE
    ]
    graph = helper.make_graph(
        nodes, "t388_tile2x2",
        [helper.make_tensor_value_info("input", f32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", b8, [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
