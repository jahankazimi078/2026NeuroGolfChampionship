#!/usr/bin/env python3
"""Task 19 minimal rebuild: 2x2 wrap-tile + diagonal-8 marking.

Rule (verified 267/267 in numpy): the hxw input (h,w in 2..6) is tiled 2x2 by
WRAPPING (out[r,c]=in[r mod h, c mod w] for r<2h, c<2w), giving a 2h x 2w grid.
Then every tiled cell that is 0 AND diagonally (4-corner) adjacent to a nonzero
tiled pixel (within the 2h x 2w region) is painted 8. Colors stay otherwise.

Key facts exploited:
  - One-hot input: padding cells have ALL channels 0; in-grid cells have exactly
    one channel 1 (incl. color-0 cells -> channel 0 = 1). So present =
    ReduceSum(input, axis=1) is a SOLID h x w block of 1s -> gives h, w exactly.
  - h = sum of present down column 0; w = sum of present along row 0.
  - We carry a single color-index plane (1,1,*,*) uint8 through the wrap-gather
    instead of all 10 channels, keeping every intermediate tiny.

Graph (opset 12):
  idxf  = Conv(input, [0..9] as 1x1)            (1,1,30,30) fp32  color index
  idx8  = Cast(idxf -> uint8)                   (1,1,30,30) uint8
  pres  = ReduceSum(input, axes=[1])            (1,1,30,30) fp32  present mask
  h     = ReduceSum(pres[:,:,:,0:1], axes=2)    scalar
  w     = ReduceSum(pres[:,:,0:1,:], axes=3)    scalar
  ri    = arange12 - h*(arange12>=h)  (int64,12)  wrap row indices
  cj    = arange12 - w*(arange12>=w)  (int64,12)  wrap col indices
  Tr    = Gather(idx8, ri, axis=2)              (1,1,12,30) uint8
  Ti    = Gather(Tr,  cj, axis=3)               (1,1,12,12) uint8  wrap-tiled idx
  nz    = Cast(Greater(Ti,0) & inr)             (1,1,12,12) fp32   nonzero, in 2hx2w
  diag  = Greater(Conv(nz, corner3x3, pad1), .5)(1,1,12,12) bool   diag-adjacent
  zero  = Equal(Ti,0) & inr                     (1,1,12,12) bool   bg cell in grid
  mark  = diag & zero                           (1,1,12,12) bool
  M     = Where(mark, 8, Ti)                    (1,1,12,12) uint8
  Mg    = Where(inr, M, 255)                    (1,1,12,12) uint8  outside -> sentinel
  Mp    = Pad(Mg, to 30x30, value 255)          (1,1,30,30) uint8
  out   = Equal(Mp, [0..9] as (1,10,1,1))       (1,10,30,30) bool  (FREE output)

inr (in-2hx2w-region mask) = (rows<2h) & (cols<2w) built from arange via Less.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task019.onnx"
TASK = 19
N = 12  # max 2h, 2w (h,w <= 6)


def build():
    arange = np.arange(N, dtype=np.float32)
    corner = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]],
                      np.float16).reshape(1, 1, 3, 3)
    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "cmap"),
        numpy_helper.from_array(arange.reshape(N, 1), "arN_r"),   # (12,1)
        numpy_helper.from_array(arange.reshape(1, N), "arN_c"),   # (1,12)
        numpy_helper.from_array(arange, "arN"),                   # (12,)
        numpy_helper.from_array(corner, "corner"),
        numpy_helper.from_array(np.array(0, np.int64), "gi0"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "zz"),
        numpy_helper.from_array(np.array([N, N], np.int64), "e12"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array([0], np.uint8), "u0"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # color-index plane (full grid), then crop to 12x12 before the wrap-gather
        helper.make_node("Conv", ["input", "cmap"], ["idxf"]),  # (1,1,30,30) fp32
        helper.make_node("Slice", ["idxf", "zz", "e12", "ax23"], ["idxc"]),  # (1,1,12,12)
        helper.make_node("Cast", ["idxc"], ["idx8"], to=TensorProto.UINT8),
        # per-column / per-row present counts (tiny (30,) tensors); col0==h, row0==w
        helper.make_node("ReduceSum", ["input"], ["colcnt"],
                         axes=[0, 1, 2], keepdims=0),  # (30,) col c -> #in-grid cells
        helper.make_node("ReduceSum", ["input"], ["rowcnt"],
                         axes=[0, 1, 3], keepdims=0),  # (30,) row r -> #in-grid cells
        helper.make_node("Gather", ["colcnt", "gi0"], ["h"]),  # scalar h
        helper.make_node("Gather", ["rowcnt", "gi0"], ["w"]),  # scalar w
        # derived scalars
        helper.make_node("Sub", ["arN", "h"], ["arN_minus_h"]),
        helper.make_node("Sub", ["arN", "w"], ["arN_minus_w"]),
        helper.make_node("Add", ["h", "h"], ["two_h"]),
        helper.make_node("Add", ["w", "w"], ["two_w"]),
        # wrap indices ri, cj
        helper.make_node("Less", ["arN", "h"], ["lt_h"]),   # arange < h  (1 keep)
        helper.make_node("Less", ["arN", "w"], ["lt_w"]),
        helper.make_node("Where", ["lt_h", "arN", "arN_minus_h"], ["ri_f"]),
        helper.make_node("Where", ["lt_w", "arN", "arN_minus_w"], ["cj_f"]),
        helper.make_node("Cast", ["ri_f"], ["ri"], to=TensorProto.INT64),
        helper.make_node("Cast", ["cj_f"], ["cj"], to=TensorProto.INT64),
        # wrap-tiled index plane
        helper.make_node("Gather", ["idx8", "ri"], ["Tr"], axis=2),
        helper.make_node("Gather", ["Tr", "cj"], ["Ti"], axis=3),
        # in-region mask inr (1,1,12,12) bool
        helper.make_node("Less", ["arN_r", "two_h"], ["row_in"]),  # (12,1)
        helper.make_node("Less", ["arN_c", "two_w"], ["col_in"]),  # (1,12)
        helper.make_node("And", ["row_in", "col_in"], ["inr"]),    # (12,12)
        # nonzero plane within region
        helper.make_node("Greater", ["Ti", "u0"], ["nzb"]),        # (1,1,12,12)
        helper.make_node("And", ["nzb", "inr"], ["nzin"]),
        helper.make_node("Cast", ["nzin"], ["nzf"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["nzf", "corner"], ["diagc"], pads=[1, 1, 1, 1]),
        helper.make_node("Greater", ["diagc", "half"], ["diag"]),
        # zero (bg) cells within region
        helper.make_node("Equal", ["Ti", "u0"], ["zb"]),
        helper.make_node("And", ["zb", "inr"], ["zin"]),
        helper.make_node("And", ["diag", "zin"], ["mark"]),
        # assemble color index, sentinel outside region
        helper.make_node("Where", ["mark", "c8", "Ti"], ["M"]),
        helper.make_node("Where", ["inr", "M", "sent"], ["Mg"]),  # (1,1,12,12) uint8
        helper.make_node("Pad", ["Mg", "pads", "sent"], ["Mp"]),  # (1,1,30,30) uint8
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),     # (1,10,30,30) bool (free)
    ]
    init.append(numpy_helper.from_array(np.array(0.5, np.float16), "half"))

    graph = helper.make_graph(
        nodes, "t019_tile_diag8",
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
