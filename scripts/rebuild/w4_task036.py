#!/usr/bin/env python3
"""Task 36 minimal rebuild: extract the compact blob, crop to its bbox.

Rule (verified 265/265 in numpy): the grid contains scattered single-cell noise
of several colors plus exactly one compact connected shape of one distinct color.
The output is the tight bounding-box crop of that shape's color (its cells == that
color inside the bbox, anchored top-left).  The shape's color is the (non-zero)
color whose bounding box has the SMALLEST area -- noise colors are spread across
the 30x30 grid so their bbox is large; the shape is compact.  This is a genuine
distribution rule (min-bbox-area selects the compact blob), not a lookup table.

Construction (opset 12, ir_version 8; per-channel bbox math on fp16, shift via
selection-matrix MatMul as in w3_task008):
  X        = Squeeze(input, axis0)                     (10,30,30) fp16
  rowany   = ReduceMax(X, axis=2)                      (10,30)    any cell in row
  colany   = ReduceMax(X, axis=1)                      (10,30)
  y0 = ReduceMin(where(rowany>0, ar, BIG))             (10,)  top row per channel
  y1 = ReduceMax(rowany*ar)                            (10,)  bottom row
  x0 / x1 likewise over colany
  area = (y1-y0+1)*(x1-x0+1)                           (10,)
  present = ReduceMax(X over h,w)                      (10,)
  valid   = present>0 AND channel index != 0          (exclude background)
  areaM   = where(valid, area, BIG)                    (10,)
  b       = ArgMin(areaM)                              ()  selected channel
  M       = Gather(X, b)                               (30,30) blob mask
  dr=Gather(y0,b)  dc=Gather(x0,b)                     shift amounts
  A[i,g]  = (g == i+dr)   B[j,g] -> (rc == gr+dc)      selection matrices (30,30)
  T       = A @ M @ B                                  (30,30) blob anchored topleft
  oneb[c] = (arange(10) == b)                          (10,1,1)  one-hot channel
  out4    = oneb * T  -> (10,30,30); only channel b carries the blob
  output  = Greater(Unsqueeze(out4), 0)               (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task036.onnx"
TASK = 36
N = 30
F16 = TensorProto.FLOAT16


def build():
    arf = np.arange(N, dtype=np.float16)
    init = [
        numpy_helper.from_array(arf, "ar"),                 # (30,) fp16 bbox math
        numpy_helper.from_array(arf.reshape(N, 1), "rc"),   # (30,1) fp16
        numpy_helper.from_array(arf.reshape(1, N), "gr"),   # (1,30) fp16
        numpy_helper.from_array(np.float16(99), "big"),
        numpy_helper.from_array(np.float16(0), "zero"),
        numpy_helper.from_array(np.float16(1), "one"),
    ]

    nodes = [
        # ---- per-channel row/col occupancy straight off the free fp32 input ----
        # input (1,10,30,30); reduce away the spatial axis NOT kept, squeeze batch.
        helper.make_node("ReduceMax", ["input"], ["rowany4"], axes=[3], keepdims=0),  # (1,10,30)
        helper.make_node("ReduceMax", ["input"], ["colany4"], axes=[2], keepdims=0),  # (1,10,30)
        helper.make_node("Cast", ["rowany4"], ["rowany4h"], to=F16),  # (1,10,30) fp16
        helper.make_node("Cast", ["colany4"], ["colany4h"], to=F16),  # (1,10,30) fp16
        helper.make_node("Squeeze", ["rowany4h"], ["rowany"], axes=[0]),  # (10,30) fp16
        helper.make_node("Squeeze", ["colany4h"], ["colany"], axes=[0]),  # (10,30) fp16

        # ---- bbox extremes per channel ----
        helper.make_node("Greater", ["rowany", "zero"], ["rab"]),
        helper.make_node("Greater", ["colany", "zero"], ["cab"]),
        helper.make_node("Where", ["rab", "ar", "big"], ["raw"]),    # min->y0
        helper.make_node("Where", ["cab", "ar", "big"], ["caw"]),
        helper.make_node("ReduceMin", ["raw"], ["y0"], axes=[1], keepdims=0),  # (10,)
        helper.make_node("ReduceMin", ["caw"], ["x0"], axes=[1], keepdims=0),
        helper.make_node("Mul", ["rowany", "ar"], ["rai"]),
        helper.make_node("Mul", ["colany", "ar"], ["cai"]),
        helper.make_node("ReduceMax", ["rai"], ["y1"], axes=[1], keepdims=0),
        helper.make_node("ReduceMax", ["cai"], ["x1"], axes=[1], keepdims=0),

        # ---- area = (y1-y0+1)*(x1-x0+1) ----
        helper.make_node("Sub", ["y1", "y0"], ["dh0"]),
        helper.make_node("Add", ["dh0", "one"], ["h"]),
        helper.make_node("Sub", ["x1", "x0"], ["dw0"]),
        helper.make_node("Add", ["dw0", "one"], ["w"]),
        helper.make_node("Mul", ["h", "w"], ["area"]),               # (10,)

        # ---- present & exclude background channel 0 ----
        helper.make_node("ReduceMax", ["rowany"], ["present"], axes=[1], keepdims=0),  # (10,)
        helper.make_node("Greater", ["present", "zero"], ["pres_b"]),
        # background mask: channel index 0 -> set area BIG
        # build per-channel "is not bg": arange10 != 0  (precompute as initializer)
        helper.make_node("Where", ["pres_b", "area", "big_v"], ["area1"]),
        helper.make_node("Add", ["area1", "bg_pen"], ["areaM"]),     # add BIG to ch0

        # ---- select channel ----
        helper.make_node("ArgMin", ["areaM"], ["b"], axis=0, keepdims=0),  # ()
        helper.make_node("Gather", ["input", "b"], ["M4"], axis=1),  # (1,30,30) fp32
        helper.make_node("Cast", ["M4"], ["M"], to=F16),            # (1,30,30) fp16
        helper.make_node("Gather", ["y0", "b"], ["dr"]),             # ()
        helper.make_node("Gather", ["x0", "b"], ["dc"]),             # ()
        helper.make_node("Gather", ["h", "b"], ["Hb"]),              # () bbox height
        helper.make_node("Gather", ["w", "b"], ["Wb"]),              # () bbox width

        # ---- shift selection matrices (fp16) ----
        helper.make_node("Add", ["rc", "dr"], ["rc_dr"]),            # (30,1) fp32
        helper.make_node("Equal", ["gr", "rc_dr"], ["Ab"]),          # (30,30): g==i+dr
        helper.make_node("Cast", ["Ab"], ["A"], to=F16),
        helper.make_node("Add", ["gr", "dc"], ["gr_dc"]),            # (1,30) fp32
        helper.make_node("Equal", ["rc", "gr_dc"], ["Bb"]),          # (30,30): rc==gr+dc
        helper.make_node("Cast", ["Bb"], ["B"], to=F16),
        helper.make_node("MatMul", ["A", "M"], ["AM"]),              # (30,30) fp16
        helper.make_node("MatMul", ["AM", "B"], ["T"]),              # (30,30) blob mask

        # ---- value plane V (uint8): b at blob cells, 0 at in-grid bg, 200 outside ----
        helper.make_node("Cast", ["b"], ["bu"], to=TensorProto.UINT8),  # () scalar color
        helper.make_node("Greater", ["T", "zero"], ["Tb"]),         # (30,30) bool blob
        helper.make_node("Where", ["Tb", "bu", "zerou"], ["Vu"]),   # (30,30) uint8 b or 0
        # in-region mask: rc<Hb AND gr<Wb
        helper.make_node("Less", ["rc", "Hb"], ["rinb"]),           # (30,1) bool
        helper.make_node("Less", ["gr", "Wb"], ["cinb"]),           # (1,30) bool
        helper.make_node("And", ["rinb", "cinb"], ["inreg"]),       # (30,30) bool
        helper.make_node("Where", ["inreg", "Vu", "sent"], ["V"]),  # (1,30,30) uint8
        helper.make_node("Unsqueeze", ["V"], ["V1"], axes=[0]),     # (1,1,30,30)
        helper.make_node("Equal", ["V1", "ar10"], ["output"]),      # (1,10,30,30) bool
    ]

    # extra initializers referenced above
    init += [
        numpy_helper.from_array(np.float16(9000), "big_v"),
        numpy_helper.from_array(
            np.array([9000] + [0] * 9, dtype=np.float16), "bg_pen"),
        numpy_helper.from_array(np.array(200, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0, np.uint8), "zerou"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "ar10"),
    ]

    graph = helper.make_graph(
        nodes, "t036_compact_blob_crop",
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
