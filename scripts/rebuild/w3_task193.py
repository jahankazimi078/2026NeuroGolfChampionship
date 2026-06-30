#!/usr/bin/env python3
"""Task 193 minimal rebuild: 2x2 morphological opening (keep cells in a full 2x2 block).

Rule (verified 266/266 in numpy): exactly one nonzero color per grid (square grids
7x7..20x20). Keep a colored cell iff it belongs to at least one all-nonzero 2x2
block (top-left (r,c) with all four of (r,c),(r+1,c),(r,c+1),(r+1,c+1) nonzero);
every other nonzero cell becomes 0. This is a binary morphological OPENING with a
2x2 structuring element (erode by 2x2, then dilate by 2x2) on the nonzero-color
mask; surviving cells keep their original color.

Index plane via Conv1x1 with weight w=[10, 1, 2, ..., 9]: outside cells (all-zero
one-hot) -> idx=0; in-grid background -> idx=10; colored cells -> idx=1..9. Stored
as uint8. The {0 vs 10} split distinguishes outside from in-grid background with one
plane (no separate inside mask). uint8 chosen so Where/Equal planes are 1 byte.

Graph (opset 12), work cropped to S=20 (grids never exceed 20x20):
  idx30 = Cast(Conv1x1(input, w=[10,1..9]), uint8)   (1,1,30,30) u8
  idx   = Slice(idx30, 0:20,0:20)                     (1,1,20,20) u8
  cm    = And(idx>0, idx<10)                          (1,1,20,20) bool colored
  ero   = Conv2x2(Cast(cm,f16), ones)                 (1,1,19,19) f16  0..4
  full  = Greater(ero, 3.5)                           (1,1,19,19) bool full block
  dil   = ConvTranspose2x2(Cast(full,f16), ones)      (1,1,20,20) f16
  keep  = Greater(dil, 0.5)                           (1,1,20,20) bool survivor
  base  = Where(idx==0, sent=11, 0)                   (1,1,20,20) u8  outside->11 else 0
  M     = Where(keep, idx, base)                      (1,1,20,20) u8
  Mp    = Pad(M, [..10,..10], 11)                     (1,1,30,30) u8
  out   = Equal(Mp, rng=[0..9] (1,10,1,1) u8)         (1,10,30,30) bool  (FREE output)
Channel 0 fires iff Mp==0 (in-grid background or removed cell); channel c fires iff
Mp==c (kept color c); outside Mp=11 matches nothing (all-false -> trimmed by harness).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task193.onnx"
TASK = 193
S = 20  # crop size (grids are at most 20x20)


def build():
    wcolor = np.array([10, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                      np.float32).reshape(1, 10, 1, 1)
    init = [
        numpy_helper.from_array(wcolor, "wcolor"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "start0"),
        numpy_helper.from_array(np.array([S, S], np.int64), "endS"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "axesHW"),
        numpy_helper.from_array(np.ones((1, 1, 2, 2), np.float16), "ones2"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(10, np.uint8), "u10"),
        numpy_helper.from_array(np.array(3.5, np.float16), "thr"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(np.array(11, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0, np.uint8), "z0"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - S, 30 - S], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "wcolor"], ["idxf"]),
        helper.make_node("Cast", ["idxf"], ["idx30"], to=TensorProto.UINT8),
        helper.make_node("Slice", ["idx30", "start0", "endS", "axesHW"],
                         ["idx"]),
        helper.make_node("Greater", ["idx", "u0"], ["pos"]),
        helper.make_node("Less", ["idx", "u10"], ["lt10"]),
        helper.make_node("And", ["pos", "lt10"], ["cm"]),
        helper.make_node("Cast", ["cm"], ["cmf"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["cmf", "ones2"], ["ero"]),
        helper.make_node("Greater", ["ero", "thr"], ["full"]),
        helper.make_node("Cast", ["full"], ["fullf"], to=TensorProto.FLOAT16),
        helper.make_node("ConvTranspose", ["fullf", "ones2"], ["dil"]),
        helper.make_node("Greater", ["dil", "half"], ["keep"]),
        helper.make_node("Equal", ["idx", "u0"], ["eqz"]),
        helper.make_node("Where", ["eqz", "sent", "z0"], ["base"]),
        helper.make_node("Where", ["keep", "idx", "base"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t193_open2x2",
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
