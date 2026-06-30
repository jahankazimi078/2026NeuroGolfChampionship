#!/usr/bin/env python3
"""Task 106 minimal rebuild: rotational 2x2 tiling.

Rule (verified 266/266 in numpy): the input is a square h x h grid (h in {2,3}).
The output is a 2h x 2h grid laid out as four quadrants of the rotation orbit of
the input:
    TL = input (rot0)        TR = rot90 CW
    BL = rot270 CW (=rot90 CCW)   BR = rot180
Equivalently, output cell (R,C) sources from the input cell src(R,C,h):
    TL: (R,C)        TR: (h-1-(C-h), R)
    BR: (h-1-(R-h), h-1-(C-h))  BL: (C, h-1-(R-h))

Implementation: a flat per-pixel Gather over the 9 top-left input positions
(content is always <=3x3) producing the 36-cell 6x6 output region. The source
index map depends only on h (size), so we precompute idx for h=2 and h=3 and
select between them by a scalar gate derived from the input: total one-hot mass
S = sum(input) = h*h (4 for h=2, 9 for h=3), so gate = (S > 4.5) picks idx3.
For h=2, out-of-region output cells point at flat position 8 = (2,2) of the 3x3
window, which is always padding (input is 2x2), so they read 0.

Graph (opset 12, cost mem 1053 + params 97 = 1150):
  S    = ReduceSum(input)                         scalar f32
  gate = Greater(S, 4.5) -> Cast int32            ()      (1 iff h==3)
  idx  = Gather(table(2,6,6), gate, axis=0)       (6,6) int32  selected map
  Xs   = Slice(input -> [:, :, :3, :3])           (1,10,3,3) f32
  Xu   = Cast(Xs, uint8)                          (1,10,3,3) uint8
  Xb   = Reshape(Xu, (1,10,9))                    (1,10,9) uint8
  G    = Gather(Xb, idx, axis=2)                  (1,10,6,6) uint8  (per-pixel)
  out  = Pad(G, [0,0,0,0, 0,0,24,24], 0)          (1,10,30,30) uint8 (FREE output)
Output dtype is uint8: the harness only thresholds output > 0.0, so no final
cast/threshold node is needed and the (1,10,30,30) output tensor is free.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task106.onnx"
TASK = 106


def src(R, C, h):
    if R < h and C < h:
        return (R, C)
    if R < h and C >= h:
        r, c = R, C - h
        return (h - 1 - c, r)
    if R >= h and C >= h:
        r, c = R - h, C - h
        return (h - 1 - r, h - 1 - c)
    r, c = R - h, C
    return (c, h - 1 - r)


def build_idx(h):
    idx = np.full((6, 6), 8, dtype=np.int64)  # 8 = (2,2) of 3x3 window, pad
    for R in range(2 * h):
        for C in range(2 * h):
            y, x = src(R, C, h)
            idx[R, C] = y * 3 + x
    return idx


def build():
    idx2 = build_idx(2).astype(np.int32)
    idx3 = build_idx(3).astype(np.int32)
    table = np.stack([idx2, idx3], axis=0)  # (2,6,6) row 0 -> h=2, row 1 -> h=3

    init = [
        numpy_helper.from_array(np.array(4.5, np.float32), "thr"),
        numpy_helper.from_array(table, "table"),
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([1, 10, 3, 3], np.int64), "en"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array([1, 10, 9], np.int64), "sh3d"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 24], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["S"], keepdims=0),
        helper.make_node("Greater", ["S", "thr"], ["gateb"]),
        helper.make_node("Cast", ["gateb"], ["gate"], to=TensorProto.INT32),
        helper.make_node("Gather", ["table", "gate"], ["idx"], axis=0),
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["Xs"]),
        helper.make_node("Cast", ["Xs"], ["Xu"], to=TensorProto.UINT8),
        helper.make_node("Reshape", ["Xu", "sh3d"], ["Xb"]),
        helper.make_node("Gather", ["Xb", "idx"], ["G"], axis=2),
        helper.make_node("Pad", ["G", "pads", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t106_rot_tile",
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
          f"cost={None if mem is None else mem + params} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
