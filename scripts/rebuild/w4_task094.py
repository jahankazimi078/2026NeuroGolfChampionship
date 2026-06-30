#!/usr/bin/env python3
"""Task 094 minimal rebuild: cross through each 5x5 hollow-rectangle center.

Rule (verified 265/265 in numpy): input is a 15x15 grid, background color 8,
containing 1 or 2 hollow 5x5 rectangles drawn in color 1. For each rectangle a
full-grid cross (color 6) is drawn through its center (center = top+2, left+2):
the entire center row and center column of the 15x15 grid are set to 6, but only
on background (8) cells -- color-1 cells are preserved.

Detection: a Conv with a 5x5 border-pattern kernel (16 ones on the rectangle
outline) applied to the color-1 channel peaks at value 16 exactly at each
rectangle center. ReduceMax over W gives center-row indicators, over H gives
center-col indicators; their OR is the cross, restricted to background cells.

All examples are exactly 15x15, so we operate on the top-left 15x15 window (keeps
every spatial intermediate tiny) and Pad the color map back to 30x30 with a
no-match sentinel so the pad region stays empty.

Graph (opset 12):
  ch1   = Slice(input, ch1, 15x15)             (1,1,15,15) f32
  ch8   = Slice(input, ch8, 15x15)             (1,1,15,15) f32
  conv  = Conv(ch1, border5, pads=2)           (1,1,15,15) f32  ->16 at centers
  rowm  = ReduceMax(conv, axes=[3])            (1,1,15,1)  f32
  colm  = ReduceMax(conv, axes=[2])            (1,1,1,15)  f32
  rowi  = conv-row >= 16                        (1,1,15,1)  bool
  coli  = conv-col >= 16                        (1,1,1,15)  bool
  cross = Or(rowi, coli)                        (1,1,15,15) bool
  bg    = ch8 > 0.5                             (1,1,15,15) bool
  rect  = ch1 > 0.5                             (1,1,15,15) bool
  crv   = And(cross, bg)                        (1,1,15,15) bool
  mp    = Where(bg, 8, 200)                     (1,1,15,15) u8
  mc    = Where(crv, 6, mp)                     (1,1,15,15) u8
  M     = Where(rect, 1, mc)                    (1,1,15,15) u8
  Mp    = Pad(M, ..., 200)                      (1,1,30,30) u8
  out   = Equal(Mp, range(10))                  (1,10,30,30) bool  (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task094.onnx"
TASK = 94


def build():
    border = np.array([[1, 1, 1, 1, 1],
                       [1, 0, 0, 0, 1],
                       [1, 0, 0, 0, 1],
                       [1, 0, 0, 0, 1],
                       [1, 1, 1, 1, 1]], np.float32).reshape(1, 1, 5, 5)

    init = [
        numpy_helper.from_array(border, "Wpat"),
        numpy_helper.from_array(np.array(16.0, np.float32), "thr"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(1, np.uint8), "c1"),
        numpy_helper.from_array(np.array(6, np.uint8), "c6"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(200, np.uint8), "snt"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        # slice indices for channel 1 / channel 8, spatial 0:15
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "s1"),
        numpy_helper.from_array(np.array([2, 15, 15], np.int64), "e1"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
        # pad 15x15 -> 30x30 (begin 0s, end +15 on H,W)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 15, 15], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s1", "e1", "axes"], ["ch1"]),
        helper.make_node("Conv", ["ch1", "Wpat"], ["conv"],
                         pads=[2, 2, 2, 2], kernel_shape=[5, 5]),
        helper.make_node("ReduceMax", ["conv"], ["rowm"], axes=[3],
                         keepdims=1),
        helper.make_node("ReduceMax", ["conv"], ["colm"], axes=[2],
                         keepdims=1),
        helper.make_node("GreaterOrEqual", ["rowm", "thr"], ["rowi"]),
        helper.make_node("GreaterOrEqual", ["colm", "thr"], ["coli"]),
        helper.make_node("Or", ["rowi", "coli"], ["cross"]),
        helper.make_node("Greater", ["ch1", "half"], ["rect"]),
        # window has only colors 1 (rect) and 8 (bg); cross on a non-rect cell
        # is always a bg cell -> 6, rect cells override to 1.
        helper.make_node("Where", ["cross", "c6", "c8"], ["mc"]),
        helper.make_node("Where", ["rect", "c1", "mc"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "snt"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t094_cross",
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
