#!/usr/bin/env python3
"""Task 28 minimal rebuild: fixed two-color frame template.

Rule (verified 265/265 in numpy): every input is 10x10 with exactly two
nonzero pixels, always at row 2 (color A, any column) and row 7 (color B,
any column).  The output is a FIXED binary template parametrized only by the
two colors A,B (the pixel columns are irrelevant):
  top half (color A):    rows 0,2 full; cols 0,9 on rows 1,3,4
  bottom half (color B): rows 7,9 full; cols 0,9 on rows 5,6,8
  all other in-grid cells = background (color 0)

Graph (opset 12), all-bool, output produced by Pad (FREE):
  sl   = Slice(input, rows{2,7}, cols 0:10)   (1,10,2,10) f32   pixel region
  abf  = ReduceMax(sl, axes=[3])              (1,10,2,1)  f32   per-color row-presence
  abb  = Greater(abf, 0)                       (1,10,2,1)  bool
  ab   = And(abb, kmask)                       (1,10,2,1)  bool  zero channel-0
  a    = Slice(ab, row 0)                       (1,10,1,1) bool  one-hot(A) ch1-9
  b    = Slice(ab, row 1)                       (1,10,1,1) bool  one-hot(B) ch1-9
  in1  = Where(condTB, b, e0)                   (1,10,10,10) bool TB->b else bg->ch0
  inn  = Where(condTA, a, in1)                  (1,10,10,10) bool TA->a else in1
  out  = Pad(inn, [0,0,0,0, 0,0,20,20], False)  (1,10,30,30) bool  FREE output
Channel routing: a TA cell selects a (one-hot of A); a TB cell selects b
(one-hot of B); every other in-grid cell selects e0 (=channel 0 only).
Pad fills the out-of-grid region (rows/cols 10..29) with False, so all
channels are <=0 there.  kmask=[F,T,T,...,T] zeroes channel 0 of a,b so the
background bit from ReduceMax never lights channel 0 on a frame cell.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task028.onnx"
TASK = 28


def _templates():
    TA = np.zeros((10, 10), bool)
    TB = np.zeros((10, 10), bool)
    for c in range(10):
        TA[0, c] = True
        TA[2, c] = True
    for r in (1, 3, 4):
        TA[r, 0] = True
        TA[r, 9] = True
    for c in range(10):
        TB[7, c] = True
        TB[9, c] = True
    for r in (5, 6, 8):
        TB[r, 0] = True
        TB[r, 9] = True
    return TA, TB


def build():
    TA, TB = _templates()
    kmask = np.array([False] + [True] * 9, bool).reshape(1, 10, 1, 1)
    e0 = np.zeros((1, 10, 1, 1), np.uint8)
    e0[0, 0, 0, 0] = 1

    init = [
        # slice rows {2,7} (start 2, end 8, step 5 over axis2) and cols 0:10 axis3
        numpy_helper.from_array(np.array([2, 0], np.int64), "ss"),
        numpy_helper.from_array(np.array([8, 10], np.int64), "se"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "sa"),
        numpy_helper.from_array(np.array([5, 1], np.int64), "sstp"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(kmask, "kmask"),
        # slice row 0 / row 1 of ab on axis 2
        numpy_helper.from_array(np.array([0], np.int64), "r0s"),
        numpy_helper.from_array(np.array([1], np.int64), "r0e"),
        numpy_helper.from_array(np.array([2], np.int64), "r1e"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(e0, "e0"),
        numpy_helper.from_array(TB.reshape(1, 1, 10, 10), "condTB"),
        numpy_helper.from_array(TA.reshape(1, 1, 10, 10), "condTA"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "ss", "se", "sa", "sstp"], ["sl"]),
        helper.make_node("ReduceMax", ["sl"], ["abf"], axes=[3], keepdims=1),
        helper.make_node("Greater", ["abf", "zero"], ["abb"]),
        helper.make_node("And", ["abb", "kmask"], ["abm"]),
        helper.make_node("Cast", ["abm"], ["ab"], to=TensorProto.UINT8),
        helper.make_node("Slice", ["ab", "r0s", "r0e", "ax2"], ["a"]),
        helper.make_node("Slice", ["ab", "r0e", "r1e", "ax2"], ["b"]),
        helper.make_node("Where", ["condTB", "b", "e0"], ["in1"]),
        helper.make_node("Where", ["condTA", "a", "in1"], ["inn"]),
        helper.make_node("Pad", ["inn", "pads", "padval"], ["output"],
                         mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t028_frame",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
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
