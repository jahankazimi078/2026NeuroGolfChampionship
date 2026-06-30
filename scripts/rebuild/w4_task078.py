#!/usr/bin/env python3
"""Task 078 minimal rebuild: anti-gravity 2-stack under a 1-ceiling.

Rule (verified 266/266 in numpy over train+test+arc-gen):
  Color-1 cells form a shape with a top contiguous run per column. Color-2 cells
  sit at the bottom of each column; in the output each column's n2 = count of 2s
  rises and stacks directly beneath the top contiguous run of 1s (rows
  [top, top+n2) where top = number of leading 1s from row 0). The 1s stay put;
  where a risen 2 lands on a former-1 cell the 2 wins (color 2 overwrites 1).

Every example grid (input & output) is exactly 10x10 (fully position-anchored),
so we slice the input to the top-left 10x10 region, do the cheap mask math there,
then Pad the resulting color map back out to 30x30.

One-hot tensor formulation (input (1,10,30,30) float):
  s   = input[:, 1:3, :10, :10]        ch1=s[:,0:1], ch2=s[:,1:2]   (1,1,10,10)
  notch1 = 1 - ch1
  cum    = CumSum(notch1, axis=H)      0 over leading-1 rows
  below  = Greater(cum, 0)             rows r >= top
  rank   = CumSum(Cast(below,i32), axis=H)
  n2     = ReduceSum(ch2->i32, axis=H, keepdims=1)
  seg2   = below AND NOT(rank > n2)     the risen 2-segment
  ch1out = (ch1>0) AND NOT seg2
  M      = uint8(ch1out)*1 + uint8(seg2)*2   (disjoint: bg=0, 1, 2)
  Mp     = Pad(M, top-left 10x10 -> 30x30, value 99)
  output = Equal(Mp, [0..9] (1,10,1,1))      channel c fires iff Mp==c
Pad region (==99) matches no channel -> all-False outside the 10x10 grid.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task078.onnx"
TASK = 78


def build():
    init = [
        # Slice input top-left 10x10 of one channel: starts/ends/axes
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "ss1"),
        numpy_helper.from_array(np.array([2, 10, 10], np.int64), "se1"),
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "ss2"),
        numpy_helper.from_array(np.array([3, 10, 10], np.int64), "se2"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sa"),
        numpy_helper.from_array(np.array(2, np.int64), "axisH"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(
            np.arange(1, 11, dtype=np.float32).reshape(1, 1, 10, 1), "rowc"),
        # Pad 10x10 -> 30x30 (pad bottom 20 rows, right 20 cols), value 99
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(99, np.uint8), "padv"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(1, np.uint8), "u1"),
        numpy_helper.from_array(np.array(2, np.uint8), "u2"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "ss1", "se1", "sa"], ["ch1"]),
        helper.make_node("Slice", ["input", "ss2", "se2", "sa"], ["ch2"]),
        # below(r) = (#1s in rows 0..r) < (r+1)  i.e. some non-1 seen
        helper.make_node("CumSum", ["ch1", "axisH"], ["cs1"]),
        helper.make_node("Less", ["cs1", "rowc"], ["below"]),
        # rank = CumSum(float(below))
        helper.make_node("Cast", ["below"], ["belowf"], to=TensorProto.FLOAT),
        helper.make_node("CumSum", ["belowf", "axisH"], ["rank"]),
        # n2 = ReduceSum(ch2) down rows (float, tiny (1,1,1,10))
        helper.make_node("ReduceSum", ["ch2"], ["n2"], axes=[2], keepdims=1),
        # seg2 = below AND (rank <= n2)
        helper.make_node("LessOrEqual", ["rank", "n2"], ["le"]),
        helper.make_node("And", ["below", "le"], ["seg2"]),
        # M = Where(seg2, 2, Where(ch1>0, 1, 0))  (seg2 overrides 1 on overlap)
        helper.make_node("Greater", ["ch1", "zerof"], ["ch1b"]),
        helper.make_node("Where", ["ch1b", "u1", "u0"], ["M0"]),
        helper.make_node("Where", ["seg2", "u2", "M0"], ["M"]),
        # Pad to 30x30 with sentinel 99
        helper.make_node("Pad", ["M", "pads", "padv"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t078_antigravity",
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
