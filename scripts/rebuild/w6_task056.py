#!/usr/bin/env python3
"""Task 056 minimal rebuild: 3x3 binary-pattern classifier -> 1x1 color.

Rule (verified 46/46 in numpy): every input is 3x3 with exactly 5 nonzero cells
forming one of 4 distinct fill patterns; output is 1x1 whose color is determined
SOLELY by which pattern the filled cells make (cell color is irrelevant):
  [[1,1,0],[1,0,1],[0,1,0]] -> 1
  [[1,0,1],[0,1,0],[1,0,1]] -> 2
  [[0,1,1],[0,1,1],[1,0,0]] -> 3
  [[0,1,0],[1,1,1],[0,1,0]] -> 6
The three top corners (cells 0,2,6 of the present mask) alone separate the four
patterns: m = -(p0 + p2 + p6) gives a distinct scalar per pattern:
  pattern1 -> -1, pattern2 -> -3, pattern3 -> -2, pattern6 -> 0.
Channel ch fires iff m == T[ch], with T[1]=-1,T[2]=-3,T[3]=-2,T[6]=0 and all
other channels set to sentinel 50 (never equal to any m in {-3..0}).

Graph (opset 12), 6 nodes:
  c0    = Slice(input, ch0, h0:3, w0:3)  -> (1,1,3,3) channel-0 region (fp32)
  pres  = Sub(one, c0)                    -> (1,1,3,3) present mask (1 where filled)
  m     = Conv(pres, w)                   -> (1,1,1,1) scalar = -(corners 0,2,6)
  diff  = Sub(m, T)                       -> (1,10,1,1) m - target per channel
  hotb  = Equal(diff, 0)                  -> (1,10,1,1) bool, only winner True
  hot   = Cast(hotb -> uint8)             -> (1,10,1,1)
  output= Pad(hot, right/bottom 29, 0)    -> (1,10,30,30) uint8 (FREE output)
Harness thresholds output>0; only the winning channel at cell (0,0) is set.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task056.onnx"
TASK = 56

PATTERNS = {
    1: [[1, 1, 0], [1, 0, 1], [0, 1, 0]],
    2: [[1, 0, 1], [0, 1, 0], [1, 0, 1]],
    3: [[0, 1, 1], [0, 1, 1], [1, 0, 0]],
    6: [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
}


def build():
    # Conv on the channel-0 (background) region directly: weight picks the three
    # top corners (cells 0,2,6), bias -3 -> m = (c0_0+c0_2+c0_6) - 3, identical
    # to -(present corners) since present = 1 - c0.
    w = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0],
                 np.float32).reshape(1, 1, 3, 3)
    cbias = np.array([-3.0], np.float32)
    # per-channel target value of m; sentinel 50 for non-firing channels
    T = np.full((1, 10, 1, 1), 50.0, np.float32)
    T[0, 1] = -1.0
    T[0, 2] = -3.0
    T[0, 3] = -2.0
    T[0, 6] = 0.0

    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([1, 3, 3], np.int64), "ends"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(cbias, "cbias"),
        numpy_helper.from_array(T, "T"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 29, 29], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "pad0"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "starts", "ends", "axes"], ["c0"]),
        helper.make_node("Conv", ["c0", "w", "cbias"], ["m"]),
        helper.make_node("Equal", ["m", "T"], ["hotb"]),
        helper.make_node("Cast", ["hotb"], ["hot"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["hot", "pads", "pad0"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t056_pattern_classifier",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
