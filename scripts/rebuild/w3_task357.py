#!/usr/bin/env python3
"""Task 357 minimal rebuild: diagonal ball-bounce, background 8.

Rule (verified 13/13 in numpy): the grid is always 10 rows x W columns
(W in 2..10), input has a single 1 at (9,0) and is otherwise 0; output is a
10xW grid, all 8 except a single 1 per row tracing a ball launched from the
bottom-left going up-right and reflecting off the side walls. For row r
(r=0..9), let k = 9-r (height above the bottom), P = 2*(W-1); the ball column
is the triangle wave col[r] = (W-1) - |(k mod P) - (W-1)|. The pattern depends
ONLY on W; W is recovered from the channel-0 (in-grid) padding extent.

Graph (opset 12). All intermediates are tiny (<=30-element fp32 or
(10,30)/(30,30) uint8); single (1,10,30,30) bool output is FREE.

  occ   = ReduceMax(input, axes=[1,2])               (1,1,1,30) f32  col occ
  Wf    = ReduceSum(occ)                              ()         f32  width
  Wm1   = Wf - 1                                      ()              W-1
  P     = 2*Wm1                                       ()              period
  m     = k - P*Floor(k/P)                            (10,1)          k mod P
  col   = Wm1 - |m - Wm1|                             (10,1)          triangle wave
  ar30  = arange(30)                                  (1,30)
  ball  = Equal(ar30, col)                            (10,30) bool    the 1s
  inside= Less(ar30, Wf)                              (1,30)  bool    c<W
  inner = Where(inside, c8, c200)                     (10,30) uint8   8 vs sentinel
  M     = Where(ball, c1, inner)                      (10,30) uint8   1 on ball
  Mp    = Pad(M, [0,0,20,0], 200)                     (30,30) uint8   bottom-pad rows
  out   = Equal(Reshape(Mp,(1,1,30,30)), rng)         (1,10,30,30) bool  FREE
Channel 1 fires where M==1, channel 8 where M==8; sentinel 200 (and pad) match
no channel so the pad region and out-of-grid cells are all-false.
uint8 chosen because ORT has no int8 Where/Equal kernels.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task357.onnx"
TASK = 357


def build():
    k = np.arange(9, -1, -1, dtype=np.float32).reshape(1, 1, 10, 1)  # [9..0]
    init = [
        numpy_helper.from_array(k, "k"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 1, 1, 10), "ar10"),
        numpy_helper.from_array(np.array(1, np.uint8), "c1"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(200, np.uint8), "c200"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["occ"],
                         axes=[1, 2], keepdims=0),          # (1,30)
        helper.make_node("ReduceSum", ["occ"], ["Wf"], keepdims=0),  # ()
        helper.make_node("Sub", ["Wf", "one"], ["Wm1"]),
        helper.make_node("Mul", ["Wm1", "two"], ["P"]),
        helper.make_node("Div", ["k", "P"], ["q"]),
        helper.make_node("Floor", ["q"], ["fq"]),
        helper.make_node("Mul", ["fq", "P"], ["pm"]),
        helper.make_node("Sub", ["k", "pm"], ["m"]),
        helper.make_node("Sub", ["m", "Wm1"], ["mc"]),
        helper.make_node("Abs", ["mc"], ["amc"]),
        helper.make_node("Sub", ["Wm1", "amc"], ["col"]),   # (10,1)
        helper.make_node("Equal", ["ar10", "col"], ["ball"]),   # (1,1,10,10)
        helper.make_node("Less", ["ar10", "Wf"], ["inside"]),   # (1,1,1,10)
        helper.make_node("Where", ["inside", "c8", "c200"], ["inner"]),  # (1,1,1,10)
        helper.make_node("Where", ["ball", "c1", "inner"], ["M"]),       # (1,1,10,10)
        helper.make_node("Pad", ["M", "pads", "c200"], ["Mp"]),          # (1,1,30,30)
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t357_bounce",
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
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points if points is not None else None}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
