#!/usr/bin/env python3
"""Task 375 minimal rebuild: draw an X (both diagonals) through the grid center.

Rule (verified 58/58 in numpy): the input is a square odd-sized grid (3..15) of a
single color C at the canvas top-left, with one 0 at its exact center. The output
sets every cell on either diagonal through the center to color 0 and keeps color C
everywhere else inside the grid: cell (r,c) -> 0 iff |r-cr| == |c-cc| (center
(cr,cc)). The lone center 0 is on both diagonals, so the X cells become color 0.

Construction (single fused Conv):
  The center cell is the unique 1 in input channel 0. A 15x15 X-kernel (1 on its
  diagonals, reach +/-7 >= max center offset 7) on channel 0 convolves that point
  into the X mask. We FUSE the inside-grid (present) test into the SAME conv: add a
  large constant bigM to the kernel's center tap on ALL 10 channels and set bias
  -bigM. Then conv(cell) = X + bigM*present - bigM, so conv > 0.5 exactly when the
  cell is on the X AND inside the grid (present=1). Pad / off-grid X arms get
  conv < 0 because present=0. Cells flagged on-the-X-inside become one-hot color 0
  (e0); all others keep their original input one-hot (color C inside, 0 in pad).

Graph (opset 12), 3 nodes:
  cv   = Conv(input, ker[1,10,15,15], bias[-bigM], pad 7)  (1,1,30,30) f32
  cond = Greater(cv, 0.5)                                  (1,1,30,30) bool
  out  = Where(cond, e0[1,10,1,1], input)                  (1,10,30,30) f32 (FREE)
mem = 3600 (cv) + 900 (cond) = 4500; params = 2250 (ker) + 1 (bias) + 1 (thr)
+ 10 (e0).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task375.onnx"
TASK = 375
K = 15
HALF = 7
BIGM = 10.0


def build():
    ker = np.zeros((1, 10, K, K), np.float32)
    for a in range(K):
        for b in range(K):
            if abs(a - HALF) == abs(b - HALF):
                ker[0, 0, a, b] = 1.0
    ker[0, :, HALF, HALF] += BIGM          # fold present-test into center tap
    bias = np.array([-BIGM], np.float32)
    e0 = np.zeros((1, 10, 1, 1), np.float32)
    e0[0, 0, 0, 0] = 1.0
    init = [
        numpy_helper.from_array(ker, "ker"),
        numpy_helper.from_array(bias, "bias"),
        numpy_helper.from_array(np.array(0.5, np.float32), "thr"),
        numpy_helper.from_array(e0, "e0"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "ker", "bias"], ["cv"],
                         pads=[HALF, HALF, HALF, HALF]),
        helper.make_node("Greater", ["cv", "thr"], ["cond"]),
        helper.make_node("Where", ["cond", "e0", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t375_xdiagonal",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
