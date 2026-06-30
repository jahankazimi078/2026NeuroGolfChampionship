#!/usr/bin/env python
"""task180: 8x8 -> 4x4 quadrant overlay, priority 5 > 6 > 9 > 4.

Single Conv node (zero memory, cost = params only):
  kernel 2x2, dilation 4  -> taps at spatial offsets {0,4} x {0,4}
  pads [0,0,4,4]          -> output position (r,c) reads input (r,c),(r,c+4),(r+4,c),(r+4,c+4)
  group=2                 -> weight (10,5,2,2) = 200 params (+10 bias) = 210 total

Let q4=X[4,(r,c)], q5=X[5,(r,c+4)], q6=X[6,(r+4,c)], q9=X[9,(r+4,c+4)] for r,c in 0..3.
Inside the 8x8 grid, X[0] is the complement of the quadrant color at that cell:
  X[0,(r,c)]=1-q4, X[0,(r,c+4)]=1-q5, X[0,(r+4,c)]=1-q6, X[0,(r+4,c+4)]=1-q9.

Output-channel formulas (output > 0 iff that color wins; harness tests > 0.0):
  ch5 = q5
  ch6 = q6 - q5
  ch9 = q9 - q5 - q6
  ch4 = q4 + (1-q5) + (1-q6) + (1-q9) - 3  = q4 - q5 - q6 - q9      (group 0; bias -3)
  ch0 = (1-q5) + (1-q6) + (1-q9) - q4 - 2  = 1 - q4 - q5 - q6 - q9  (group 0; bias -2)
Outside the 4x4 region every used tap that could be 1 is dominated by the bias
(at most one in-grid X0 tap per position, biases -2/-3) or the tap reads outside
the 8x8 grid where the one-hot input is all-zero -> all channels <= 0 there.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = ROOT + "/data/processed/rebuild_w1/task180.onnx"
TASK = 180


def build():
    W = np.zeros((10, 5, 2, 2), np.float32)
    B = np.zeros(10, np.float32)
    # group 0: out ch 0..4 read in ch 0..4 (j = input channel)
    # ch0 = X0(0,4) + X0(4,0) + X0(4,4) - X4(0,0) - 2
    W[0, 0, 0, 1] = 1
    W[0, 0, 1, 0] = 1
    W[0, 0, 1, 1] = 1
    W[0, 4, 0, 0] = -1
    B[0] = -2
    # ch4 = X4(0,0) + X0(0,4) + X0(4,0) + X0(4,4) - 3
    W[4, 4, 0, 0] = 1
    W[4, 0, 0, 1] = 1
    W[4, 0, 1, 0] = 1
    W[4, 0, 1, 1] = 1
    B[4] = -3
    # group 1: out ch 5..9 read in ch 5..9 (j = input channel - 5)
    # ch5 = X5(0,4)
    W[5, 0, 0, 1] = 1
    # ch6 = X6(4,0) - X5(0,4)
    W[6, 1, 1, 0] = 1
    W[6, 0, 0, 1] = -1
    # ch9 = X9(4,4) - X5(0,4) - X6(4,0)
    W[9, 4, 1, 1] = 1
    W[9, 0, 0, 1] = -1
    W[9, 1, 1, 0] = -1

    node = helper.make_node(
        "Conv", ["input", "w", "b"], ["output"],
        kernel_shape=[2, 2], dilations=[4, 4], strides=[1, 1],
        pads=[0, 0, 4, 4], group=2,
    )
    graph = helper.make_graph(
        [node], "t180",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        initializer=[
            helper.make_tensor("w", TensorProto.FLOAT, W.shape, W.flatten()),
            helper.make_tensor("b", TensorProto.FLOAT, B.shape, B),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


if __name__ == "__main__":
    build()
    sys.path.insert(0, ROOT + "/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points}")
    assert wrong == 0
