#!/usr/bin/env python3
"""Task 352 minimal rebuild: 3x3 halo (color 1) around every color-2 cell.

Rule (verified 266/266 in numpy across train+test+arc-gen): every cell equal to
color 2 dilates a 3x3 box; each cell in that box that is currently EMPTY (color 0)
becomes color 1. All other colors are preserved unchanged. Input never contains
color 1; color 1 appears only as the halo.

Single grouped Conv (groups=2) -> output (1,10,30,30), thresholded >0 by harness.
Memory = 0 (only tensor besides free input/output is none). Cost = params.
  W: (10,5,3,3) = 450 ; B: (10,) = 10  -> cost 460  (vs current 910).

groups=2 splits input/output into [0,5) and [5,10). Output channels 0,1 (which need
input ch0 'empty' and ch2 '2-source') live in group 0 which sees input ch0..4, so the
cross-channel dependency is satisfied without a full (10,10,3,3) kernel.

Per output channel (all bias-free except ch1):
  ch0 (empty & NOT dilated): in0 center +1, in2 8-neighbors -1  -> >0 iff empty & no 2 nbr
  ch1 (empty &     dilated): in0 center +9, in2 3x3 +1, bias -9 -> >0 iff empty & >=1 2 in 3x3
                              (in0=0 colored cell: 9*0 + k - 9 <= 0; empty no 2: 9-9=0)
  ch2..ch9 (identity):       own-channel center +1
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task352.onnx"
TASK = 352


def build():
    W = np.zeros((10, 5, 3, 3), np.float32)
    B = np.zeros((10,), np.float32)

    # group 0: out 0..4 see in 0..4 (within-group input idx == channel idx)
    # ch0: empty & not dilated
    W[0, 0, 1, 1] = 1.0          # in0 center
    W[0, 2] = -1.0               # in2 8-neighbours -1
    W[0, 2, 1, 1] = 0.0          # (center not a neighbour)
    # ch1: empty & dilated
    W[1, 0, 1, 1] = 9.0          # in0 center
    W[1, 2] = 1.0                # in2 full 3x3 +1
    B[1] = -9.0
    # ch2,3,4 identity (own center), within-group input idx == channel idx
    W[2, 2, 1, 1] = 1.0
    W[3, 3, 1, 1] = 1.0
    W[4, 4, 1, 1] = 1.0
    # group 1: out 5..9 see in 5..9 (within-group input idx == channel-5)
    W[5, 0, 1, 1] = 1.0          # in5
    W[6, 1, 1, 1] = 1.0          # in6
    W[7, 2, 1, 1] = 1.0          # in7
    W[8, 3, 1, 1] = 1.0          # in8
    W[9, 4, 1, 1] = 1.0          # in9

    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "B"),
    ]
    node = helper.make_node(
        "Conv", ["input", "W", "B"], ["output"],
        kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], group=2)
    graph = helper.make_graph(
        [node], "t352_halo",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
