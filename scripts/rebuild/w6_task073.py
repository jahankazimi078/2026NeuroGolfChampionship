#!/usr/bin/env python3
"""Task 073 minimal rebuild: a marked '1' falls to the bottom row.

Rule (verified 15/15 in numpy on train+test+arc-gen): inputs are 5x5 grids with a
row of '1's at row 2, each '1' sitting on a '5' at row 3, and a full row of '5's at
the bottom (row 4). Only colors 0,1,5 ever appear. The output keeps the '5' markers
at row 3 unchanged, fills the bottom row with '5' except where the '1' falls into its
own column (the '1' drops 2 rows, from row 2 to row 4), and the cell the '1' vacated
becomes background. Net per-cell rule, expressed as input-row offsets:
  out0[r] = in0[r] + in1[r]          (background reclaims the vacated '1' cell)
  out1[r] = in1[r-2]                 (the '1' falls 2 rows down)
  out5[r] = in5[r] - in1[r-2]        (bottom '5' is removed where a '1' lands)
Channels 2,3,4,6,7,8,9 are always all-zero (those colors never occur) -> their output
stays 0 -> all-false, which is correct (color absent).

Graph (opset 12), single Conv, 200 params, 0 intermediate memory (output is FREE):
  out = Conv(input, W)  with kernel_shape=[2,1], dilations=[2,1], pads=[2,0,0,0]
Dilation-2 over a height-2 kernel makes the two taps read input rows r-2 (tap0) and
r (tap1) -- exactly the two offsets the rule needs -- so the kernel height drops from
the previous model's 3 to 2 (300 -> 200 params). Output left as raw conv values; the
harness thresholds >0 so positive class wins per cell, padding stays <=0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task073.onnx"
TASK = 73


def build():
    W = np.zeros((10, 10, 2, 1), np.float32)
    # tap0 -> input row r-2, tap1 -> input row r
    W[0, 0, 1, 0] = 1.0   # out0[r] += in0[r]
    W[0, 1, 1, 0] = 1.0   # out0[r] += in1[r]   (vacated '1' cell -> background)
    W[1, 1, 0, 0] = 1.0   # out1[r]  = in1[r-2] ('1' falls 2 rows)
    W[5, 5, 1, 0] = 1.0   # out5[r] += in5[r]
    W[5, 1, 0, 0] = -1.0  # out5[r] -= in1[r-2] (remove bottom '5' where '1' lands)

    init = [numpy_helper.from_array(W, "W")]
    node = helper.make_node(
        "Conv", ["input", "W"], ["output"],
        kernel_shape=[2, 1], dilations=[2, 1], pads=[2, 0, 0, 0],
        strides=[1, 1])
    graph = helper.make_graph(
        [node], "t073_fall",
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
