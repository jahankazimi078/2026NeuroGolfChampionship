#!/usr/bin/env python3
"""Task 296 minimal rebuild: 5x7 -> 3x3 cellwise union of four corner blocks.

Rule (verified 268/268 in numpy): input is always 5x7, output 3x3.  Output is
the cellwise union (max / nonzero overlay) of the four 3x3 corner blocks of the
input at rows {0,2} x cols {0,4}.  The four blocks never place two *different*
nonzero colors in the same output cell (0 conflicts over all examples), so the
overlay is unambiguous.

Graph (opset 12), three nodes:
  grid = Slice(input, [0:5, 0:7] on H,W)                 -> (1,10,5,7)   fp32
  conv = Conv(grid, W(10,1,3,5) grouped g=10, B(10,))    -> (1,10,3,3)   fp32
         per channel c, out[c,r,c'] = sum of grid[c] over the 4 corner taps
         {(r,  c'), (r+2,  c'), (r,  c'+4), (r+2,  c'+4)} + bias[c]
         bias[c]=-0.5 for c>=1 (fires when union count >=1),
         bias[0]=-3.5 (fires only when all 4 blocks are background -> count==4).
  out  = Pad(conv, [0,0,0,0, 0,0,27,27], 0.0)            -> (1,10,30,30) fp32

Slicing the input to 5x7 first keeps the conv output a tiny (1,10,3,3) tensor.

The harness thresholds output > 0.0: inside the 3x3 grid exactly one channel is
positive (decode verified 268/268); pad region is 0 (<=0) so nothing fires
outside the grid.  Background channel 0 fires only where all four corner blocks
are color 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task296.onnx"
TASK = 296


def build():
    # grouped conv weight: groups=10 -> shape (out=10, in/groups=1, kH=3, kW=5)
    W = np.zeros((10, 1, 3, 5), np.float32)
    for ci in range(10):
        for dr in (0, 2):
            for dc in (0, 4):
                W[ci, 0, dr, dc] = 1.0
    B = np.full(10, -0.5, np.float32)
    B[0] = -3.5

    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "B"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "sstart"),
        numpy_helper.from_array(np.array([5, 7], np.int64), "send"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "saxes"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0.0, np.float32), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sstart", "send", "saxes"],
                         ["grid"]),
        helper.make_node(
            "Conv", ["grid", "W", "B"], ["conv"],
            group=10, kernel_shape=[3, 5], pads=[0, 0, 0, 0], strides=[1, 1]),
        helper.make_node("Pad", ["conv", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t296_corner_union",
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
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
