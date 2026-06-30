#!/usr/bin/env python3
"""Task 087 minimal rebuild: rotate grid 180 degrees.

Rule (verified 266/266 in numpy): output = rot180(input) = input reversed on
both spatial axes. All grids are 3x3 anchored top-left in the 30x30 frame.

Graph (opset 12), 2 nodes:
  sl  = Slice(input, starts=[2,2], ends=[-4,-4], axes=[2,3], steps=[-1,-1])
        -> reverses rows 0..2 and cols 0..2 -> (1,10,3,3) fp32  (rot180 region)
  out = Pad(sl, [0,0,0,0, 0,0,27,27], 0.0) -> (1,10,30,30) fp32  (FREE output)

Only intermediate is the (1,10,3,3) fp32 slice = 360 bytes. Output thresholded
at >0 by the harness, so the padded fp32 one-hot decodes correctly (pad = 0).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task087.onnx"
TASK = 87


def build():
    init = [
        numpy_helper.from_array(np.array([2, 2], np.int64), "starts"),
        numpy_helper.from_array(np.array([-31, -31], np.int64), "ends"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array([-1, -1], np.int64), "steps"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice",
                         ["input", "starts", "ends", "axes", "steps"], ["sl"]),
        helper.make_node("Pad", ["sl", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t087_rot180",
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
    import os
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
