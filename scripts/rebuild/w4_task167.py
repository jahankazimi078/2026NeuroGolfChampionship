#!/usr/bin/env python3
"""Task 167 minimal rebuild: distinct-color count -> diagonal pattern.

Rule (verified 268/268 in numpy): every grid is 3x3. Let n = number of
DISTINCT colors present in the input grid. The output is a 3x3 grid of color 5:
  n == 1 (uniform grid)  -> top row             [[5,5,5],[0,0,0],[0,0,0]]
  n == 2                 -> main diagonal        [[5,0,0],[0,5,0],[0,0,5]]
  n == 3                 -> anti diagonal        [[0,0,5],[0,5,0],[5,0,0]]
All other cells 0.

Graph (opset 12):
  pres = ReduceMax(input, axes=[2,3])      (1,10,1,1) f32  channel present?
  n    = ReduceSum(pres, axes=[1,2,3])     (1,)       f32  distinct count
  ni   = Cast(n -> int64)                   (1,)
  P    = Gather(LUT[4,10,3,3], ni, axis=0)  (1,10,3,3) f32  selected pattern
  Pp   = Pad(P, [0,0,0,0,0,27,0,27], 0)     (1,10,30,30)
  out  = Greater(Pp, 0)                      bool (output FREE)
LUT params = 4*10*3*3 = 360 (only [1,5],[2,5],[3,5] nonzero; index 0 unused).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task167.onnx"
TASK = 167


def build():
    top = np.zeros((3, 3), np.float32); top[0] = 1.0
    diag = np.eye(3, dtype=np.float32)
    anti = np.fliplr(np.eye(3)).astype(np.float32)
    # only colors 0 and 5 ever appear -> store just channels 0..5.
    # index by (n-1): n in {1,2,3} -> {0,1,2}, so 3 entries (no wasted slot).
    LUT = np.zeros((3, 6, 3, 3), np.uint8)
    for k, pat in ((0, top), (1, diag), (2, anti)):
        LUT[k, 5] = pat.astype(np.uint8)            # color 5 where pattern fires
        LUT[k, 0] = (1.0 - pat).astype(np.uint8)    # color 0 elsewhere in grid

    init = [
        numpy_helper.from_array(LUT, "lut"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 4, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["pres"],
                         axes=[2, 3], keepdims=1),
        helper.make_node("ReduceSum", ["pres"], ["n"],
                         axes=[1, 2, 3], keepdims=0),
        helper.make_node("Sub", ["n", "one"], ["nm1"]),
        helper.make_node("Cast", ["nm1"], ["ni"], to=TensorProto.INT64),
        helper.make_node("Gather", ["lut", "ni"], ["Pu"], axis=0),
        helper.make_node("Pad", ["Pu", "pads", "u0"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t167_distinct_diag",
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
