#!/usr/bin/env python3
"""Task 249 minimal rebuild: horizontal self-tiling (width doubled).

Rule (verified 265/265 in numpy): output = input concatenated with itself
horizontally; output width = 2*W where W is the input width. In one-hot space:
output column j = input column (j if j<W else j-W). For j>=2W the source column
j-W lands in the zero-padded region of the input, so those output columns are
all-zero (correct pad). W is recovered as the number of columns that contain any
real (one-hot) cell.

Graph (opset 12), cost 428 (mem 398 + params 30), Gather along width axis 3:
  colmax = ReduceMax(input, axes=[0,1,2])             (30,) f32  1 if real col
  Wf     = ReduceSum(colmax)                          ()    f32  input width W
  W      = Cast(Wf -> int32)                          ()    int32
  jltW   = Less(arange30_i32, W)                      (30,) bool j < W
  jmW    = Sub(arange30_i32, W)                       (30,) int32 j - W
  idx    = Where(jltW, arange30_i32, jmW)             (30,) int32
  output = Gather(input, idx, axis=3)                 (1,10,30,30)  FREE output
Each real cell is one-hot so ReduceMax over channels+rows is 1 for present cols
and 0 for pad cols; their sum is exactly W.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task249.onnx"
TASK = 249


def build():
    init = [
        numpy_helper.from_array(np.arange(30, dtype=np.int32), "ar30"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["colmax"],
                         axes=[0, 1, 2], keepdims=0),
        helper.make_node("ReduceSum", ["colmax"], ["Wf"], keepdims=0),
        helper.make_node("Cast", ["Wf"], ["W"], to=TensorProto.INT32),
        helper.make_node("Less", ["ar30", "W"], ["jltW"]),
        helper.make_node("Sub", ["ar30", "W"], ["jmW"]),
        helper.make_node("Where", ["jltW", "ar30", "jmW"], ["idx"]),
        helper.make_node("Gather", ["input", "idx"], ["output"], axis=3),
    ]
    graph = helper.make_graph(
        nodes, "t249_htile",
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
