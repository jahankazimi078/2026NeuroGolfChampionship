#!/usr/bin/env python3
"""Task 150 minimal rebuild: horizontal flip (mirror columns within grid width).

Rule (verified 266/266 in numpy): output = input flipped left-right within the
real grid (column j <- column W-1-j), where W is the grid width. Pad cells (cols
>= W) stay zero. Grids vary 3x3..9x9, colors 0-9.

Implemented with a single Gather on the column axis using a runtime-computed index
vector idx[j] = W-1-j for j<W, else 29 (a guaranteed-empty column). The Gather
output IS the graph output (free). W = number of columns containing any data.

For j>=W, rev=W-1-j is negative; Gather wraps negatives to cols 30+rev, which lie
in 21..29 (always empty since W<=9), so those output cols are zero. No mask needed.

Graph (opset 12), 5 nodes, 30 params:
  colmax = ReduceMax(input, axes=[0,1,2])   (30,) f32  per-column any-data
  W      = ReduceSum(colmax)                 ()    f32
  Wi     = Cast(W -> int64)                   ()
  rev    = Sub(Wi, ar1)                       (30,) int64   (W-1)-j, ar1[j]=j+1
  output = Gather(input, rev, axis=3)        (1,10,30,30)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task150.onnx"
TASK = 150


def build():
    init = [
        # ar1[j] = j + 1, so rev = Wi - ar1 = (W-1) - j (negatives wrap to empty cols)
        numpy_helper.from_array(np.arange(1, 31, dtype=np.int32), "ar1"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["colmax"],
                         axes=[0, 1, 2], keepdims=0),
        helper.make_node("ReduceSum", ["colmax"], ["W"], keepdims=0),
        helper.make_node("Cast", ["W"], ["Wi"], to=TensorProto.INT32),
        helper.make_node("Sub", ["Wi", "ar1"], ["rev"]),
        helper.make_node("Gather", ["input", "rev"], ["output"], axis=3),
    ]
    graph = helper.make_graph(
        nodes, "t150_hflip",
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
