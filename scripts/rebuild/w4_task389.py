#!/usr/bin/env python3
"""Task 389 minimal rebuild: two-color swap via runtime Gather permutation.

Rule (verified 266/266 in numpy): every input grid has exactly two non-pad
colors, one of which is always 5. Let j_other be the other color. The output
recolors so that:
  output color 0  (background) sits where the input was j_other, and
  output color j_other sits where the input was 5.
Equivalently the output is the input with channel 5 and channel j_other content
swapped, and the (old) j_other content moved into channel 0.

Graph (opset 12): build a (10,) int64 channel-permutation index at runtime, then
one Gather over channel axis copies input channels into output channels:
  output[:, j] = input[:, idx[j]]
with idx[0]=j_other, idx[j_other]=5, idx[everything else]=0. Input channel 0 is
always empty (no color-0 cells), so all the idx=0 slots produce all-zero (color-0
absent) channels -> the only nonzero output channels are 0 and j_other. Channel 5
also maps to idx=0 (empty) so the old 5-cells vanish from channel 5.

idx = j_other * e0 + 5 * onehot(j_other)
  idx[0]       = j_other*1 + 5*0       = j_other  (j_other != 0)
  idx[j_other] = j_other*0 + 5*1       = 5
  idx[else]    = 0

All intermediates are tiny (<= 10 elements); the (1,10,30,30) Gather output is
the graph output (FREE). Cost is dominated by a handful of <=10-elem tensors.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task389.onnx"
TASK = 389


def build():
    # idx = p @ M with M = diag(fivev) + outer(arange_m, e0):
    #   idx[k] = fivev[k]*p[k] + e0[k] * sum_j arange_m[j]*p[j]
    #          = 5 at the present non-5 channel (j_other), and j_other at index 0.
    # arange_m[k]=k except channel 5 -> 0;  fivev[k]=5 except channel 5 -> 0.
    arange_m = np.arange(10, dtype=np.float32)
    arange_m[5] = 0.0
    fivev = np.full((10,), 5.0, np.float32)
    fivev[5] = 0.0
    e0 = np.zeros((10,), np.float32)
    e0[0] = 1.0
    M = (np.diag(fivev) + np.outer(arange_m, e0)).astype(np.float32)  # (10,10)
    init = [
        numpy_helper.from_array(M, "M"),
    ]
    nodes = [
        # presence per channel over spatial -> p[k]=1 iff color k occurs
        helper.make_node("ReduceMax", ["input"], ["p"],
                         axes=[0, 2, 3], keepdims=0),       # (10,) f32
        helper.make_node("MatMul", ["p", "M"], ["idxf"]),  # (10,) f32
        helper.make_node("Cast", ["idxf"], ["idx"], to=TensorProto.INT32),  # (10,)
        helper.make_node("Gather", ["input", "idx"], ["output"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "t389_color_swap",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
