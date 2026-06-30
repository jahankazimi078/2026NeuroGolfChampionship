#!/usr/bin/env python3
"""Task 67 minimal rebuild: de-tile (keep first H of 3H columns).

Rule (verified 266/266 in numpy): the input is the HxH output tiled 3x
horizontally (input is Hx3H). The output is the first H columns of the input.
Present columns of the padded input one-hot are exactly 0..3H-1 (contiguous),
so column c belongs to the output iff c < H iff column 3c is present.
Thus keep[c] = colpres[3c]; output one-hot = input one-hot * keep (broadcast),
and rows >= H are already empty so no row mask is needed.

Graph (opset 12), 3 nodes:
  colpres = ReduceMax(input, axes=[1,2], keepdims=1)   (1,1,1,30) f32  col present
  keep    = Gather(colpres, idx=3c clamped, axis=3)    (1,1,1,30) f32  keep mask
  output  = Mul(input, keep)                           (1,10,30,30) f32  FREE output
run_network thresholds output>0: 1.0 only where input hot AND column kept.

params: idx (30). intermediates: colpres + keep ((1,1,1,30) f32 each).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task067.onnx"
TASK = 67


def build():
    idx = np.clip(3 * np.arange(30), 0, 29).astype(np.int64)
    init = [
        numpy_helper.from_array(idx, "idx"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["colpres"],
                         axes=[1, 2], keepdims=1),
        helper.make_node("Gather", ["colpres", "idx"], ["keep"], axis=3),
        helper.make_node("Mul", ["input", "keep"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t067_detile",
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
