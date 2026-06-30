#!/usr/bin/env python3
"""Task 220 minimal rebuild: 3x3 ring (border + kept center) around each marker.

Rule (verified 267/267 in numpy): each non-zero marker pixel is surrounded by a
3x3 block. The center cell keeps the marker's original color; the 8 surrounding
cells get a border color determined by the marker color:
  2 -> border 1, 3 -> border 6, 8 -> border 4.
Markers are always >=3 cells apart (Chebyshev), so 3x3 blocks never overlap.
Input colors only ever {0,2,3,8}; markers per grid in {1,2,3}.

Graph (opset 12), single Conv, 810 params, 0 intermediate bytes (output FREE):
  out = Conv(input, W, pad=1)   W shape (9,10,3,3)
    - center pass-through: W[c,c,1,1]=1 for c in {2,3,8}  (kept original color)
    - border ring:        W[bc, v] = ones(3,3) with center 0,
                          for (v->bc) in {2->1, 3->6, 8->4}
  Conv output values are 0/1 (no overlap); harness thresholds >0 and reads
  channel count (9) from the output shape, so colors 0..8 are representable.
  Exactly one channel >0 per in-grid cell; pad region stays 0 (zero input).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task220.onnx"
TASK = 220
CMAP = {2: 1, 3: 6, 8: 4}  # marker color -> border color


def build():
    W = np.zeros((9, 10, 3, 3), dtype=np.float32)
    for c in (2, 3, 8):          # keep center color
        W[c, c, 1, 1] = 1.0
    for v, bc in CMAP.items():   # 3x3 border ring (center excluded)
        k = np.ones((3, 3), dtype=np.float32)
        k[1, 1] = 0.0
        W[bc, v] = k
    init = [numpy_helper.from_array(W, "W")]
    nodes = [
        helper.make_node("Conv", ["input", "W"], ["output"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "t220_ring",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 9, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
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
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
