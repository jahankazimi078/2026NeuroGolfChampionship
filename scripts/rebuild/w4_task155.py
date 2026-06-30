#!/usr/bin/env python3
"""Task 155 minimal rebuild: vertical flip (flip up-down) of the grid.

Rule (verified 266/266 in numpy): output = input[::-1] (rows reversed),
same shape as input. The one-hot input is anchored top-left in a 30x30 pad,
with grid height H. A vertical flip maps row r -> H-1-r for r in [0,H).

Trick (no Where needed): build a single per-row gather index
    idx[r] = (H-1) - r            for r in [0, 30)
For r >= H this is negative; ONNX Gather treats a negative index k as 30+k,
which lands on a PAD row (>= H), all-zero, so the pad region stays zero.
For r in [0, H) it picks the mirrored real row. Then a single Gather along
axis=2 (height) of the one-hot input is exactly the flipped one-hot grid;
argmax/crop by the harness reproduces the flipped grid.

H is recovered from per-row presence:
    rowpres = Greater(ReduceSum(input, axes=[1,3]), 0)   (1,30) bool
    H       = ReduceSum(Cast(rowpres,int32), axes=[1])   (1,1)  int32

Graph (opset 12): 6 nodes, tiny int intermediates.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task155.onnx"
TASK = 155


def build():
    init = [
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        # rng = row indices (1,30) so (H-1) - rng broadcasts -> (1,30)
        numpy_helper.from_array(
            np.arange(30, dtype=np.int32), "rng"),               # (30,)
        numpy_helper.from_array(np.array(1, np.int32), "one"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["rs"],
                         axes=[1, 3], keepdims=0),               # (1,30) f32
        helper.make_node("Greater", ["rs", "zero"], ["pres"]),   # (1,30) bool
        helper.make_node("Cast", ["pres"], ["presi"], to=TensorProto.INT32),
        helper.make_node("ReduceSum", ["presi"], ["H"],
                         axes=[0, 1], keepdims=0),               # () int32 scalar
        helper.make_node("Sub", ["H", "one"], ["Hm1"]),         # () scalar
        helper.make_node("Sub", ["Hm1", "rng"], ["idx"]),       # (30,) int32
        helper.make_node("Gather", ["input", "idx"], ["output"], axis=2),
    ]
    graph = helper.make_graph(
        nodes, "t155_vflip",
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
