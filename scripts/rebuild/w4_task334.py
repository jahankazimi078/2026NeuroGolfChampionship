#!/usr/bin/env python3
"""Task 334 minimal rebuild: color -> fixed 3x3 cross-pattern in color 5.

Rule (verified 271/271 in numpy): every input is 5x5 with a single non-zero
color in {1,2,3}; output is a fixed 3x3 pattern (all color 5) chosen by that
color:
  color 1 -> [[0,5,0],[5,5,5],[0,5,0]]   (plus-sign)
  color 2 -> [[5,5,5],[0,5,0],[0,5,0]]   (T-up)
  color 3 -> [[0,0,5],[0,0,5],[5,5,5]]   (corner)

Graph (opset 12):
  v   = ReduceMax(input, axes=[0,2,3])  -> (10,)  presence of each color
  m   = MatMul(v, W)                    -> (9,)    W (10,9) rows = flat 3x3 mask
  mr  = Reshape(m, [1,1,3,3])
  b   = Greater(mr, 0)                  -> (1,1,3,3) bool
  out = Pad(b, [0,5,0,0, 0,4,27,27])    -> (1,10,30,30) bool  (channel 5 only)
Output (Pad result) is FREE; only intermediates v(10),m(9),mr(9),b(9) counted.
Params: W (90) + pad consts.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task334.onnx"
TASK = 334

PAT = {
    2: np.array([[5, 5, 5], [0, 5, 0], [0, 5, 0]]),
    1: np.array([[0, 5, 0], [5, 5, 5], [0, 5, 0]]),
    3: np.array([[0, 0, 5], [0, 0, 5], [5, 5, 5]]),
}


def build():
    # Wp: presence(10,) -> flattened 3x3 pattern mask p (color-5 cells).
    # only colors 1,2,3 ever appear -> use 3-row weight on sliced presence.
    Wp = np.zeros((3, 9), np.float32)
    for c, p in PAT.items():
        Wp[c - 1] = (p > 0).astype(np.float32).ravel()
    # out_small = A + B*p, broadcast (1,10,1,1) over (1,1,3,3):
    #   where p==1 -> A+B = e5 (channel 5 fires)
    #   where p==0 -> A   = e0 (channel 0 / background fires)
    # channel one-hots as uint8: where pattern==1 emit color-5 onehot,
    # else color-0 (background) onehot.
    e0 = np.zeros((1, 10, 1, 1), np.uint8); e0[0, 0] = 1
    e5 = np.zeros((1, 10, 1, 1), np.uint8); e5[0, 5] = 1
    pads = np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64)
    init = [
        numpy_helper.from_array(Wp, "Wp"),
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([4], np.int64), "e4"),
        numpy_helper.from_array(np.array([1, 1, 3, 3], np.int64), "shp"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(e5, "e5"),
        numpy_helper.from_array(e0, "e0"),
        numpy_helper.from_array(pads, "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padval"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["v"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("Slice", ["v", "s1", "e4"], ["v3"]),
        helper.make_node("MatMul", ["v3", "Wp"], ["p"]),
        helper.make_node("Reshape", ["p", "shp"], ["pr"]),
        helper.make_node("Greater", ["pr", "zero"], ["pb"]),
        helper.make_node("Where", ["pb", "e5", "e0"], ["small"]),
        helper.make_node("Pad", ["small", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t334_color_pattern",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
