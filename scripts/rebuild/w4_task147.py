#!/usr/bin/env python3
"""Task 147 minimal rebuild: color-3 cells with a same-color 4-neighbor -> 8.

Rule (verified 267/267 in numpy): input grids contain only colors 0 and 3.
A cell of color 3 becomes 8 iff at least one of its 4 (up/down/left/right)
neighbors is also color 3; isolated 3s stay 3; color-0 cells stay 0.

Graph (opset 12):
  value = Conv(input)   weight reads ONLY channel 3: center=10, 4-cross=1
          -> value = 10*is3_center + (#color3 4-neighbors)   (1,1,30,30) f32
          value==10  : color3, no 3-neighbor  -> code 3
          value>=11  : color3, has 3-neighbor -> code 8
          value<=9   : not color3             -> code 0 (also pad cells!)
  present = ReduceSum(input, ch axis)  -> 1 inside grid, 0 in pad   (1,1,30,30)
  code    = Where(value>=11, 8, Where(value>=10, 3, 0))   uint8
  final   = Where(present>0, code, 200)   pad -> sentinel 200       uint8
  out     = Equal(final, rng)   rng=(1,10,1,1) [0,200,200,3,200,...,8,...,200]
          channel c fires iff final==rng[c]: ch0<-0, ch3<-3, ch8<-8; FREE output
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task147.onnx"
TASK = 147


def build():
    # Conv weight (1,10,3,3): only channel 3 is nonzero.
    w = np.zeros((1, 10, 3, 3), np.float32)
    w[0, 3, 1, 1] = 10.0          # center color-3
    w[0, 3, 0, 1] = 1.0           # up
    w[0, 3, 2, 1] = 1.0           # down
    w[0, 3, 1, 0] = 1.0           # left
    w[0, 3, 1, 2] = 1.0           # right

    rng = np.full((1, 10, 1, 1), 200, np.uint8)
    rng[0, 0, 0, 0] = 0
    rng[0, 3, 0, 0] = 3
    rng[0, 8, 0, 0] = 8

    init = [
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(np.array(11, np.float32), "t11"),
        numpy_helper.from_array(np.array(10, np.float32), "t10"),
        numpy_helper.from_array(np.array(0, np.float32), "t0"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(3, np.uint8), "c3"),
        numpy_helper.from_array(np.array(0, np.uint8), "c0"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(rng, "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w"], ["value"],
                         pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
        helper.make_node("ReduceSum", ["input"], ["present"],
                         axes=[1], keepdims=1),
        helper.make_node("GreaterOrEqual", ["value", "t11"], ["is8"]),
        helper.make_node("GreaterOrEqual", ["value", "t10"], ["is3"]),
        helper.make_node("Greater", ["present", "t0"], ["pres"]),
        helper.make_node("Where", ["is3", "c3", "c0"], ["code1"]),
        helper.make_node("Where", ["is8", "c8", "code1"], ["code"]),
        helper.make_node("Where", ["pres", "code", "sent"], ["final"]),
        helper.make_node("Equal", ["final", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t147_adjacency",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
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
