#!/usr/bin/env python3
"""Task 166 minimal rebuild: fill background inside the 8-shape bounding box.

Rule (verified 266/266 over train+test+arc-gen): the input contains a blob of
color 8 on a 0 background (only colors 0 and 8 appear). Every background-0 cell
inside the axis-aligned bounding box of the 8s is recolored to 2; 8s stay 8;
background outside the box stays 0; pad cells stay empty.

Bounding box without Loop/NonZero:
  rowany[i] = any 8 in row i ; colany[j] = any 8 in col j
  rowin[i]  = (Lower@rowany>0) & (Upper@rowany>0)   # minrow<=i<=maxrow
  colin[j]  = (Lower@colany>0) & (Upper@colany>0)
  bbox      = outer(rowin, colin)
Channel planes are sliced from the FREE float input. A single uint8 label map M
(shape (1,1,30,30): 0/2/8 = colors, 255 = pad sentinel) is built, then
Equal(M, range(10) shaped (1,10,1,1)) broadcasts directly to the (1,10,30,30)
FREE bool output -> no (10,30,30) intermediate.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task166.onnx"
TASK = 166


def build():
    init = [
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(np.array(0, np.uint8), "k0"),
        numpy_helper.from_array(np.array(2, np.uint8), "k2"),
        numpy_helper.from_array(np.array(8, np.uint8), "k8"),
        numpy_helper.from_array(np.array(255, np.uint8), "k255"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(np.array([8], np.int64), "c8s"),
        numpy_helper.from_array(np.array([9], np.int64), "c8e"),
        numpy_helper.from_array(np.array([0], np.int64), "c0s"),
        numpy_helper.from_array(np.array([1], np.int64), "c0e"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array(2, np.int64), "ah"),  # height axis
        numpy_helper.from_array(np.array(3, np.int64), "aw"),  # width axis
    ]
    nodes = [
        # float channel planes (from FREE input)
        helper.make_node("Slice", ["input", "c8s", "c8e", "ax1"], ["e4f"]),
        helper.make_node("Slice", ["input", "c0s", "c0e", "ax1"], ["b4f"]),
        # masks (1,1,30,30) bool
        helper.make_node("Greater", ["e4f", "zerof"], ["eight"]),
        helper.make_node("Greater", ["b4f", "zerof"], ["bgm"]),
        # rowany (1,1,30,1) / colany (1,1,1,30) float
        helper.make_node("ReduceMax", ["e4f"], ["rowany"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["e4f"], ["colany"], axes=[2], keepdims=1),
        # row band via cumulative sum (prefix & suffix) along height
        helper.make_node("CumSum", ["rowany", "ah"], ["rpre"]),
        helper.make_node("CumSum", ["rowany", "ah"], ["rsuf"], reverse=1),
        helper.make_node("Mul", ["rpre", "rsuf"], ["rprod"]),
        helper.make_node("Greater", ["rprod", "zerof"], ["rowin4"]),  # (1,1,30,1)
        # col band along width
        helper.make_node("CumSum", ["colany", "aw"], ["cpre"]),
        helper.make_node("CumSum", ["colany", "aw"], ["csuf"], reverse=1),
        helper.make_node("Mul", ["cpre", "csuf"], ["cprod"]),
        helper.make_node("Greater", ["cprod", "zerof"], ["colin4"]),  # (1,1,1,30)
        # bbox & ch2
        helper.make_node("And", ["rowin4", "colin4"], ["bbox"]),
        helper.make_node("And", ["bgm", "bbox"], ["ch2"]),
        # label map M (1,1,30,30) uint8
        helper.make_node("Where", ["bgm", "k0", "k255"], ["m0"]),
        helper.make_node("Where", ["ch2", "k2", "m0"], ["m1"]),
        helper.make_node("Where", ["eight", "k8", "m1"], ["M"]),
        # output (1,10,30,30) bool = FREE
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t166_bboxfill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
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
