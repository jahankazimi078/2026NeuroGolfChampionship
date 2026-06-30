#!/usr/bin/env python
"""Task 49 minimal ONNX rebuild (target cost <8704, current 8704).

Rule (VERIFIED exact on all 268 train+test+arc-gen examples):
The input grid (10-20 square-ish) holds several solid rectangles of distinct
colors.  Output = a solid h x w rectangle, placed at the TOP-LEFT, of the color
with the smallest cell count, where h x w is that color's bounding box.  Because
the minimum-count color is itself a solid rectangle in the input (verified), its
height = number of rows it occupies and width = number of columns it occupies.
No min-count ties occur across all examples.

Graph (opset 12, all small intermediates, bool output -> output tensor FREE):
  cnt    = ReduceSum(input, axes=[0,2,3])         (10,)    f32   per-color count
  cnt2   = Add(cnt, zeropen)                       (10,)    f32   penalize ch0
  czero  = Equal(cnt, 0)                            (10,)    bool  absent colors
  cnt3   = Where(czero, bigvec, cnt2)              (10,)    f32
  C      = ArgMin(cnt3, axis=0)                     scalar   int64 winning color
  Cu     = Cast(C -> uint8)
  rowp   = ReduceMax(input, axes=[3])             (1,10,30) f32   row presence
  colp   = ReduceMax(input, axes=[2])             (1,10,30) f32   col presence
  hall   = ReduceSum(rowp, axes=[2])              (1,10)   f32   height per color
  wall   = ReduceSum(colp, axes=[2])              (1,10)   f32   width per color
  h      = Gather(hall, C, axis=1)                 (1,)     f32
  w      = Gather(wall, C, axis=1)                 (1,)     f32
  rmask  = Less(arange30(30,1), h)                (30,1)   bool
  cmask  = Less(arange30(1,30), w)                (1,30)   bool
  rect   = And(rmask, cmask)                       (30,30)  bool
  M      = Where(rect, Cu, sent=255)              (30,30)  uint8
  Mr     = Reshape(M, (1,1,30,30))                (1,1,30,30) uint8
  output = Equal(Mr, rng=arange10(1,10,1,1))      (1,10,30,30) bool  FREE
Channel k fires iff M==k: inside the rect M==C so only channel C is on; outside
the rect M==255 (sentinel) so all channels are off (pad region all <=0).
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task049.onnx"
TASK = 49
BIG = 1e9


def build():
    init = [
        numpy_helper.from_array(
            np.array([BIG] + [0.0] * 9, np.float32), "zeropen"),
        numpy_helper.from_array(np.full(10, BIG, np.float32), "bigvec"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(30, 1), "ar_col"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 30), "ar_row"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(
            np.array([1, 1, 30, 30], np.int64), "newshape"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("Add", ["cnt", "zeropen"], ["cnt2"]),
        helper.make_node("Equal", ["cnt", "zero"], ["czero"]),
        helper.make_node("Where", ["czero", "bigvec", "cnt2"], ["cnt3"]),
        helper.make_node("ArgMin", ["cnt3"], ["C"], axis=0, keepdims=0),
        helper.make_node("Cast", ["C"], ["Cu"], to=TensorProto.UINT8),
        helper.make_node("ReduceMax", ["input"], ["rowp"],
                         axes=[3], keepdims=0),
        helper.make_node("ReduceMax", ["input"], ["colp"],
                         axes=[2], keepdims=0),
        helper.make_node("ReduceSum", ["rowp"], ["hall"],
                         axes=[2], keepdims=0),
        helper.make_node("ReduceSum", ["colp"], ["wall"],
                         axes=[2], keepdims=0),
        helper.make_node("Gather", ["hall", "C"], ["h"], axis=1),
        helper.make_node("Gather", ["wall", "C"], ["w"], axis=1),
        helper.make_node("Less", ["ar_col", "h"], ["rmask"]),
        helper.make_node("Less", ["ar_row", "w"], ["cmask"]),
        helper.make_node("And", ["rmask", "cmask"], ["rect"]),
        helper.make_node("Where", ["rect", "Cu", "sent"], ["M"]),
        helper.make_node("Reshape", ["M", "newshape"], ["Mr"]),
        helper.make_node("Equal", ["Mr", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t049_minrect",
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
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    verify()
