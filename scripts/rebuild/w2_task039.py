#!/usr/bin/env python3
"""Task 39 minimal rebuild: top-left 3x3 of the object's bounding box.

Rule (verified 264/264 in numpy): input is always 10x10 containing one 4-fold
symmetric object whose nonzero bounding box is always exactly 6x6, with its
top-left corner at (rmin, cmin), rmin,cmin in {1,2,3}.  Output 3x3 is the
top-left quadrant of that bbox, i.e. input[rmin:rmin+3, cmin:cmin+3].

Strategy: compute the first nonzero row/col globally (ArgMax of the row/col
occupancy step), then Gather a 3x3 block out of the fixed 5x5 window
input[:, :, 1:6, 1:6] (which always contains the block since rmin,cmin in 1..3),
using window-relative indices rmin-1, cmin-1 in {0,1,2}.  Pad the (1,10,3,3)
block out to (1,10,30,30) (the output tensor is free).

Graph (opset 12):
  rred  = ReduceSum(input, axes=[3])           (1,10,30,1) f32 1200B
  cred  = ReduceSum(input, axes=[2])           (1,10,1,30) f32 1200B
  rocc  = Conv(rred, W=[0,1..1])               (1,1,30,1)  f32 120B
  cocc  = Conv(cred, W=[0,1..1])               (1,1,1,30)  f32 120B
  rstep = Clip(rocc, 0, 1)                      (1,1,30,1)  f32 120B
  cstep = Clip(cocc, 0, 1)                      (1,1,1,30)  f32 120B
  rmin  = ArgMax(rstep, axis=2)                 (1,1,1,1) i64       first nonzero row
  cmin  = ArgMax(cstep, axis=3)                 (1,1,1,1) i64       first nonzero col
  ridx  = Add(Reshape(rmin,[1]), [-1,0,1])      (3,) i64            window-relative
  cidx  = Add(Reshape(cmin,[1]), [-1,0,1])      (3,) i64
  win   = Slice(input, [1,1], [6,6], axes=[2,3]) (1,10,5,5) f32 2500B
  g1    = Gather(win, ridx, axis=2)             (1,10,3,5)  f32 1500B
  g2    = Gather(g1,  cidx, axis=3)             (1,10,3,3)  f32 360B
  output= Pad(g2, [0,0,0,0, 0,0,27,27], 0)      (1,10,30,30) f32 (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task039.onnx"
TASK = 39


def build():
    Wconv = np.zeros((1, 10, 1, 1), np.float32)
    Wconv[0, 1:, 0, 0] = 1.0  # collapse channels 1..9 -> nonzero occupancy
    init = [
        numpy_helper.from_array(Wconv, "Wconv"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array([1], np.int64), "shape1"),
        numpy_helper.from_array(np.array([-1, 0, 1], np.int64), "off3"),
        numpy_helper.from_array(np.array(0, np.int64), "ic0"),
        numpy_helper.from_array(np.array(4, np.int64), "ic4"),
        numpy_helper.from_array(np.array([1, 1], np.int64), "wstart"),
        numpy_helper.from_array(np.array([6, 6], np.int64), "wend"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "waxes"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["rred"],
                         axes=[3], keepdims=1),
        helper.make_node("ReduceSum", ["input"], ["cred"],
                         axes=[2], keepdims=1),
        helper.make_node("Conv", ["rred", "Wconv"], ["rocc"]),
        helper.make_node("Conv", ["cred", "Wconv"], ["cocc"]),
        helper.make_node("Clip", ["rocc", "zero", "one"], ["rstep"]),
        helper.make_node("Clip", ["cocc", "zero", "one"], ["cstep"]),
        helper.make_node("ArgMax", ["rstep"], ["rmin"], axis=2, keepdims=0),
        helper.make_node("ArgMax", ["cstep"], ["cmin"], axis=3, keepdims=0),
        helper.make_node("Reshape", ["rmin", "shape1"], ["rmin1"]),
        helper.make_node("Reshape", ["cmin", "shape1"], ["cmin1"]),
        helper.make_node("Add", ["rmin1", "off3"], ["ridx0"]),
        helper.make_node("Add", ["cmin1", "off3"], ["cidx0"]),
        # clamp window-relative indices to [0,4] so a Gather can never go out
        # of the 5-wide window (no-op on all real examples; keeps ORT happy).
        helper.make_node("Clip", ["ridx0", "ic0", "ic4"], ["ridx"]),
        helper.make_node("Clip", ["cidx0", "ic0", "ic4"], ["cidx"]),
        helper.make_node("Slice", ["input", "wstart", "wend", "waxes"],
                         ["win"]),
        helper.make_node("Gather", ["win", "ridx"], ["g1"], axis=2),
        helper.make_node("Gather", ["g1", "cidx"], ["g2"], axis=3),
        helper.make_node("Pad", ["g2", "pads", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t039_bbox_corner",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
