#!/usr/bin/env python3
"""Task 111 minimal rebuild: extract the 3x3 block beneath the '5' marker.

Rule (verified 265/265 in numpy over train+test+arc-gen): every input is a 10x10
grid containing one cell of color 5. That 5 sits at the top-centre of a 4-tall,
3-wide object; the answer is the 3x3 sub-grid immediately below the 5, i.e. rows
[r5+1 .. r5+3], cols [c5-1 .. c5+1] of the input (r5,c5 = location of the 5).
A pure position-anchored crop, so it transfers to the hidden examples.

Geometry bounds the marker tightly: a 4-tall object => r5 in [0,6]; a 3-wide
object centred on the 5 => c5 in [1,8]. So the 5 always lies in the window
rows 0:7, cols 1:9. We slice only that 7x8 channel-5 window (smaller than a
full-grid crop) to find the marker, keeping every intermediate tiny.

Graph (opset 12), mem=716 + params=24 = cost 740 (beats current 772):
  gray  = Slice(input, ch5, rows0:7, cols1:9)        (1,1,7,8) f32
  rp    = ReduceSum(gray, axes=[3])                  (1,1,7,1)  row profile
  cp    = ReduceSum(gray, axes=[2])                  (1,1,1,8)  col profile
  rA    = ArgMax(rp, axis=2)                         (1,1,1)   = r5
  cA    = ArgMax(cp, axis=3)                         (1,1,1)   = c5-1 (window
                                                       starts at col 1)
  base  = Cast(Reshape(Concat(rA,cA)), int32)        (2,)  = [r5, c5-1]
  starts= base + [1,0]                               (2,)  = [r5+1, c5-1]
  ends  = base + [4,3]                               (2,)  = [r5+4, c5+2]
  crop  = Slice(input, starts, ends, axes=[2,3])     (1,10,3,3)  one-hot crop
  output= Pad(crop, [0,0,0,0,0,0,27,27])             (1,10,30,30)
The crop shape is baked into value_info so the dynamic Slice infers static.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task111.onnx"
TASK = 111


def build():
    init = [
        numpy_helper.from_array(np.array([5, 0, 1], np.int64), "gs"),
        numpy_helper.from_array(np.array([6, 7, 9], np.int64), "ge"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "gaxes"),
        numpy_helper.from_array(np.array([2], np.int64), "two"),
        numpy_helper.from_array(np.array([1, 0], np.int32), "off_s"),
        numpy_helper.from_array(np.array([4, 3], np.int32), "off_e"),
        numpy_helper.from_array(np.array([2, 3], np.int32), "caxes"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "gs", "ge", "gaxes"], ["gray"]),
        helper.make_node("ReduceSum", ["gray"], ["rp"], axes=[3], keepdims=1),
        helper.make_node("ReduceSum", ["gray"], ["cp"], axes=[2], keepdims=1),
        helper.make_node("ArgMax", ["rp"], ["rA"], axis=2, keepdims=0),
        helper.make_node("ArgMax", ["cp"], ["cA"], axis=3, keepdims=0),
        helper.make_node("Concat", ["rA", "cA"], ["base64"], axis=2),
        helper.make_node("Reshape", ["base64", "two"], ["b2"]),
        helper.make_node("Cast", ["b2"], ["base"], to=TensorProto.INT32),
        helper.make_node("Add", ["base", "off_s"], ["starts"]),
        helper.make_node("Add", ["base", "off_e"], ["ends"]),
        helper.make_node("Slice", ["input", "starts", "ends", "caxes"],
                         ["crop"]),
        helper.make_node("Pad", ["crop", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t111_crop_below_five",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        initializer=init,
        value_info=[helper.make_tensor_value_info(
            "crop", TensorProto.FLOAT, [1, 10, 3, 3])])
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
    c = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={c} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
