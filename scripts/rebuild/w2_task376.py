#!/usr/bin/env python3
"""Task 376 minimal rebuild: zigzag reflect-tile rows downward.

Rule (verified 39/39 in numpy): input is H x 17 (H in 3..6); output is
(4H-3) x 17 where output row r = input row tri(r), with
  p   = 2H-2
  tri = (H-1) - |(r mod p) - (H-1)|        (triangular reflection, period p)
rows r >= 4H-3 are outside the output grid (all zero).

Graph (opset 12). Build a (30,30) row-selection matrix S with
S[r,k]=1 iff k==tri(r) and r<4H-3, then output = MatMul(S, input) on the
height axis. Width pad/in-grid handled automatically (pad cols are all-zero
in the one-hot input, so the matmul leaves them zero).

  rowmax = ReduceMax(input, axes=[1,3])    (1,30)  presence per row
  H      = ReduceSum(rowmax)               ()      scalar f32
  r      = const arange(30) as (30,1) f32
  k      = const arange(30) as (1,30) f32
  p      = 2H-2 ; m1 = H-1
  rmod   = r - p*Floor(r/p)                (30,1)
  tri    = m1 - Abs(rmod - m1)             (30,1)
  oh     = 4H-3
  trig   = Where(Less(r, oh), tri, -1)     (30,1)  gate outside rows to -1
  S      = Equal(trig, k)                  (30,30) bool
  Sf     = Cast(S -> fp16)                 (30,30)
  out    = MatMul(Sf, input)               (1,10,30,30)  (output FREE, thresh>0)

Only the (30,30) bool S (900 B) + fp16 cast (1800 B) and the (30,1)/(1,30)
helper tensors are counted; params are the two tiny aranges + scalar consts.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task376.onnx"
TASK = 376


def build():
    init = [
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(30, 1), "r"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 30), "k"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.array(3.0, np.float32), "three"),
        numpy_helper.from_array(np.array(4.0, np.float32), "four"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(-1.0, np.float32), "neg1"),
    ]
    nodes = [
        # presence indicator per row, then H = number of in-grid rows
        helper.make_node("ReduceMax", ["input"], ["rowmax"],
                         axes=[1, 3], keepdims=0),          # (1,30)
        helper.make_node("ReduceSum", ["rowmax"], ["H"], keepdims=0),  # ()
        # m1 = H-1, p = 2H-2, oh = 4H-3
        helper.make_node("Sub", ["H", "one"], ["m1"]),
        helper.make_node("Mul", ["two", "m1"], ["p"]),
        helper.make_node("Mul", ["four", "H"], ["fourH"]),
        helper.make_node("Sub", ["fourH", "three"], ["oh"]),
        # rmod = r - p*floor(r/p)
        helper.make_node("Div", ["r", "p"], ["rdivp"]),
        helper.make_node("Floor", ["rdivp"], ["rfl"]),
        helper.make_node("Mul", ["rfl", "p"], ["pq"]),
        helper.make_node("Sub", ["r", "pq"], ["rmod"]),
        # tri = m1 - |rmod - m1|
        helper.make_node("Sub", ["rmod", "m1"], ["d"]),
        helper.make_node("Abs", ["d"], ["ad"]),
        helper.make_node("Sub", ["m1", "ad"], ["tri"]),     # (30,1)
        # gate rows outside output grid to -1
        helper.make_node("Less", ["r", "oh"], ["ingrid"]),  # (30,1) bool
        helper.make_node("Where", ["ingrid", "tri", "neg1"], ["trig"]),
        # selection matrix S[r,k] = (k == tri(r))
        helper.make_node("Equal", ["trig", "k"], ["S"]),    # (30,30) bool
        helper.make_node("Cast", ["S"], ["Sf"], to=TensorProto.FLOAT),
        # MatMul S(30,30) directly against the FREE fp32 graph input
        helper.make_node("MatMul", ["Sf", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t376_zigzag_reflect",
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
