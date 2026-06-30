#!/usr/bin/env python3
"""Task 146 minimal rebuild: pick the non-(transpose)-symmetric 3x3 block.

Rule (verified 267/267 in numpy): input is a 9x3 grid = three stacked 3x3
blocks. Exactly two blocks equal their own transpose (diagonal symmetry);
the remaining (asymmetric) block is the output, copied unchanged to the
top-left 3x3 of the output grid.

Graph (opset 12): work on the one-hot input directly.
  S    = Slice(input, rows 0:9, cols 0:3)          (1,10,9,3) f32
  G    = Reshape(S, [10,3,3,3])                     (c,k,r,col) f32
  GT   = Transpose(G, perm=[0,1,3,2])               within-block transpose
  D    = Sub(G, GT); A = Abs(D)                     asymmetry contributions
  asym = ReduceSum(A, axes=[0,2,3], keepdims=1)     (1,3,1,1) per-block
  sel  = Clip(asym, 0, 1)                           1 for asym block, else 0
  P    = Mul(sel, G)                                zero out symmetric blocks
  out0 = ReduceSum(P, axes=[1], keepdims=0)         (10,3,3) selected block
  Pad  -> (10,30,30); Reshape -> (1,10,30,30)
  output = Greater(., 0)  (bool, FREE)
Nonzero asymmetry is always >=4 and symmetric blocks are exactly 0, so
Clip(.,0,1) is an exact 0/1 selector.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task146.onnx"
TASK = 146


def build():
    init = [
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([10, 9, 3], np.int64), "ends"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes23"),
        numpy_helper.from_array(np.array([3, 3, 3], np.int64), "bshape"),
        # pad channel front by 1 (color 0 never occurs) + spatial to 30x30
        numpy_helper.from_array(
            np.array([0, 1, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "zu8"),
        numpy_helper.from_array(np.array(3, np.int64), "three"),
        numpy_helper.from_array(np.array([0, 1, 2], np.int64), "r012"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "starts", "ends", "axes23"],
                         ["S"]),
        helper.make_node("Cast", ["S"], ["Sb"], to=TensorProto.UINT8),
        # integer color grid (1,9,3) then block view (3,3,3) = [k, r, col]
        helper.make_node("ArgMax", ["Sb"], ["idx"], axis=1, keepdims=0),
        helper.make_node("Cast", ["idx"], ["idu"], to=TensorProto.UINT8),
        helper.make_node("Reshape", ["idu", "bshape"], ["idR"]),
        helper.make_node("Transpose", ["idR"], ["idT"], perm=[0, 2, 1]),
        # equal cells under within-block transpose
        helper.make_node("Equal", ["idR", "idT"], ["eq"]),
        helper.make_node("Cast", ["eq"], ["equ"], to=TensorProto.UINT8),
        # sym[k] = 1 iff block k is transpose-symmetric (all cells equal)
        helper.make_node("ReduceMin", ["equ"], ["sym"],
                         axes=[1, 2], keepdims=0),
        # the single non-symmetric block is the one to output
        helper.make_node("ArgMin", ["sym"], ["K"], axis=0, keepdims=0),
        # rows of the selected block: [3K, 3K+1, 3K+2]
        helper.make_node("Mul", ["K", "three"], ["K3"]),
        helper.make_node("Add", ["K3", "r012"], ["rowidx"]),
        helper.make_node("Gather", ["Sb", "rowidx"], ["out4"], axis=2),
        helper.make_node("Pad", ["out4", "pads", "zu8"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t146_pick_asymmetric_block",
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
