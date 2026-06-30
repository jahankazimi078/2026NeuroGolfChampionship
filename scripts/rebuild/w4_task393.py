#!/usr/bin/env python3
"""Task 393 minimal rebuild: rank the 3 colors by pixel count.

Rule (verified 265/265 in numpy): the input contains exactly 3 distinct
nonzero colors. Output is a 3x1 column = those 3 colors sorted by pixel count
descending (no ties occur across all examples). counts range 3..14.

Graph (opset 12):
  cnt   = ReduceSum(input, axes=[0,2,3])            (10,)  f32
  cnt9  = Slice(cnt, 1:10)                          (9,)   f32   exclude color 0
  v,idx = TopK(cnt9, k=3)                           (3,)x2       top-3 counts desc + color-1
  col   = Add(idx, 1)                               (3,)   int64 -> actual color 1..9
  colf  = Cast(col -> int32) reshaped (3,1)
  M     = Equal(colf, arange10(1,10))              (3,10) bool  one-hot of color per row
  Mc    = Cast(M -> uint8) -> Transpose (10,3) -> Reshape (10,3,1)
  Mp    = Pad -> (10,30,30)
  out   = Unsqueeze batch -> (1,10,30,30) bool (FREE output)
Row r fires channel col[r]; only first 3 H-rows / W col 0 populated, rest 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task393.onnx"
TASK = 393


def build():
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([10], np.int64), "e10"),
        numpy_helper.from_array(np.array([3], np.int64), "k3"),
        numpy_helper.from_array(np.array([1], np.int64), "one"),
        numpy_helper.from_array(
            np.arange(1, 10, dtype=np.int64).reshape(1, 9), "rng"),
        numpy_helper.from_array(np.array([10, 3, 1], np.int64), "shp"),
        # Pad (10,3,1) -> (10,30,30): pad H by 27 bottom, W(dim2) by 29 right
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 27, 29], np.int64), "pads"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("Slice", ["cnt", "s1", "e10"], ["cnt9"]),
        helper.make_node("TopK", ["cnt9", "k3"], ["v", "idx"], axis=0),
        helper.make_node("Add", ["idx", "one"], ["col"]),          # (3,) color 1..9
        helper.make_node("Reshape", ["col", "shp_col"], ["colr"])
        if False else helper.make_node("Unsqueeze", ["col"], ["colr"], axes=[1]),  # (3,1)
        helper.make_node("Equal", ["colr", "rng"], ["M"]),          # (3,9) bool, channel = c+1
        helper.make_node("Cast", ["M"], ["Mu"], to=TensorProto.UINT8),
        helper.make_node("Transpose", ["Mu"], ["Mt"], perm=[1, 0]),  # (9,3)
        helper.make_node("Pad", ["Mt", "padsT", "zu8"], ["Mpc"]),    # placeholder, fixed below
    ]
    # We will instead do the channel mapping explicitly; rebuild nodes cleanly.
    return init, nodes


# --- clean rebuild ---

def build_clean():
    # idx from TopK is 0-based over colors 1..9 (after slicing off channel 0),
    # i.e. idx == (color - 1). Equal(idx, arange(9)) -> column j set iff color j+1.
    rng9 = np.arange(9, dtype=np.int64).reshape(9, 1)
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([10], np.int64), "e10"),
        numpy_helper.from_array(np.array([3], np.int64), "k3"),
        numpy_helper.from_array(rng9, "rng"),                 # (9,1)
        numpy_helper.from_array(np.zeros((), np.uint8), "zu8"),
        numpy_helper.from_array(np.array([1, 9, 3, 1], np.int64), "shp1931"),
        # Pad (1,9,3,1) -> (1,10,30,30): channel 1 before, H 27 after, W 29 after.
        numpy_helper.from_array(
            np.array([0, 1, 0, 0, 0, 0, 27, 29], np.int64), "pads4"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),               # (10,) f32
        helper.make_node("Slice", ["cnt", "s1", "e10"], ["cnt9"]),  # (9,) f32
        helper.make_node("TopK", ["cnt9", "k3"], ["v", "idx"], axis=0),  # (3,)
        helper.make_node("Unsqueeze", ["idx"], ["idxr"], axes=[0]),  # (1,3)
        helper.make_node("Equal", ["rng", "idxr"], ["M"]),          # (9,3) bool chan,rank
        helper.make_node("Cast", ["M"], ["Mu"], to=TensorProto.UINT8),
        helper.make_node("Reshape", ["Mu", "shp1931"], ["Mr"]),    # (1,9,3,1)
        helper.make_node("Pad", ["Mr", "pads4", "zu8"], ["output"]),  # (1,10,30,30) FREE
    ]
    return init, nodes


def main():
    init, nodes = build_clean()
    inp = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 10, 30, 30])
    out = helper.make_tensor_value_info(
        "output", TensorProto.UINT8, [1, 10, 30, 30])
    graph = helper.make_graph(nodes, "task393", [inp], [out], init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
