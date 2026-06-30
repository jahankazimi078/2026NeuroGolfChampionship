#!/usr/bin/env python3
"""Task 195 minimal rebuild: self-fractal of a 3x3 pattern.

Rule (verified 265/265 in numpy): the input is a 9x9 marked region made of a
3x3 binary pattern P tiled with solid 3x3 blocks (P (x) ones(3,3)), color 5,
placed at a variable top-left offset (r0,c0) inside the 30x30 canvas. The
output (always 9x9) is the self-Kronecker fractal P (x) P, drawn in color 5:
output[3i+a, 3j+b] = 5 if P[i,j] and P[a,b] else 0.

P is recovered position-invariantly by sampling the block top-left corners:
  M       = (input == color 5) mask, (30,30)
  r0      = first row that contains any 5; c0 = first such col
  P[i,j]  = M[r0+3i, c0+3j]      (block top-left corner)
Then output = P (x) P via broadcast-Mul of P reshaped (3,1,3,1) and (1,3,1,3).

Graph (opset 12): channel-5 slice -> row/col "has" masks -> argmin offset via
(idx + BIG*(1-has)) ReduceMin -> dynamic strided Slice for P -> Mul fractal ->
*5 -> Pad to 30x30 with sentinel -> Equal against [0..9] one-hot range.
Output is bool (free). All intermediates bool/uint8/int64 small.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task195.onnx"
TASK = 195
BIG = 1000


def build():
    init = [
        # channel 5 slice
        numpy_helper.from_array(np.array([5], np.int64), "c5"),
        numpy_helper.from_array(np.array([6], np.int64), "c6"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        # index vector for 30 (int32 to halve memory of index math)
        numpy_helper.from_array(np.arange(30, dtype=np.int32), "idx30"),
        numpy_helper.from_array(np.full(30, BIG, np.int32), "bigv"),
        numpy_helper.from_array(np.array([0, 3, 6], np.int32), "off036"),
        # reshape targets
        numpy_helper.from_array(np.array([3, 1, 3, 1], np.int64), "sh_a"),
        numpy_helper.from_array(np.array([1, 3, 1, 3], np.int64), "sh_b"),
        numpy_helper.from_array(np.array([1, 1, 9, 9], np.int64), "sh_99"),
        numpy_helper.from_array(np.array(5, np.uint8), "five"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        # pad 4D bool output: begins all 0, ends pad H,W by 21 -> 30x30
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "pads"),
        numpy_helper.from_array(np.array(200, np.uint8), "sent"),
        # one-hot color range
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # M = input channel 5 -> (1,1,30,30) float
        helper.make_node("Slice", ["input", "c5", "c6", "ax1"], ["m5"]),
        # row/col has-mask from float m5: rows axes [0,1,3], cols [0,1,2]
        helper.make_node("ReduceMax", ["m5"], ["rowmax"], axes=[0, 1, 3],
                         keepdims=0),                                  # (30,) f32
        helper.make_node("ReduceMax", ["m5"], ["colmax"], axes=[0, 1, 2],
                         keepdims=0),                                  # (30,) f32
        helper.make_node("Cast", ["rowmax"], ["rowhas"],
                         to=TensorProto.BOOL),
        helper.make_node("Cast", ["colmax"], ["colhas"],
                         to=TensorProto.BOOL),
        # first index that has mask = ReduceMin( has ? idx : BIG )
        helper.make_node("Where", ["rowhas", "idx30", "bigv"], ["rsc"]),
        helper.make_node("ReduceMin", ["rsc"], ["r0"], keepdims=0),   # scalar
        helper.make_node("Where", ["colhas", "idx30", "bigv"], ["csc"]),
        helper.make_node("ReduceMin", ["csc"], ["c0"], keepdims=0),
        # row/col index vectors [r0, r0+3, r0+6] (static shape (3,)) -> Gather
        helper.make_node("Add", ["off036", "r0"], ["ridx"]),  # (3,)
        helper.make_node("Add", ["off036", "c0"], ["cidx"]),  # (3,)
        helper.make_node("Gather", ["m5", "ridx"], ["Mrows"], axis=2),  # (1,1,3,30) f32
        helper.make_node("Gather", ["Mrows", "cidx"], ["Pf"], axis=3),  # (1,1,3,3) f32
        helper.make_node("Cast", ["Pf"], ["P"], to=TensorProto.BOOL),  # (1,1,3,3)
        # fractal P (x) P via broadcast And (bool)
        helper.make_node("Reshape", ["P", "sh_a"], ["Pa"]),   # (3,1,3,1) bool
        helper.make_node("Reshape", ["P", "sh_b"], ["Pb"]),   # (1,3,1,3) bool
        helper.make_node("And", ["Pa", "Pb"], ["K"]),         # (3,3,3,3) bool
        helper.make_node("Reshape", ["K", "sh_99"], ["K9"]),  # (1,1,9,9) bool
        # color: 5 where filled, sentinel 200 else (uint8) on the 9x9 grid;
        # pad to 30x30 with sentinel so pad region matches no channel.
        helper.make_node("Where", ["K9", "five", "zero"], ["G9"]),  # (1,1,9,9)
        helper.make_node("Pad", ["G9", "pads", "sent"], ["G4"]),    # (1,1,30,30)
        helper.make_node("Equal", ["G4", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t195_fractal",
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
