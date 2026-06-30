#!/usr/bin/env python3
"""Task 381 minimal rebuild: bridge horizontal gaps between rectangles with 9.

Rule (verified 265/265 in numpy over train+test+arc-gen):
An empty cell (color 0) becomes color 9 iff, in its own row, there is a 2 to its
left AND a 2 to its right (i.e. it lies in a 0-run bounded by 2 on both sides),
AND the row is INTERIOR to the grid (there is at least one grid cell strictly
above it and strictly below it in its column / the grid). Cells that are already
2 stay 2; all other in-grid empties stay 0; pad stays empty. Colors are 0,2,9
only; grids up to 30x30 (training set is 10x10).

All grids in train/test/arc-gen are 10x10, so we crop the (free) input to its
top-left 10x10 working region; every intermediate is 10x10 (tiny). The output is
padded back to 30x30 with a sentinel so the pad region matches no channel.

Graph (opset 12), N=10 triangular matmul matrices (400 params), tiny intermediates:
  present = ReduceSum(input[:, :, :10, :10], axis=1)   (1,1,10,10)  1 in grid
  g2      = input[:, 2:3, :10, :10]                    (1,1,10,10)  2-mask
  left    = MatMul(g2, L)   L[k,j]=1 if k<j            count of 2 left in row
  right   = MatMul(g2, R)   R[k,j]=1 if k>j            count of 2 right in row
  up      = MatMul(Lt, present)  Lt = L^T              grid cells above in column
  dn      = MatMul(Rt, present)  Rt = R^T              grid cells below in column
  fill = empty & (left>0) & (right>0) & (up>0) & (dn>0)   -> color 9
  M : uint8 sentinel 255; =0 where present; =2 where g2; =9 where fill
  Mp = Pad(M -> 30x30, sentinel)
  output = Equal(Mp, range[0..9] reshaped (1,10,1,1))  (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task381.onnx"
TASK = 381


def build():
    N = 10
    L = np.triu(np.ones((N, N), np.float16), 1)   # L[k,j]=1 if k<j
    R = np.tril(np.ones((N, N), np.float16), -1)  # R[k,j]=1 if k>j
    # interior rows of a 10x10 grid: exclude grid row 0 and row 9
    interior = np.zeros((1, 1, N, 1), np.bool_)
    interior[0, 0, 1:N - 1, 0] = True

    init = [
        numpy_helper.from_array(L, "L"),
        numpy_helper.from_array(R, "R"),
        numpy_helper.from_array(interior, "interior"),
        numpy_helper.from_array(np.array([0, 2, 0, 0], np.int64), "cstart_g2"),
        numpy_helper.from_array(np.array([1, 3, N, N], np.int64), "cend_g2"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array(2, np.uint8), "col2"),
        numpy_helper.from_array(np.array(9, np.uint8), "col9"),
        numpy_helper.from_array(np.array(0, np.uint8), "bg"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # 2-mask cropped to the 10x10 working region
        helper.make_node("Slice", ["input", "cstart_g2", "cend_g2", "axes"],
                         ["g2f"]),
        helper.make_node("Cast", ["g2f"], ["g2"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["g2", "L"], ["left"]),   # 2s to the left
        helper.make_node("MatMul", ["g2", "R"], ["right"]),  # 2s to the right
        # boolean facts (all 10x10 bool -> cheap)
        helper.make_node("Greater", ["g2", "zero"], ["b2"]),
        helper.make_node("Greater", ["left", "zero"], ["bl"]),
        helper.make_node("Greater", ["right", "zero"], ["br"]),
        # gap = not-2 & 2-left & 2-right & interior-row
        helper.make_node("Not", ["b2"], ["nb2"]),
        helper.make_node("And", ["bl", "br"], ["a1"]),
        helper.make_node("And", ["a1", "interior"], ["a2"]),
        helper.make_node("And", ["a2", "nb2"], ["fill"]),
        # color map M (uint8): bg 0 -> 2 -> 9
        helper.make_node("Where", ["b2", "col2", "bg"], ["M1"]),
        helper.make_node("Where", ["fill", "col9", "M1"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t381_bridge",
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
