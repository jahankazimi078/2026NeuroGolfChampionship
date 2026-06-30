#!/usr/bin/env python3
"""Task 368 minimal rebuild: stamp the multicolor template onto each color-5 block.

Rule (verified 265/265 in numpy): every grid has exactly one solid-rectangle
"template" block (the connected nonzero, non-5 component) and 2-3 solid color-5
rectangles of the SAME dimensions, top-left aligned. Each color-5 rectangle is
overwritten by a copy of the template pattern (top-left aligned). Background
(color 0) and the template are unchanged. Grids are 10x10; we work on a 10x10 crop.

Graph (opset 12), fp16. Both correlation steps use DYNAMIC-weight Convs (ORT
supports a computed Conv weight), so no shift stacks are materialised.
  Step 1 (extract template colors): grouped Conv, weight = tcor tiled to
    (10,1,10,10), yields T[m,a,b] = sum_rc tcor[r-a,c-b]*X[m,r,c]  -> (1,10,4,4).
    T is a 0/1 one-hot: T[m,a,b]=1 iff the template cell at offset (a,b) is color m.
  Step 2 (stamp at every corner): Conv, weight = flip(T)[1:] -> (9,1,4,4), yields
    F[m,r,c] = sum_{a,b} corner[r-a,c-b]*T[m,a,b] = 1 iff stamped cell is color m.
ch0 (background) = input channel 0. Output assembled in fp16; the Pad output is the
FREE graph output and the harness thresholds it at >0.

  Xc    = Cast(Slice(input,0:10,0:10))              (1,10,10,10) f16
  nz    = Conv(Xc, wsum[1,10,1,1])                  count of nonzero colors
  nbr   = Conv(nz, wnbr[1,1,2,2], pad[1,1,0,0])     up+left neighbor
  corner= Relu(nz - nbr)                            block top-left
  X5    = Conv(Xc, w5[1,10,1,1])                     color-5 indicator
  tcor  = Relu(corner - X5)                          template corner
  Wt    = Expand(tcor,(10,1,10,10))
  T     = Conv(Xc, Wt, group=10, pad[0,0,3,3])       (1,10,4,4)
  K     = Reshape(flip(T)[ch1:10],(9,1,4,4))         flipped kernel, colors 1..9
  F19   = Conv(corner, K, pad[3,3,0,0])              (1,9,10,10) stamped colors
  G     = Concat(Xc[:,0:1], F19)                     (1,10,10,10)
  out   = Pad(G) -> f16, FREE output                 (1,10,30,30)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task368.onnx"
TASK = 368
S = 10
F16 = TensorProto.FLOAT16


def build():
    wsum = np.zeros((1, 10, 1, 1), np.float16)
    wsum[0, 1:, 0, 0] = 1.0
    wnbr = np.zeros((1, 1, 2, 2), np.float16)
    wnbr[0, 0, 0, 1] = 1.0
    wnbr[0, 0, 1, 0] = 1.0
    w5 = np.zeros((1, 10, 1, 1), np.float16)
    w5[0, 5, 0, 0] = 1.0

    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "s0"),
        numpy_helper.from_array(np.array([S, S], np.int64), "sS"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(wsum, "wsum"),
        numpy_helper.from_array(wnbr, "wnbr"),
        numpy_helper.from_array(w5, "w5"),
        numpy_helper.from_array(np.array([10, 1, S, S], np.int64), "sh_Wt"),
        numpy_helper.from_array(np.array([9, 1, 4, 4], np.int64), "sh_K"),
        # slice T (1,10,4,4) to channels 1..9 (axis1) and flip the 4x4 dims (2,3)
        numpy_helper.from_array(np.array([1, 3, 3], np.int64), "fs"),
        numpy_helper.from_array(np.array([10, -5, -5], np.int64), "fe"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "fax"),
        numpy_helper.from_array(np.array([1, -1, -1], np.int64), "fst"),
        numpy_helper.from_array(np.array([0], np.int64), "x0s"),
        numpy_helper.from_array(np.array([1], np.int64), "x0e"),
        numpy_helper.from_array(np.array([1], np.int64), "x0ax"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - S, 30 - S], np.int64), "padfull"),
    ]

    nodes = [
        helper.make_node("Slice", ["input", "s0", "sS", "ax23"], ["Xc32"]),
        helper.make_node("Cast", ["Xc32"], ["Xc"], to=F16),
        helper.make_node("Conv", ["Xc", "wsum"], ["nz"]),
        helper.make_node("Conv", ["nz", "wnbr"], ["nbr"], pads=[1, 1, 0, 0]),
        helper.make_node("Sub", ["nz", "nbr"], ["cdiff"]),
        helper.make_node("Relu", ["cdiff"], ["corner"]),
        helper.make_node("Conv", ["Xc", "w5"], ["X5"]),
        helper.make_node("Sub", ["corner", "X5"], ["tdiff"]),
        helper.make_node("Relu", ["tdiff"], ["tcor"]),
        helper.make_node("Expand", ["tcor", "sh_Wt"], ["Wt"]),
        helper.make_node("Conv", ["Xc", "Wt"], ["T"], group=10,
                         pads=[0, 0, 3, 3]),
        helper.make_node("Slice", ["T", "fs", "fe", "fax", "fst"], ["Tf"]),
        helper.make_node("Reshape", ["Tf", "sh_K"], ["K"]),
        helper.make_node("Conv", ["corner", "K"], ["F19"], pads=[3, 3, 0, 0]),
        helper.make_node("Slice", ["Xc", "x0s", "x0e", "x0ax"], ["Xc0"]),
        helper.make_node("Concat", ["Xc0", "F19"], ["G"], axis=1),
        helper.make_node("Pad", ["G", "padfull"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t368",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", F16, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model)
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
