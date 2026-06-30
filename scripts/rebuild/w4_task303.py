#!/usr/bin/env python3
"""Task 303 minimal rebuild: paint all-background rows/cols with color 2.

Rule (verified 265/265 on train+test+arc-gen): in the input grid, any row that
consists entirely of color 0 (within the grid, ignoring padding) is overwritten
with color 2; likewise any column that is entirely color 0 is overwritten with 2;
all other cells keep their input color.  Intersections trivially become 2 too.

One-hot reformulation with per-channel weight wv = [+1, -30, -30, ... -30]
(color 0 -> +1, any nonzero color -> -30):
  rowval(r) = sum over (channel, width) of input*wv   (1x10x1x30 Conv, no pad)
            > 0  iff row r has >=1 bg cell and 0 nonbg cells (one nonbg = -30
            outweighs <=29 possible +1 bg in a 30-wide row).
  colval(c) = sum over (channel, height) of input*wv  (1x10x30x1 Conv)
  rowpres(r)= ReduceSum(input, axes=[1,3])  -> count of in-grid cells in row r
  colpres(c)= ReduceSum(input, axes=[1,2])
  present(r,c) = rowpres>0 AND colpres>0   (grid is rectangular: real iff r<h,c<w)
  line(r,c)    = (rowval>0 OR colval>0) AND present
  output       = Where(line, e2, input)    -- e2 = one-hot channel-2 (1,10,1,1)
Line cells get the channel-2 one-hot (color 2); all others keep the already
one-hot 0/1 input.  Output tensor is FREE in scoring.

Intermediates: rc/present/line (1,1,30,30) bool = 900 B each (~2700), rowval/
colval/rowpres/colpres tiny -> mem small; params: Wrow 300 + Wcol 300 + e2 10
+ zero 1 = 611.  Cost ~3300, far below current 14715.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task303.onnx"
TASK = 303


def build():
    wv = np.full(10, -30.0, np.float32)
    wv[0] = 1.0
    Wrow = np.broadcast_to(wv.reshape(1, 10, 1, 1), (1, 10, 1, 30)).copy()
    Wcol = np.broadcast_to(wv.reshape(1, 10, 1, 1), (1, 10, 30, 1)).copy()
    e2 = np.zeros((1, 10, 1, 1), np.float32)
    e2[0, 2, 0, 0] = 1.0

    init = [
        numpy_helper.from_array(Wrow.astype(np.float32), "Wrow"),
        numpy_helper.from_array(Wcol.astype(np.float32), "Wcol"),
        numpy_helper.from_array(e2, "e2"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "Wrow"], ["rowval"]),
        helper.make_node("Conv", ["input", "Wcol"], ["colval"]),
        helper.make_node("ReduceSum", ["input"], ["rowpres"],
                         axes=[1, 3], keepdims=1),
        helper.make_node("ReduceSum", ["input"], ["colpres"],
                         axes=[1, 2], keepdims=1),
        helper.make_node("Greater", ["rowval", "zero"], ["row_zero"]),
        helper.make_node("Greater", ["colval", "zero"], ["col_zero"]),
        helper.make_node("Greater", ["rowpres", "zero"], ["row_p"]),
        helper.make_node("Greater", ["colpres", "zero"], ["col_p"]),
        helper.make_node("Or", ["row_zero", "col_zero"], ["rc"]),
        helper.make_node("And", ["row_p", "col_p"], ["present"]),
        helper.make_node("And", ["rc", "present"], ["line"]),
        helper.make_node("Where", ["line", "e2", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t303_zero_lines",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
