#!/usr/bin/env python3
"""Task 141 minimal rebuild: draw both diagonals through a single colored cell.

Rule (verified 265/265 in numpy): the input grid (square, 5x5..21x21) has exactly
one nonzero cell of color k at (r,c). The output paints color k on every in-grid
cell (Y,X) with |Y-r| == |X-c| (the full X / both diagonals through the source);
all other cells stay background (0). Pad region (outside the grid) stays <=0.

Graph (opset 12). Minimize fp32 (1,1,30,30)/(1,10,30,30) intermediates.

  nonbg  = Conv(input, W_sel)          (1,1,30,30) f32  1 at source, 0 else
                                        (W_sel zeros channel 0 = background)
  rowsum = ReduceSum(nonbg, axis=3)    (1,1,30,1)  f32
  colsum = ReduceSum(nonbg, axis=2)    (1,1,1,30)  f32
  r0     = ReduceSum(rowsum*rangeH)    (1,1,1,1)   f32  source row
  c0     = ReduceSum(colsum*rangeW)    (1,1,1,1)   f32  source col
  dr     = rangeH - r0                 (1,1,30,1)  f32
  dc     = rangeW - c0                 (1,1,1,30)  f32
  adr    = Abs(dr); adc = Abs(dc)
  diag   = Equal(adr, adc)             (1,1,30,30) bool |Y-r|==|X-c|
  present= ReduceSum(input, axis=1)>0  (1,1,30,30) bool 1 inside grid, 0 pad
  cond   = And(diag, present)          (1,1,30,30) bool
  chan   = ReduceSum(nonbg... )        per-channel source selector (1,10,1,1)
  output = And(cond, chansel)          (1,10,30,30) bool  (FREE output tensor)

The color channel is selected by `chansel` = which channel held the (nonbg) source.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task141.onnx"
TASK = 141


def build():
    # Conv weights collapse channels (excluding bg ch0) AND one spatial axis,
    # yielding the source row / col presence profile directly (tiny tensors).
    w_row = np.zeros((1, 10, 1, 30), np.float32)   # sum over width
    w_row[0, 1:, 0, :] = 1.0
    w_col = np.zeros((1, 10, 30, 1), np.float32)   # sum over height
    w_col[0, 1:, :, 0] = 1.0
    init = [
        numpy_helper.from_array(w_row, "W_row"),
        numpy_helper.from_array(w_col, "W_col"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1), "rangeH"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30), "rangeW"),
        # palette weights color channels by their index (ch0 -> 0)
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "palettef"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "palette"),
        numpy_helper.from_array(np.array(0, np.uint8), "zerou"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
    ]
    nodes = [
        # source row/col presence profile (excludes background channel 0)
        helper.make_node("Conv", ["input", "W_row"], ["srow"],
                         kernel_shape=[1, 30]),             # (1,1,30,1)
        helper.make_node("Conv", ["input", "W_col"], ["scol"],
                         kernel_shape=[30, 1]),             # (1,1,1,30)
        # centroid = source position
        helper.make_node("Mul", ["srow", "rangeH"], ["rw"]),
        helper.make_node("Mul", ["scol", "rangeW"], ["cw"]),
        helper.make_node("ReduceSum", ["rw"], ["r0"], axes=[2], keepdims=1),
        helper.make_node("ReduceSum", ["cw"], ["c0"], axes=[3], keepdims=1),
        helper.make_node("Sub", ["rangeH", "r0"], ["dr"]),
        helper.make_node("Sub", ["rangeW", "c0"], ["dc"]),
        helper.make_node("Abs", ["dr"], ["adr"]),
        helper.make_node("Abs", ["dc"], ["adc"]),
        helper.make_node("Equal", ["adr", "adc"], ["diag"]),
        # grid size N (square): per-row cell count = N for in-grid rows, 0 else.
        helper.make_node("ReduceSum", ["input"], ["rowcnt"], axes=[1, 3],
                         keepdims=1),                       # (1,1,30,1)
        helper.make_node("ReduceMax", ["rowcnt"], ["N"], axes=[2], keepdims=1),
        # present[Y,X] = (Y < N) & (X < N)
        helper.make_node("Less", ["rangeH", "N"], ["rin"]),
        helper.make_node("Less", ["rangeW", "N"], ["cin"]),
        helper.make_node("And", ["rin", "cin"], ["present"]),
        # source color scalar k = sum_c c * (channel-c presence). ch0 term is 0*.
        helper.make_node("ReduceSum", ["input"], ["chsum"], axes=[2, 3],
                         keepdims=1),                       # (1,10,1,1)
        helper.make_node("Mul", ["chsum", "palettef"], ["wcol"]),
        helper.make_node("ReduceSum", ["wcol"], ["kvalf"], axes=[1], keepdims=1),
        helper.make_node("Cast", ["kvalf"], ["kval"], to=TensorProto.UINT8),
        # color map M: diag->k (anywhere), then pad->255 (cuts off-grid diag).
        helper.make_node("Where", ["diag", "kval", "zerou"], ["m1"]),
        helper.make_node("Where", ["present", "m1", "sent"], ["M"]),
        # channel c fires iff M==c ; pad (255) matches nothing -> empty
        helper.make_node("Equal", ["M", "palette"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t141_diag",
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
