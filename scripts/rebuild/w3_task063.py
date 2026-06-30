#!/usr/bin/env python
"""task063 minimal ONNX rebuild.

Rule (VERIFIED 266/266 in numpy on train+test+arc-gen):
  Walled NxN grid (N in {10,12,14}; colors {0,2,3,8}, 3 only in output).
  The grid is bounded by a fully-nonzero wall ring (index 0 and N-1 on each
  side).  The INTERIOR = rows/cols 1..N-2.  An interior row whose interior
  cells are ALL color 0 (a "clear row") gets those 0-cells painted 3; likewise
  a clear interior column.  Equivalently:
      paint[r,c] = interior[r,c] AND (rowClear[r] OR colClear[c]).

Implementation on the padded frame (one-hot input, padding all-zero):
  All work is cropped to the 14x14 top-left block (>= max N), padded back at
  the end.  nz = sum of channels 1..9 (a 1x1 Conv) = nonzero-color indicator.
  rowEx/colEx (ReduceMax) = solid run 0..N-1 of existing grid rows/cols; a
  3-wide all-ones erosion (Conv ones, >2.5) shrinks them to rowInt/colInt =
  run 1..N-2.  Clear masks use matrix-vector reductions that never build an
  extra 14x14 plane:  rowSum = nz @ colInt  (per-row interior-nonzero count),
  colSum = rowInt @ nz.  rowClear = rowSum < 0.5 ; colClear = colSum < 0.5.
  present[r,c] = rowEx[r] AND colEx[c]; interior = rowInt (x) colInt.
  Output (bool, FREE):
    ch0 = present AND nz==0 AND NOT paint ; ch2 = ch2_in ; ch3 = paint ;
    ch8 = ch8_in ; all other channels = False.  Pad to 30x30 (value 0 = False)
    keeps every padding channel False, matching the harness pad semantics.

opset 12, ir_version 8.
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task063.onnx"
TASK = 63
M = 14  # crop size (>= max grid N = 14)


def build():
    init = [
        # crop channels {2,8} (step 6) and spatial 0..13
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "c_st"),
        numpy_helper.from_array(np.array([9, M, M], np.int64), "c_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "c_ax"),
        numpy_helper.from_array(np.array([6, 1, 1], np.int64), "c_sp"),
        numpy_helper.from_array(np.ones((1, 1, 3, 1), np.float32), "k_row"),
        numpy_helper.from_array(np.ones((1, 1, 1, 3), np.float32), "k_col"),
        numpy_helper.from_array(np.array(2.5, np.float32), "thr25"),
        numpy_helper.from_array(np.array(0.5, np.float32), "thr05"),
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([1, 1, M, 1], np.int64), "sh_col"),
        numpy_helper.from_array(np.array([1, 1, 1, M], np.int64), "sh_row"),
        # pad (1,10,14,14)->(1,10,30,30): only high side of H,W
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - M, 30 - M], np.int64), "pads"),
    ]
    nodes = [
        # crop channels {2,8} and spatial 14x14; nz = ch2 + ch8
        # (input colors are exactly {0,2,8}, so nonzero == ch2 OR ch8)
        helper.make_node("Slice", ["input", "c_st", "c_en", "c_ax", "c_sp"],
                         ["crop"]),                                  # (1,2,14,14)
        helper.make_node("ReduceSum", ["crop", "i1"], ["nz"], keepdims=1),  # (1,1,14,14)
        # bool crop for the kept output channels (ch2 -> o2, ch8 -> o8)
        helper.make_node("Greater", ["crop", "thr05"], ["cropB"]),  # (1,2,14,14) bool
        helper.make_node("Slice", ["cropB", "i0", "i1", "i1"], ["o2"]),     # (1,1,14,14)
        helper.make_node("Slice", ["cropB", "i1", "ax2", "i1"], ["o8"]),    # (1,1,14,14)

        # row/col existence (solid run 0..N-1)
        helper.make_node("ReduceMax", ["nz"], ["rowEx"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["nz"], ["colEx"], axes=[2], keepdims=1),
        # erode by 1 (3-window all-ones) -> interior runs
        helper.make_node("Conv", ["rowEx", "k_row"], ["rowC"],
                         pads=[1, 0, 1, 0], kernel_shape=[3, 1]),
        helper.make_node("Conv", ["colEx", "k_col"], ["colC"],
                         pads=[0, 1, 0, 1], kernel_shape=[1, 3]),
        helper.make_node("Greater", ["rowC", "thr25"], ["rowIntB"]),  # (1,1,14,1)
        helper.make_node("Greater", ["colC", "thr25"], ["colIntB"]),  # (1,1,1,14)
        helper.make_node("Cast", ["rowIntB"], ["rowInt"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["colIntB"], ["colInt"], to=TensorProto.FLOAT),

        # clear masks via matrix-vector reductions (no 14x14 product plane)
        # rowSum[r] = sum_c nz[r,c]*colInt[c]  = nz (.) colInt-as-column
        helper.make_node("Reshape", ["colInt", "sh_col"], ["colIntC"]),  # (1,1,14,1)
        helper.make_node("MatMul", ["nz", "colIntC"], ["rowSum"]),        # (1,1,14,1)
        helper.make_node("Reshape", ["rowInt", "sh_row"], ["rowIntR"]),   # (1,1,1,14)
        helper.make_node("MatMul", ["rowIntR", "nz"], ["colSum"]),        # (1,1,1,14)
        helper.make_node("Less", ["rowSum", "thr05"], ["rowClear"]),  # (1,1,14,1)
        helper.make_node("Less", ["colSum", "thr05"], ["colClear"]),  # (1,1,1,14)

        # interior / present / rcOr / paint  (all bool 14x14)
        helper.make_node("And", ["rowIntB", "colIntB"], ["interiorB"]),
        helper.make_node("Greater", ["rowEx", "thr05"], ["rowExB"]),
        helper.make_node("Greater", ["colEx", "thr05"], ["colExB"]),
        helper.make_node("And", ["rowExB", "colExB"], ["presentB"]),
        helper.make_node("Or", ["rowClear", "colClear"], ["rcOr"]),
        helper.make_node("And", ["interiorB", "rcOr"], ["paint"]),
        helper.make_node("Not", ["paint"], ["notpaint"]),

        # output channels (bool)
        helper.make_node("Less", ["nz", "thr05"], ["isZero"]),       # nz==0
        helper.make_node("And", ["presentB", "isZero"], ["zeroIn"]),
        helper.make_node("And", ["zeroIn", "notpaint"], ["o0"]),
        helper.make_node("And", ["paint", "notpaint"], ["zerob"]),   # always False
        helper.make_node("Concat",
                         ["o0", "zerob", "o2", "paint", "zerob", "zerob",
                          "zerob", "zerob", "o8", "zerob"],
                         ["small"], axis=1),                          # (1,10,14,14) bool
        helper.make_node("Pad", ["small", "pads"], ["output"]),       # -> (1,10,30,30)
    ]
    graph = helper.make_graph(
        nodes, "t063_walls",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    pts = points if points is not None else float("nan")
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={(mem + params) if mem is not None else None} points={pts:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
