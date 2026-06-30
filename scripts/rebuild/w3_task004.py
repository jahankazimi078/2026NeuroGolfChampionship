#!/usr/bin/env python3
"""Task 004 minimal rebuild: per-object diagonal shift with right-edge clamp.

Rule (VERIFIED 265/265 in numpy on train+test+arc-gen):
Objects are contiguous runs of non-empty rows (separated by all-empty rows).
For each object let cmax = the rightmost occupied column of its BOTTOM row
(== the object's overall rightmost column). The object's bottom row is left
UNCHANGED. Every OTHER (non-bottom) row of the object is shifted RIGHT by one
column, EXCEPT the cell already at column cmax which stays at cmax (clamp).

Equivalently per cell of a non-bottom row: a colour at column c moves to c+1 if
c < cmax, and the colour at column cmax stays. Bottom rows copy verbatim.

One Conv builds a colour grid that ALSO encodes the grid extent: weights
[0.5, 1, 2, ..., 9], so background (channel 0) maps to 0.5. After casting to f16
the whole pipeline runs on (1,1,30,30) tensors (axis 2 = rows, axis 3 = cols):
  graw  : pad = 0,  in-grid background = 0.5,  in-grid colour c = c
  Mb    = graw > 0.5            (object cells, colours 1..9)
  g     = Where(Mb, graw, 0)    (colour grid; background/pad -> 0)
  rowhas= ReduceMax_cols(graw) > 0.5
  rowmaxc = ReduceMax_cols(Where(Mb, col, 0))
  seg   = CumSum_rows(1-rowhas)
  segeq = seg == seg^T          (same object iff equal segment id)
  cmax  = ReduceMax_cols(Where(segeq, rowmaxc^T, 0))
  next  = rowhas shifted up one row ; is_bot = rowhas AND next==0
  sh    = Where(col<=cmax, g>>1, 0) ; stay = Where(col==cmax, g, 0)
  OG    = Where(is_bot, g, max(sh, stay))
  OGf   = Where(graw>0, OG, -50)          (pad -> sentinel, matches no colour)
  output= Equal(OGf, [0..9] channel range)  -> (1,10,30,30) bool  (FREE)

Output dtype bool (harness thresholds >0.0). The benchmark output is all-zero in
the pad region; OGf=-50 there matches no channel, so the pad stays all-False.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task004.onnx"
TASK = 4
N = 30
F16 = TensorProto.FLOAT16
PERM = [0, 1, 3, 2]


def h(a):
    return a.astype(np.float16)


def build():
    convw = np.arange(10, dtype=np.float32)
    convw[0] = 0.5  # background sentinel

    init = [
        numpy_helper.from_array(convw.reshape(1, 10, 1, 1), "cw"),
        numpy_helper.from_array(np.zeros(1, np.float32), "zero"),
        numpy_helper.from_array(h(np.zeros(())), "f0"),
        numpy_helper.from_array(h(np.array(0.5)), "fhalf"),
        numpy_helper.from_array(h(np.arange(N).reshape(1, 1, 1, N)), "col"),
        numpy_helper.from_array(h(np.ones((1, 1, N, 1))), "ones_col"),
        numpy_helper.from_array(
            h(np.arange(10).reshape(1, 10, 1, 1)), "rng"),
        numpy_helper.from_array(h(np.array(-50.0)), "neg"),
        numpy_helper.from_array(
            h(np.array([1, 0]).reshape(1, 1, 1, 2)), "shiftW"),  # col >>1 conv
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),  # CumSum axis
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([30], np.int64), "e30"),
        numpy_helper.from_array(np.array([2], np.int64), "axr"),   # rows
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 1, 0], np.int64),
                                "padbot"),    # pad +1 at end of axis 2
    ]

    nodes = [
        helper.make_node("Conv", ["input", "cw", "zero"], ["g4"]),   # fp32
        helper.make_node("Cast", ["g4"], ["graw"], to=F16),          # (1,1,30,30)
        helper.make_node("Greater", ["graw", "fhalf"], ["Mb"]),
        helper.make_node("Where", ["Mb", "graw", "f0"], ["g"]),
        helper.make_node("ReduceMax", ["graw"], ["rowmax"], axes=[3],
                         keepdims=1),                                 # (1,1,30,1)
        helper.make_node("Greater", ["rowmax", "fhalf"], ["has"]),
        helper.make_node("Cast", ["has"], ["rowhas"], to=F16),
        helper.make_node("Where", ["Mb", "col", "f0"], ["Mcol"]),
        helper.make_node("ReduceMax", ["Mcol"], ["rowmaxc"], axes=[3],
                         keepdims=1),                                 # (1,1,30,1)
        helper.make_node("Sub", ["ones_col", "rowhas"], ["E"]),
        helper.make_node("CumSum", ["E", "ax2"], ["seg"]),           # (1,1,30,1)
        helper.make_node("Transpose", ["seg"], ["segT"], perm=PERM),
        helper.make_node("Equal", ["seg", "segT"], ["segeq"]),       # (1,1,30,30)
        helper.make_node("Transpose", ["rowmaxc"], ["rowmaxcT"], perm=PERM),
        helper.make_node("Where", ["segeq", "rowmaxcT", "f0"], ["cmaxmat"]),
        helper.make_node("ReduceMax", ["cmaxmat"], ["cmax"], axes=[3],
                         keepdims=1),                                 # (1,1,30,1)
        helper.make_node("Slice", ["rowhas", "s1", "e30", "axr"], ["rh_tail"]),
        helper.make_node("Pad", ["rh_tail", "padbot"], ["nxt"]),     # (1,1,30,1)
        helper.make_node("Equal", ["nxt", "f0"], ["nxt0"]),
        helper.make_node("And", ["has", "nxt0"], ["is_bot"]),        # (1,1,30,1)
        helper.make_node("Conv", ["g", "shiftW"], ["sh0"],
                         pads=[0, 1, 0, 0], kernel_shape=[1, 2]),     # cols >>1
        helper.make_node("LessOrEqual", ["col", "cmax"], ["leq"]),
        helper.make_node("Where", ["leq", "sh0", "f0"], ["sh"]),
        helper.make_node("Equal", ["col", "cmax"], ["eqc"]),
        helper.make_node("Where", ["eqc", "g", "f0"], ["stay"]),
        helper.make_node("Max", ["sh", "stay"], ["sc"]),
        helper.make_node("Where", ["is_bot", "g", "sc"], ["OG"]),    # (1,1,30,30)
        helper.make_node("Greater", ["graw", "f0"], ["inside"]),
        helper.make_node("Where", ["inside", "OG", "neg"], ["OGf"]),
        helper.make_node("Equal", ["OGf", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t004_shift",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 16)])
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
