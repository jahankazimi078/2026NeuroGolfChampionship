#!/usr/bin/env python3
"""Task 329 minimal rebuild: keep only the center column.

Rule (verified 266/266 in numpy across train+test+arc-gen): inputs are square
grids of odd width w in {3,5,7,9}. Output keeps column c = w // 2 (the center
column) verbatim and sets every other in-grid cell to color 0; pad cells stay
all-zero (color none).

The real grid always fits the top-left 9x9, so we Slice the input to 9x9, do all
work on (1,1,9,9)/(1,10,9,9) tensors (tiny), one-hot with Equal, then Pad the
bool result back to (1,10,30,30) -- the Pad output is the FREE graph output and
its pad value 0 (false) gives the all-zero pad region for free.

Graph (opset 12):
  in9   = Slice(input, [0:9,0:9] on H,W)             (1,10,9,9)
  cg    = Conv(in9, [0..9] as (1,10,1,1))            (1,1,9,9)  color id per cell
  pres  = ReduceSum(in9, axes=[1], keepdims=1)        (1,1,9,9) 1=real cell
  rw    = ReduceSum(pres, axes=[3], keepdims=1)        (1,1,9,1) cells per row
  w     = ReduceMax(rw, keepdims=1)                    (1,1,1,1) grid width
  c     = Floor(Mul(w,0.5))                            (1,1,1,1) center index w//2
  cmf   = Cast(Equal(colidx(1,1,1,9), c)->float)       (1,1,1,9) center col mask
  cgc   = Mul(cg, cmf)                                 (1,1,9,9) center col colors
  pm1   = Sub(pres, 1)                                 (1,1,9,9) 0 real / -1 pad
  cgf   = Add(cgc, pm1)                                (1,1,9,9) pad -> -1 sentinel
  oh    = Equal(cgf, [0..9] as (1,10,1,1))             (1,10,9,9) bool
  out   = Pad(oh, [0,0,0,0,0,0,21,21], 0)             (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task329.onnx"
TASK = 329
N = 9  # real grid fits top-left 9x9


def build():
    arange10 = np.arange(10, dtype=np.float32)
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "sl_start"),
        numpy_helper.from_array(np.array([N, N], np.int64), "sl_end"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "sl_axes"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(arange10.reshape(1, 10, 1, 1), "convk"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half_c"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one_c"),
        numpy_helper.from_array(
            np.arange(N, dtype=np.float32).reshape(1, 1, 1, N), "colidx"),
        numpy_helper.from_array(arange10.reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(np.array(False), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sl_start", "sl_end", "sl_axes"],
                         ["in9"]),
        helper.make_node("Conv", ["in9", "convk"], ["cg"]),
        helper.make_node("ReduceSum", ["in9", "ax1"], ["pres"], keepdims=1),
        helper.make_node("ReduceSum", ["pres", "ax3"], ["rw"], keepdims=1),
        helper.make_node("ReduceMax", ["rw"], ["w"], keepdims=1),
        helper.make_node("Mul", ["w", "half_c"], ["half"]),
        helper.make_node("Floor", ["half"], ["c"]),
        helper.make_node("Equal", ["colidx", "c"], ["cmsk"]),
        helper.make_node("Cast", ["cmsk"], ["cmf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["cg", "cmf"], ["cgc"]),
        helper.make_node("Sub", ["pres", "one_c"], ["pm1"]),
        helper.make_node("Add", ["cgc", "pm1"], ["cgf"]),
        helper.make_node("Equal", ["cgf", "rng"], ["oh"]),
        helper.make_node("Pad", ["oh", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t329_centercol",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
