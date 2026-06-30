#!/usr/bin/env python3
"""Task 313 minimal rebuild: phase-advanced periodic tiling.

Rule (verified 266/266 in numpy): the input top-left holds a k-color (k in {2,3})
diagonal-stripe pattern (row i is the period-k sequence shifted by i%2), with a
filler color in the rest of the grid. The n x n output fills the whole grid with
that pattern advanced one phase:

    out(i,j) = in(0, (j + 1 + (i % 2)) mod k)

i.e. every output cell reads from input ROW 0, at column (j+1+i%2) mod k (a value
in {0,1,2}). k = 2 iff in(0,0) == in(0,2), else k = 3.

Graph (opset 12), entirely in one-hot space so NO color values / Equal needed --
the Gather output IS the (1,10,30,30) one-hot output (FREE):

  row0  = Slice(input, axis2 0:1)              (1,10,1,30) f32   row-0 one-hot
  row0r = Reshape(row0, (1,10,30))             (1,10,30)
  row0p = Pad(row0r, [0,0,0, 0,0,1])           (1,10,31)         col 30 = sentinel 0s
  in0   = Slice(input, r0 c0)                  (1,10,1,1)
  in2   = Slice(input, r0 c2)                  (1,10,1,1)
  k2    = Greater(ReduceSum(in0*in2), 0.5)     ()  bool          True iff k==2
  res   = Where(k2, R2const, R3const)          (30,30) int64     residue grid
  pres  = ReduceMax(input, axes=[0,1])         (30,30)           grid-extent mask
  ins   = Greater(pres, 0)                     (30,30) bool
  idx   = Where(ins, res, sent30)              (30,30) int64     sentinel 30 outside
  output= Gather(row0p, idx, axis=2)           (1,10,30,30) f32  one-hot (FREE)

R2(i,j)=(j+1+i%2)%2, R3(i,j)=(j+1+i%2)%3 are (30,30) int64 constants. Index 30 of
row0p is an all-zero column, so out-of-grid cells produce all-zero channels (<=0).
Color values are never materialised: the answer is assembled by gathering whole
one-hot column vectors of input row 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task313.onnx"
TASK = 313
N = 30


def build():
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    base = jj + 1 + (ii % 2)
    R2 = (base % 2).astype(np.int32)
    R3 = (base % 3).astype(np.int32)

    init = [
        numpy_helper.from_array(R2, "R2"),
        numpy_helper.from_array(R3, "R3"),
        numpy_helper.from_array(np.array(30, np.int32), "sent30"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        # slice helpers
        numpy_helper.from_array(np.array([0], np.int64), "z"),
        numpy_helper.from_array(np.array([1], np.int64), "one"),
        numpy_helper.from_array(np.array([2], np.int64), "two"),
        numpy_helper.from_array(np.array([3], np.int64), "three"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array([1, 10, 30], np.int64), "shp"),
        # Pad pads: [b0..b_last, e0..e_last] for rank-3 tensor (1,10,30)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 1], np.int64), "padcol"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "z", "one", "ax2"], ["row0"]),
        helper.make_node("Reshape", ["row0", "shp"], ["row0r"]),
        helper.make_node("Pad", ["row0r", "padcol"], ["row0p"]),
        # in0 = row0[:, :, :, 0:1] ; in2 = row0[:, :, :, 2:3]  (cheap, from row0)
        helper.make_node("Slice", ["row0", "z", "one", "ax3"], ["in0"]),
        helper.make_node("Slice", ["row0", "two", "three", "ax3"], ["in2"]),
        helper.make_node("Mul", ["in0", "in2"], ["prod"]),
        helper.make_node("ReduceSum", ["prod"], ["dot"], keepdims=0),
        helper.make_node("Greater", ["dot", "half"], ["k2"]),
        helper.make_node("Where", ["k2", "R2", "R3"], ["res"]),
        # grid-extent mask
        helper.make_node("ReduceMax", ["input"], ["pres"],
                         axes=[0, 1], keepdims=0),
        helper.make_node("Greater", ["pres", "half"], ["ins"]),
        helper.make_node("Where", ["ins", "res", "sent30"], ["idx"]),
        helper.make_node("Gather", ["row0p", "idx"], ["output"], axis=2),
    ]
    graph = helper.make_graph(
        nodes, "t313_phase_tile",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
