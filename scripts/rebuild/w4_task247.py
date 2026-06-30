#!/usr/bin/env python3
"""Task 247 minimal rebuild: max-count colors laid out as columns.

Rule (verified 269/269 in numpy across train+test+arc-gen):
  Count cells of each color 1..9.  Let M = max count.  The winning colors are
  those whose count == M.  Output is an (M rows) x (K cols) grid where every
  row is identical and the K winning colors are placed left-to-right ordered by
  their minimum column of occurrence in the input.

ONNX graph (opset 12).  Strategy: do all spatial reductions on the full 10-ch
input first (cheap), slice the tiny reduced tensors, build a (30,30) uint-code
grid, then a FREE bool Equal -> output (1,10,30,30).

  cnt    = ReduceSum(input, axes=[0,2,3])           (10,)   f32
  cnt9   = Slice(cnt,1:10)                           (9,)    f32   colors 1..9
  M      = ReduceMax(cnt9)                           ()      f32   #rows
  iswin  = Equal(cnt9, M) -> Cast f32               (9,)    f32
  rowmax = ReduceMax(input, axes=[2])               (1,10,1,30)    presence/col
  cp     = Slice(rowmax, ch 1:10)                    (1,9,1,30)
  cp2    = Reshape -> (9,30)
  wpre   = (29-w) * cp2                              (9,30)  ReduceMax -> (9,)
  mincol = 29 - that                                 (9,)
  less   = (mincol[None]<mincol[:,None]) & iswin     (9,9)  rank source
  rank   = ReduceSum(less,axis1) [* nothing]         (9,)
  colval = sum_c (iswin*color)[c] * (rank[c]==j)     (30,)  color at column j
  colcode= colval - 1                                (30,)
  grid   = where(r<M, colcode_broadcast, sent) then mask empty cols -> sent (30,30)
  output = Equal(grid_uint8, rng[1,10,1,1])          (1,10,30,30) bool  FREE
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task247.onnx"
TASK = 247
SENT = 250.0  # sentinel code, matches no channel


def build():
    w = np.arange(30, dtype=np.float32)
    init = [
        # slice channels 1..10
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([10], np.int64), "e10"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        # 29 - w   (for mincol via reducemax of (29-w)*present), broadcast shape
        numpy_helper.from_array(
            (29.0 - w).astype(np.float16).reshape(1, 1, 1, 30), "k29mw4"),
        numpy_helper.from_array(np.array(29.0, np.float16), "c29"),
        # colors 1..9 as (9,1)
        numpy_helper.from_array(
            np.arange(1, 10, dtype=np.float16).reshape(9, 1), "colors"),
        # output column index j (only 0..2 ever used; K<=3 winners)  (1,3)
        numpy_helper.from_array(
            np.arange(3, dtype=np.float16).reshape(1, 3), "jidx"),
        # row index r as (9,1) (M <= 9 rows max)
        numpy_helper.from_array(
            np.arange(9, dtype=np.float32).reshape(9, 1), "ridx"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(np.array(250, np.uint8), "sentu"),
        # rng (uint8) for final Equal: channel ch matches color value ch
        # (channel0->0, which never appears since grid holds 1..9 or sentinel).
        numpy_helper.from_array(
            np.arange(10).astype(np.uint8).reshape(1, 10, 1, 1), "rngu"),
    ]
    nodes = [
        # counts per color
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("Slice", ["cnt", "s1", "e10"], ["cnt9"]),
        helper.make_node("ReduceMax", ["cnt9"], ["M"], keepdims=0),
        helper.make_node("Equal", ["cnt9", "M"], ["iswinb"]),
        helper.make_node("Cast", ["iswinb"], ["iswin"], to=TensorProto.FLOAT16),

        # min column of occurrence per color
        helper.make_node("ReduceMax", ["input"], ["rowmax"],
                         axes=[2], keepdims=1),                 # (1,10,1,30) f32
        helper.make_node("Cast", ["rowmax"], ["rowmax16"],
                         to=TensorProto.FLOAT16),               # (1,10,1,30) f16
        helper.make_node("Slice", ["rowmax16", "s1", "e10", "ax1"], ["cp"]),
        # cp (1,9,1,30) f16; k29mw broadcast (1,1,1,30). max over width->first col.
        helper.make_node("Mul", ["cp", "k29mw4"], ["wpre"]),    # (1,9,1,30) f16
        helper.make_node("ReduceMax", ["wpre"], ["wmaxk"],
                         axes=[3], keepdims=0),                 # (1,9,1) f16
        helper.make_node("Reshape", ["wmaxk", "sh9_1"], ["wmax"]),  # (9,1)
        helper.make_node("Sub", ["c29", "wmax"], ["mincol"]),  # (9,1)

        # rank among winners: count winners with smaller mincol
        # mincolA (9,1), mincolB (1,9)
        helper.make_node("Reshape", ["mincol", "sh9_1"], ["mcA"]),
        helper.make_node("Reshape", ["mincol", "sh1_9"], ["mcB"]),
        helper.make_node("Less", ["mcB", "mcA"], ["lessb"]),     # (9,9) d<c
        helper.make_node("Cast", ["lessb"], ["lessf"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["iswin", "sh1_9"], ["iswinB"]),
        helper.make_node("Mul", ["lessf", "iswinB"], ["lessw"]),  # (9,9)
        helper.make_node("ReduceSum", ["lessw"], ["rank"],
                         axes=[1], keepdims=1),                  # (9,1)

        # colval[j] = sum_c (iswin*color)[c] * (rank[c]==j)
        helper.make_node("Reshape", ["iswin", "sh9_1"], ["iswinA"]),
        helper.make_node("Mul", ["iswinA", "colors"], ["wcolor"]),  # (9,1)
        helper.make_node("Equal", ["rank", "jidx"], ["rmatchb"]),   # (9,3)
        helper.make_node("Cast", ["rmatchb"], ["rmatch"],
                         to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["wcolor", "rmatch"], ["contrib"]),  # (9,3)
        helper.make_node("ReduceSum", ["contrib"], ["colval"],
                         axes=[0], keepdims=1),                  # (1,3) color val

        # colvu: color value (uint8) per output column, sentinel for empty cols
        helper.make_node("Greater", ["colval", "zero"], ["colhasb"]),  # (1,3)
        helper.make_node("Cast", ["colval"], ["colu0"],
                         to=TensorProto.UINT8),                  # (1,3) uint8
        helper.make_node("Where", ["colhasb", "colu0", "sentu"], ["colvu"]),  # (1,3)

        # small grid[r,j] = (r<M) ? colvu[j] : sent  over r in 0..8, j in 0..2
        helper.make_node("Less", ["ridx", "M"], ["rowinb"]),     # (9,1) bool
        helper.make_node("Where", ["rowinb", "colvu", "sentu"], ["gridu"]),  # (9,3) u8
        # pad uint8 grid to (30,30) with sentinel, then FREE bool Equal -> output
        helper.make_node("Pad", ["gridu", "pado", "sentu"], ["gridu30"]),  # (30,30)
        helper.make_node("Equal", ["gridu30", "rngu"], ["output"]),  # (1,10,30,30)
    ]
    init += [
        # pad small grid (9,3) -> (30,30) with sentinel on bottom/right
        numpy_helper.from_array(np.array([0, 0, 21, 27], np.int64), "pado"),
    ]
    # reshape consts
    init += [
        numpy_helper.from_array(np.array([9, 1], np.int64), "sh9_1"),
        numpy_helper.from_array(np.array([1, 9], np.int64), "sh1_9"),
    ]
    graph = helper.make_graph(
        nodes, "t247_maxcount_cols",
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
