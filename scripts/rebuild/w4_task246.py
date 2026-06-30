#!/usr/bin/env python3
"""Task 246 minimal rebuild: L-path connector between a 2-cell and a 3-cell.

Rule (verified 266/266 in numpy): the input has exactly one cell of color 2 at
(r2,c2) and one cell of color 3 at (r3,c3) on a background of 0. The output keeps
the 2 and 3 and draws an L-shaped path of color 8 connecting them: a horizontal
segment along row r2 from c2 to c3, and a vertical segment along col c3 from r2 to
r3 (corner at (r2,c3)). 8 is drawn only on background cells (never overwriting the
2 or 3).

"Between a and b inclusive" is expressed branchlessly as (x-a)*(x-b) <= 0.

Graph (opset 12): operate on one-hot input.
  ch2  = Slice(input, ch 2:3) -> (1,1,30,30)
  ch3  = Slice(input, ch 3:4) -> (1,1,30,30)
  r2   = ReduceSum(ch2 * Rgrid)   scalar   (row of 2)
  c2   = ReduceSum(ch2 * Cgrid)   scalar
  r3   = ReduceSum(ch3 * Rgrid)   scalar
  c3   = ReduceSum(ch3 * Cgrid)   scalar
  horiz = (Rgrid==r2) & ((Cgrid-c2)*(Cgrid-c3) <= 0)
  vert  = (Cgrid==c3) & ((Rgrid-r2)*(Rgrid-r3) <= 0)
  path  = horiz | vert
  bg    = (ch2==0) & (ch3==0)      (only paint 8 on background)
  eight = path & bg                (1,1,30,30) bool
  out2  = ch2 > 0                  channel 2
  out3  = ch3 > 0                  channel 3
  assemble (1,10,30,30) by Equal against a code map -> output bool (FREE).

To assemble cheaply: build a single uint8 label grid M (30,30) where M=2 on the
2-cell, 3 on the 3-cell, 8 on path cells, 0 elsewhere, then
output = Equal(M, [0..9] reshaped (1,10,1,1)).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task246.onnx"
TASK = 246


def build():
    ar = np.arange(30, dtype=np.float32)
    Rgrid = ar.reshape(1, 1, 30, 1)  # broadcasts over cols
    Cgrid = ar.reshape(1, 1, 1, 30)  # broadcasts over rows

    init = [
        # slice params for channel 2 and 3
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([3], np.int64), "i3"),
        numpy_helper.from_array(np.array([4], np.int64), "i4"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(Rgrid, "Rg"),
        numpy_helper.from_array(Cgrid, "Cg"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        # code map for final Equal: channel index -> code value
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "codes"),
        # color constants as uint8 scalars for Where assembly
        numpy_helper.from_array(np.array(2, np.uint8), "u2"),
        numpy_helper.from_array(np.array(3, np.uint8), "u3"),
        numpy_helper.from_array(np.array(8, np.uint8), "u8"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(99, np.uint8), "sent"),
    ]

    nodes = [
        # --- coordinates from 1-D profiles (no full-grid float Mul) ---
        # row profile of color 2: sum over channels-slice? cheaper: reduce input.
        # rowsum2 = ReduceSum(input ch2 over col axis)  -> (1,1,30,1)
        # reduce input to row/col profiles per channel, then slice channels 2 & 3
        helper.make_node("ReduceSum", ["input"], ["rprof"], axes=[3], keepdims=1),  # (1,10,30,1)
        helper.make_node("ReduceSum", ["input"], ["cprof"], axes=[2], keepdims=1),  # (1,10,1,30)
        helper.make_node("Slice", ["rprof", "i2", "i3", "ax1"], ["rp2"]),  # (1,1,30,1)
        helper.make_node("Slice", ["cprof", "i2", "i3", "ax1"], ["cp2"]),  # (1,1,1,30)
        helper.make_node("Slice", ["rprof", "i3", "i4", "ax1"], ["rp3"]),
        helper.make_node("Slice", ["cprof", "i3", "i4", "ax1"], ["cp3"]),
        # scalar coords via dot with arange
        helper.make_node("Mul", ["rp2", "Rg"], ["rp2x"]),
        helper.make_node("ReduceSum", ["rp2x"], ["r2"], keepdims=0),
        helper.make_node("Mul", ["cp2", "Cg"], ["cp2x"]),
        helper.make_node("ReduceSum", ["cp2x"], ["c2"], keepdims=0),
        helper.make_node("Mul", ["rp3", "Rg"], ["rp3x"]),
        helper.make_node("ReduceSum", ["rp3x"], ["r3"], keepdims=0),
        helper.make_node("Mul", ["cp3", "Cg"], ["cp3x"]),
        helper.make_node("ReduceSum", ["cp3x"], ["c3"], keepdims=0),
        # horizontal: Rg == r2  AND  (Cg-c2)*(Cg-c3) <= 0
        helper.make_node("Equal", ["Rg", "r2"], ["rowEq"]),       # (1,1,30,1) bool
        helper.make_node("Sub", ["Cg", "c2"], ["cmc2"]),          # (1,1,1,30)
        helper.make_node("Sub", ["Cg", "c3"], ["cmc3"]),
        helper.make_node("Mul", ["cmc2", "cmc3"], ["cprod"]),
        helper.make_node("LessOrEqual", ["cprod", "zero"], ["cbetw"]),  # (1,1,1,30)
        helper.make_node("And", ["rowEq", "cbetw"], ["horiz"]),    # (1,1,30,30)
        # vertical: Cg == c3  AND  (Rg-r2)*(Rg-r3) <= 0
        helper.make_node("Equal", ["Cg", "c3"], ["colEq"]),       # (1,1,1,30)
        helper.make_node("Sub", ["Rg", "r2"], ["rmr2"]),          # (1,1,30,1)
        helper.make_node("Sub", ["Rg", "r3"], ["rmr3"]),
        helper.make_node("Mul", ["rmr2", "rmr3"], ["rprod"]),
        helper.make_node("LessOrEqual", ["rprod", "zero"], ["rbetw"]),  # (1,1,30,1)
        helper.make_node("And", ["colEq", "rbetw"], ["vert"]),    # (1,1,30,30)
        helper.make_node("Or", ["horiz", "vert"], ["path"]),       # (1,1,30,30) bool
        # endpoint masks from profiles: m2 = (Rg==r2)&(Cg==c2), m3=(Cg==c3)&(Rg==r3)
        helper.make_node("Equal", ["Cg", "c2"], ["colEq2"]),       # (1,1,1,30) bool
        helper.make_node("And", ["rowEq", "colEq2"], ["m2"]),      # (1,1,30,30) bool
        helper.make_node("Equal", ["Rg", "r3"], ["rowEq3"]),       # (1,1,30,1) bool
        helper.make_node("And", ["rowEq3", "colEq"], ["m3"]),      # (1,1,30,30) bool
        # present profiles: in-grid iff row-present AND col-present
        helper.make_node("ReduceSum", ["input"], ["rsum"], axes=[1, 3], keepdims=1),  # (1,1,30,1)
        helper.make_node("ReduceSum", ["input"], ["csum"], axes=[1, 2], keepdims=1),  # (1,1,1,30)
        helper.make_node("Greater", ["rsum", "zero"], ["rpres"]),  # (1,1,30,1) bool
        helper.make_node("Greater", ["csum", "zero"], ["cpres"]),  # (1,1,1,30) bool
        # assemble label grid (uint8), pad -> sentinel 99 folded in via present:
        #   base = in-grid background 0 / pad 99   (folds present + first level)
        helper.make_node("Where", ["rpres", "u0", "sent"], ["baseR"]),  # (1,1,30,1)
        helper.make_node("Where", ["cpres", "baseR", "sent"], ["base"]),  # (1,1,30,30)
        helper.make_node("Where", ["path", "u8", "base"], ["Ma"]),  # path -> 8
        helper.make_node("Where", ["m2", "u2", "Ma"], ["Mb"]),      # 2-cell
        helper.make_node("Where", ["m3", "u3", "Mb"], ["Mp"]),      # 3-cell
        # output: channel c fires iff Mp == c
        helper.make_node("Equal", ["Mp", "codes"], ["output"]),    # (1,10,30,30) bool
    ]

    graph = helper.make_graph(
        nodes, "t246_lpath",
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
