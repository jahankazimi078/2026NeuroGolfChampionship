#!/usr/bin/env python3
"""Task 109 minimal rebuild: 4-fold mirror of a quadrant pattern (symmetry).

Rule (verified 266/266 in numpy): the input is a (2n+1)x(2n+1) grid with a
centered separator cross (full row n + full col n) of color L, and a pattern of
a different color in the top-left n x n quadrant (rows/cols 0..n-1). The output
is 2n x 2n: the pattern recolored to L and reflected 4-fold (left-right about
col n-0.5 and up-down about row n-0.5). Equivalently:

    out[r][c] = L  if input[ min(r,H-2-r) ][ min(c,H-2-c) ] is a nonzero color
                0  otherwise,                     for r,c in [0, 2n)

(H = 2n+1 = grid height.) The mirror is realized by Gathering the nonzero-color
presence mask with the reflected index vector ir = clip(min(iota, H-2-iota), 0).
Because ir <= n-1 for every in-grid r, the separator row/col n is never gathered,
so the gathered mask is pure pattern. L is the most-frequent nonzero color
(the separator cross has 2H-1 cells, more than the pattern).

Graph (opset 12), ~12 nodes, fp16/bool intermediates:
  nzc   = ReduceMax(Slice(input,1:10), axis=1)     (1,1,30,30) fp32  color present
  rowp  = ReduceMax(input, axes=[1,3])             (1,1,30,1)  fp32  row present
  H     = ReduceSum(rowp)                           ()                grid height
  ir    = Cast(Max(Min(iota, H-2-iota), 0), int64)  (30,)            reflected idx
  sv    = Gather(Gather(nzc, ir, ax2), ir, ax3)    (1,1,30,30)       mirrored mask
  pat   = Greater(sv, 0.5)                          (1,1,30,30) bool
  ins   = And(iota<H-1 reshaped row/col)           (1,1,30,30) bool  in-grid
  L     = Cast(ArgMax(ReduceSum(input ch1:,[0,2,3]))) + 1  fp16 scalar
  M     = Where(And(pat,ins), L, Where(ins, 0, -1)) (1,1,30,30) fp16
  out   = Equal(M, [0..9] (1,10,1,1) fp16)         (1,10,30,30) bool (FREE output)
Channel c fires iff M==c: channel L on mirrored-pattern cells, channel 0 on
in-grid background, sentinel -1 outside grid matches nothing (all <=0).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task109.onnx"
TASK = 109


def build():
    f16 = TensorProto.FLOAT16
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([10], np.int64), "s10"),
        numpy_helper.from_array(np.arange(30, dtype=np.float32), "iota"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(1, np.int64), "i1"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # background channel ch0 as a bool mask (true at bg cells); gathered
        # later. In the top-left quadrant ch0=1 at bg, 0 at a pattern-color cell.
        helper.make_node("Slice", ["input", "z0", "s1", "ax1"], ["ch0"]),
        helper.make_node("Cast", ["ch0"], ["bgb"], to=TensorProto.BOOL),
        # grid height H
        helper.make_node("ReduceMax", ["input"], ["rowp"], axes=[1, 3],
                         keepdims=1),
        helper.make_node("ReduceSum", ["rowp"], ["H"], keepdims=0),
        # reflected index ir = clip(min(iota, H-2-iota), 0)
        helper.make_node("Sub", ["H", "two"], ["Hm2"]),
        helper.make_node("Sub", ["Hm2", "iota"], ["rev"]),
        helper.make_node("Min", ["iota", "rev"], ["mn"]),
        helper.make_node("Max", ["mn", "zero"], ["irf"]),
        helper.make_node("Cast", ["irf"], ["ir"], to=TensorProto.INT64),
        # mirror-gather the bg mask, pattern present where gathered bg is false
        helper.make_node("Gather", ["bgb", "ir"], ["grow"], axis=2),
        helper.make_node("Gather", ["grow", "ir"], ["svbg"], axis=3),
        # in-grid mask: iota < H-1 along row and col, broadcast
        helper.make_node("Sub", ["H", "one"], ["twoN"]),
        helper.make_node("Less", ["iotaR", "twoN"], ["insr"]),
        helper.make_node("Less", ["iotaC", "twoN"], ["insc"]),
        helper.make_node("And", ["insr", "insc"], ["ins"]),
        # most-frequent nonzero color L
        helper.make_node("ReduceSum", ["input"], ["cnt"], axes=[0, 2, 3],
                         keepdims=0),
        helper.make_node("Slice", ["cnt", "s1", "s10"], ["cntpos"]),
        helper.make_node("ArgMax", ["cntpos"], ["am"], axis=0, keepdims=0),
        helper.make_node("Add", ["am", "i1"], ["Li"]),
        helper.make_node("Cast", ["Li"], ["L"], to=TensorProto.UINT8),
        # assemble M (uint8) and decode. svbg true = mirrored bg cell -> 0,
        # false = pattern cell -> L. Outer Where(ins,..) masks outside-grid,
        # so the inner Where need not re-AND with ins.
        helper.make_node("Where", ["svbg", "u0", "L"], ["Minner"]),
        helper.make_node("Where", ["ins", "Minner", "sent"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    # extra consts referenced above
    init.append(numpy_helper.from_array(np.array([0], np.int64), "z0"))
    init.append(numpy_helper.from_array(np.array([1], np.int64), "ax1"))
    init.append(numpy_helper.from_array(
        np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1), "iotaR"))
    init.append(numpy_helper.from_array(
        np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30), "iotaC"))

    graph = helper.make_graph(
        nodes, "t109_mirror",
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
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
