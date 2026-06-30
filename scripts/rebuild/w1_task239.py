#!/usr/bin/env python3
"""Task 239 minimal rebuild: bar chart of color counts.

Rule (verified 267/267 in numpy): output is a bar chart, maxcount x ndistinct.
Columns = distinct nonzero colors sorted by count descending (ties: lower color
first = TopK tie semantics); bar of color c drawn top-down with height count(c).
Inputs are 3x3..4x4, colors 1-9 only (max 16 cells -> count <= 16, distinct <= 9).

Graph (opset 12), 35 params / 1563 B intermediates (cost 1598):
  cnt   = ReduceSum(input, axes=[0,2,3])            (10,)  f32
  cnt9  = Slice(cnt, 1:10)                          (9,)   f32   exclude color 0
  v,idx = TopK(cnt9, k=9)                           (9,)x2       counts desc + color-1
  idx8  = Cast(idx -> uint8)
  maxc  = ReduceMax(cnt9)                           ()           grid height
  bar   = Less(rows(16,1), v)                       (16,9) bool
  rmask = Less(rows, maxc)                          (16,1) bool
  cmask = Cast(v -> bool)                           (9,)   bool  column j < ndistinct
  cw    = Where(cmask, 200, 201)                    (9,)   uint8
  inner = Where(rmask, cw, 201)                     (16,9)       200 = in-grid bg, 201 = outside
  M     = Where(bar, idx8, inner)                   (16,9)       color-1 for bar cells
  Mp    = Pad(M, [0,0,14,21], 201)                  (30,30) uint8
  out   = Equal(Mp, [200,0..8] (1,10,1,1))          (1,10,30,30) bool  (FREE output)
Channel 0 fires iff Mp == 200 (background); channel c>=1 fires iff Mp == c-1
(bar cell of color idx+1); sentinel 201 matches nothing (outside grid all-false).
uint8 chosen because ORT has no int8 Where/Equal kernels.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w1/task239.onnx"
TASK = 239
ROWS = 16  # max cells in a 4x4 input -> max possible bar height


def build():
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([10], np.int64), "e10"),
        numpy_helper.from_array(np.array([9], np.int64), "k9"),
        numpy_helper.from_array(
            np.arange(ROWS, dtype=np.float32).reshape(ROWS, 1), "rows"),
        numpy_helper.from_array(np.array(200, np.uint8), "bg"),
        numpy_helper.from_array(np.array(201, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 0, 30 - ROWS, 21], np.int64), "pads"),
        numpy_helper.from_array(
            np.array([200] + list(range(9)), np.uint8).reshape(1, 10, 1, 1),
            "rng"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("Slice", ["cnt", "s1", "e10"], ["cnt9"]),
        helper.make_node("TopK", ["cnt9", "k9"], ["v", "idx"], axis=0),
        helper.make_node("Cast", ["idx"], ["idx8"], to=TensorProto.UINT8),
        helper.make_node("ReduceMax", ["cnt9"], ["maxc"], keepdims=0),
        helper.make_node("Less", ["rows", "v"], ["bar"]),
        helper.make_node("Less", ["rows", "maxc"], ["rmask"]),
        helper.make_node("Cast", ["v"], ["cmask"], to=TensorProto.BOOL),
        helper.make_node("Where", ["cmask", "bg", "sent"], ["cw"]),
        helper.make_node("Where", ["rmask", "cw", "sent"], ["inner"]),
        helper.make_node("Where", ["bar", "idx8", "inner"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t239_barchart",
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
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    ref = f"{ROOT}/best_solution/runs/53581199/models/task{TASK:03d}.onnx"
    ok, agree, total = equivalent(OUT, ref, TASK, n=800)
    print(f"equiv ok={ok} agree={agree}/{total}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
