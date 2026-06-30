#!/usr/bin/env python
"""Task 371 minimal rebuild (wave 1).

Rule (verified on all 266 examples): grid contains exactly two color-1 dots
(only colors 0/1 present), grids 6..14 x 6..14. Output = input with a plus of
color 3 drawn centered at the integer midpoint of the two dots (midpoint is
always integral, plus always in-bounds on empty cells).

Construction (opset 11, ~10 small nodes, final ScatterND output is free):
  s1   = Slice(input, ch1, 14x14 region)          (1,1,14,14) f32  784 B
  rs   = ReduceSum(s1, axes=[3], keepdims=0)      (1,1,14)          56 B
  cs   = ReduceSum(s1, axes=[2], keepdims=0)      (1,1,14)          56 B
  mr   = MatMul(rs, halfiota(14,1))  -> mid_r     (1,1,1)            4 B
  mc   = MatMul(cs, halfiota)        -> mid_c     (1,1,1)            4 B
  mrc  = Concat(mr, mc)                           (1,1,2)            8 B
  mcl  = Clip(mrc, 1, 13)   # OOD-input safety    (1,1,2)            8 B
  m    = Concat(zeros(1,1,2), mcl)                (1,1,4)           16 B
  mi   = Cast(m, int64)                           (1,1,4)           32 B
  idx  = Add(base(10,1,4), mi)                    (10,1,4) i64     320 B
  output = ScatterND(input, idx, updates(10,1))   free (graph output)
10 scatter writes: set ch3=1 at the 5 plus cells, ch0=0 at the same cells.
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w1/task371.onnx"
TASK = 371


def build():
    inits = [
        helper.make_tensor("st", TensorProto.INT64, [4], [0, 1, 0, 0]),
        helper.make_tensor("en", TensorProto.INT64, [4], [1, 2, 14, 14]),
        helper.make_tensor("h", TensorProto.FLOAT, [14, 1],
                           np.arange(14, dtype=np.float32) * 0.5),
        helper.make_tensor("cmin", TensorProto.FLOAT, [], [1.0]),
        helper.make_tensor("cmax", TensorProto.FLOAT, [], [13.0]),
        helper.make_tensor("zz", TensorProto.FLOAT, [1, 1, 2], [0.0, 0.0]),
        helper.make_tensor(
            "base", TensorProto.INT64, [10, 1, 4],
            np.array([[0, ch, dr, dc]
                      for ch in (3, 0)
                      for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))],
                     dtype=np.int64).reshape(10, 1, 4)),
        helper.make_tensor("upd", TensorProto.FLOAT, [10, 1],
                           [1.0] * 5 + [0.0] * 5),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en"], ["s1"], name="n0"),
        helper.make_node("ReduceSum", ["s1"], ["rs"], name="n1",
                         axes=[3], keepdims=0),
        helper.make_node("ReduceSum", ["s1"], ["cs"], name="n2",
                         axes=[2], keepdims=0),
        helper.make_node("MatMul", ["rs", "h"], ["mr"], name="n3"),
        helper.make_node("MatMul", ["cs", "h"], ["mc"], name="n4"),
        helper.make_node("Concat", ["mr", "mc"], ["mrc"], name="n5", axis=2),
        helper.make_node("Clip", ["mrc", "cmin", "cmax"], ["mcl"], name="n6"),
        helper.make_node("Concat", ["zz", "mcl"], ["m"], name="n7", axis=2),
        helper.make_node("Cast", ["m"], ["mi"], name="n8",
                         to=TensorProto.INT64),
        helper.make_node("Add", ["base", "mi"], ["idx"], name="n9"),
        helper.make_node("ScatterND", ["input", "idx", "upd"], ["output"],
                         name="n10"),
    ]
    graph = helper.make_graph(
        nodes, "t371_midplus_scatter",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        inits)
    model = helper.make_model(
        graph, ir_version=10,
        opset_imports=[helper.make_opsetid("", 11)])
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(build(), OUT)
    print("saved", OUT)

    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points}")
    assert wrong == 0, "model not exact!"
    ref = f"{ROOT}/best_solution/runs/53581199/models/task371.onnx"
    ok, agree, total = equivalent(OUT, ref, TASK, n=800)
    print(f"equiv ok={ok} agree={agree}/{total}")
