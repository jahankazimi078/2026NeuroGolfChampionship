#!/usr/bin/env python
"""Task 197 minimal ONNX rebuild.

Rule (verified 267/267): row 1 of the input is a full-width two-color template.
For every row r and column c:
    out[r][c] = in[r][0]  if template[c] == template[0]
              = in[r][j0] otherwise, where j0 = first column with template[c] != template[0]
Out-of-grid cells stay zero (variable grid sizes: H in 6..14, W in {8,10}).

Construction (cost ~ 607 = ~556 B mem + 51 params, vs current 50688):
  vf  = Conv(X, K(1,10,2,1), strides=(29,1))      (1,1,1,30) f32   row-1 color values+1
  v0  = Gather(vf, 0, axis=3)                     (1,1,1)    f32   template[0] value
  eq  = Equal(vf, v0)                              bool   cols matching template[0] (in-grid only)
  ing = Cast(vf, bool)                             bool   in-grid columns
  nb  = Xor(eq, ing)                               bool   cols differing from template[0]
  j0  = Cast(ArgMax(Cast(Squeeze(nb), int8)))      ()     first differing column
  idx = Where(ing, Where(nb, j0, 0), iota)        (30,)  int32 column source map
  out = Gather(X, idx, axis=3)                     final node -> output tensor is FREE
Out-of-grid columns map to themselves (all-zero input columns); out-of-grid rows
are all-zero in X so any gather of them stays zero.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT_PATH = f"{ROOT}/data/processed/rebuild_w1/task197.onnx"
TASK_ID = 197


def build():
    # Conv kernel: window covers input rows 0..1 (stride 29 -> single window),
    # row 0 weights zero, row 1 weights = color+1 per channel.
    K = np.zeros((1, 10, 2, 1), dtype=np.float32)
    K[0, :, 1, 0] = np.arange(1, 11, dtype=np.float32)

    inits = [
        numpy_helper.from_array(K, "K"),
        numpy_helper.from_array(np.array(0, dtype=np.int32), "z"),
        numpy_helper.from_array(np.arange(30, dtype=np.int32), "iota"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "K"], ["vf"],
                         strides=[29, 1], kernel_shape=[2, 1]),
        helper.make_node("Gather", ["vf", "z"], ["v0"], axis=3),
        helper.make_node("Equal", ["vf", "v0"], ["eq"]),
        helper.make_node("Cast", ["vf"], ["ing4"], to=TensorProto.BOOL),
        helper.make_node("Xor", ["eq", "ing4"], ["nb4"]),
        helper.make_node("Squeeze", ["nb4"], ["nbs"]),
        helper.make_node("Squeeze", ["ing4"], ["ings"]),
        helper.make_node("Cast", ["nbs"], ["nbi"], to=TensorProto.INT8),
        helper.make_node("ArgMax", ["nbi"], ["j064"], axis=0, keepdims=0),
        helper.make_node("Cast", ["j064"], ["j0"], to=TensorProto.INT32),
        helper.make_node("Where", ["nbs", "j0", "z"], ["w1"]),
        helper.make_node("Where", ["ings", "w1", "iota"], ["idx"]),
        helper.make_node("Gather", ["input", "idx"], ["output"], axis=3),
    ]

    graph = helper.make_graph(
        nodes, "t197",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        initializer=inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT_PATH)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT_PATH, TASK_ID)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points}")
    cur = f"{ROOT}/best_solution/runs/53581199/models/task197.onnx"
    ok, agree, total = equivalent(OUT_PATH, cur, TASK_ID, n=800)
    print(f"equiv ok={ok} agree={agree}/{total}")
    return wrong, mem, params


if __name__ == "__main__":
    build()
    verify()
