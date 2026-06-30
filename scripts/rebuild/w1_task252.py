#!/usr/bin/env python
"""Task 252 minimal ONNX rebuild (wave 1).

Rule (verified on all 266 examples): every nonzero cell with min(row, col) odd
is recolored to 4; all other cells keep their color. Grids are square 3..15,
anchored top-left, inputs never contain color 4.

Graph (3 nodes, big tensor produced by the final node -> free):
  s    = Conv(input, W(1,10,1,1)=[0,1,1,...,1])      # any-nonzero indicator, (1,1,30,30) f32, 3600 B
  cond = Greater(s, T)                               # T = 0.5 where min(r,c) odd else 1.5 -> mask fused, bool 900 B
  out  = Where(cond, E(1,10,1,1)=e4, input)          # recolor to 4, (1,10,30,30) f32, output = free

mem 4500 B, params 10 + 900 + 10 = 920, cost 5420 (current model: 38062).
Outside the real grid all channels are 0 -> s = 0 -> cond False -> passthrough 0.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = ROOT + "/data/processed/rebuild_w1/task252.onnx"
TASK = 252


def build():
    # Conv weight: sum of channels 1..9 (any nonzero color)
    w = np.ones((1, 10, 1, 1), np.float32)
    w[0, 0, 0, 0] = 0.0

    # Threshold plane: 0.5 where min(r,c) odd (mask active), 1.5 elsewhere (never exceeded)
    r, c = np.indices((30, 30))
    mask = (np.minimum(r, c) % 2 == 1)
    T = np.where(mask, 0.5, 1.5).astype(np.float32).reshape(1, 1, 30, 30)

    # Where 'then' branch: one-hot color 4
    E = np.zeros((1, 10, 1, 1), np.float32)
    E[0, 4, 0, 0] = 1.0

    nodes = [
        helper.make_node("Conv", ["input", "W"], ["s"], kernel_shape=[1, 1]),
        helper.make_node("Greater", ["s", "T"], ["cond"]),
        helper.make_node("Where", ["cond", "E", "input"], ["output"]),
    ]
    inits = [
        helper.make_tensor("W", TensorProto.FLOAT, [1, 10, 1, 1], w.ravel()),
        helper.make_tensor("T", TensorProto.FLOAT, [1, 1, 30, 30], T.ravel()),
        helper.make_tensor("E", TensorProto.FLOAT, [1, 10, 1, 1], E.ravel()),
    ]
    graph = helper.make_graph(
        nodes, "t252",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return OUT


if __name__ == "__main__":
    path = build()
    sys.path.insert(0, ROOT + "/scripts")
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(path, TASK)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.2f}")
    assert wrong == 0
    ref = ROOT + "/best_solution/runs/53581199/models/task252.onnx"
    ok, agree, total = equivalent(path, ref, TASK, n=800)
    print(f"equivalent ok={ok} agree={agree}/{total}")
