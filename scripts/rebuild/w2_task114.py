#!/usr/bin/env python3
"""Task 114 minimal rebuild: 1-pixel "edge-replication frame".

Rule (verified 266/266 in numpy on train+test+arc-gen):
  Output is (H+2)x(W+2). The HxW input is placed at the center
  (rows 1..H, cols 1..W). Each edge of the input is replicated one step
  outward: top row -> output row 0 (cols 1..W), bottom row -> row H+1,
  left col -> col 0 (rows 1..H), right col -> col W+1. The four corners
  of the output are color 0 (channel 0). Colors are preserved (the map is
  per-color / nearest-source-cell), and 0 is a regular color (input cells
  can be 0, e.g. the centre of 3x3 grids).

Why a single Conv, and why it is the param floor:
  The transformation is local and shift-invariant (the grid boundary is
  detected locally as real-cell-vs-zero-padding), so it generalises to any
  H,W and any palette. A plus-shaped (centre + 4 arm) depthwise kernel
  would route the correct source cell to each output cell, but at interior
  cells the 4 arm taps also read neighbouring (wrong-colour) input cells,
  lighting up extra channels. They are cancelled with a uniform
  cross-channel subtraction: every output channel subtracts a multiple of
  the sum of all input one-hots in the receptive field, while the own
  channel is boosted. This requires a *dense* (10,10,3,3) kernel; grouping
  or channel reduction breaks the global cancellation, and any multi-node
  split produces a full-grid 10-channel intermediate (>=9000 bytes) which
  is far worse than 900 dense params with zero intermediate memory.

Kernel (taps over a 3x3 window, pads=[2,2,0,0] = top=2,left=2,bottom=0,right=0):
  arms = (2,1),(0,1),(1,2),(1,0)   corners = (0,0),(0,2),(2,0),(2,2)
  own channel  (o==v): centre 9, arms 1
  cross channel(o!=v): centre -8, arms -2
  channel 0 additionally: +1 on the four corner taps over every input
    channel (so the output-grid corners fire as colour 0).

Graph (opset 12, ir_version 8):  input -> Conv(W[10,10,3,3]) -> Greater -> output
  Conv weight = 900 params (the only initializer besides the FREE-ish zero
  threshold). Output is produced by Greater(conv, 0) as BOOL, which the
  harness thresholds at >0; the bool output tensor is FREE. There are no
  named intermediates with static cost beyond the conv result feeding the
  comparison -- but to keep memory at zero we fold the >0 into the Conv by
  emitting the Conv directly as the graph output (harness already does >0).

Cost: mem 0 + params 900 = 900  (~18.20 pts, vs current 1249 / 17.87).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task114.onnx"
TASK = 114

ARMS = [(2, 1), (0, 1), (1, 2), (1, 0)]
CORNERS = [(0, 0), (0, 2), (2, 0), (2, 2)]


def make_weight():
    W = np.zeros((10, 10, 3, 3), np.float32)
    for v in range(10):
        W[v, v, 1, 1] = 9.0
        for (ki, kj) in ARMS:
            W[v, v, ki, kj] = 1.0
    for o in range(10):
        for v in range(10):
            if o == v:
                continue
            W[o, v, 1, 1] = -8.0
            for (ki, kj) in ARMS:
                W[o, v, ki, kj] = -2.0
    for v in range(10):
        for (ki, kj) in CORNERS:
            W[0, v, ki, kj] = 1.0
    return W


def build():
    W = make_weight()
    init = [
        numpy_helper.from_array(W, "W"),
    ]
    nodes = [
        # pads order = [x1_begin, x2_begin, x1_end, x2_end] = [top,left,bottom,right]
        helper.make_node("Conv", ["input", "W"], ["output"],
                         kernel_shape=[3, 3], pads=[2, 2, 0, 0]),
    ]
    graph = helper.make_graph(
        nodes, "t114_edge_frame",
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


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    W = make_weight()

    def onehot(g):
        g = np.array(g)
        H, Wd = g.shape
        x = np.zeros((10, 30, 30), np.float32)
        for r in range(H):
            for c in range(Wd):
                x[g[r, c], r, c] = 1.0
        return x

    def expected(ex):
        og = np.array(ex["output"])
        Ho, Wo = og.shape
        e = np.zeros((10, 30, 30), bool)
        for r in range(Ho):
            for c in range(Wo):
                e[og[r, c], r, c] = True
        return e

    bad = total = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            total += 1
            x = onehot(ex["input"])
            xp = np.pad(x, ((0, 0), (2, 0), (2, 0)))  # top=2,left=2
            Ho = xp.shape[1] - 2
            Wo = xp.shape[2] - 2
            o = np.zeros((10, Ho, Wo), np.float32)
            for rr in range(Ho):
                for cc in range(Wo):
                    o[:, rr, cc] = np.einsum(
                        "ovkl,vkl->o", W, xp[:, rr:rr + 3, cc:cc + 3])
            pred = np.zeros((10, 30, 30), bool)
            pred[:, :Ho, :Wo] = o > 0
            if not np.array_equal(pred, expected(ex)):
                bad += 1
    print(f"numpy sim: {total - bad}/{total} exact")
    return bad == 0


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    assert verify_numpy(), "numpy simulation failed"
    build()
    verify()
