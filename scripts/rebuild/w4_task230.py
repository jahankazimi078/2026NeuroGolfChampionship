#!/usr/bin/env python3
"""Task 230 minimal rebuild: 2x2 color-5 blocks get diagonal corner markers.

Rule (verified 266/266 in numpy): the input contains isolated 2x2 blocks of
color 5 (input only ever uses colors 0 and 5). For each block with top-left
cell (r,c) the output keeps the block and adds four markers at the OUTER
diagonal of each block corner:
    1 at (r-1, c-1)   2 at (r-1, c+2)
    3 at (r+2, c-1)   4 at (r+2, c+2)
markers that would fall outside the grid are dropped. Everything else is
background (color 0). Equivalently the output color of every cell is a
function of the 3x3 neighbourhood of the background mask (input channel 0):
all 38 distinct 3x3 windows map to a unique output color, and each output
color is linearly separable from that window -> a single thresholded Conv.

Graph (opset 12), 1 node, 460 params, 0 intermediate bytes:
  output = Conv(input, W[10,5,3,3], B[10], group=2, pads=1)   (raw fp32)
The harness thresholds output > 0.0, so the raw Conv scores directly: exactly
one channel is > 0 per in-grid cell, all channels <= 0 in the pad region.

group=2 splits channels into {in,out 0..4} and {in,out 5..9}. Output channels
0..4 (background + markers 1..4) read input channel 0 (the only signal channel
in group 0, since inputs 1..4 are always empty); output channel 5 is the
identity of input channel 5; channels 6..9 are always zero. The grouped weight
is (10,5,3,3)=450 params instead of dense (10,10,3,3)=900, plus a 10-element
bias holding the per-channel thresholds.
"""
import sys
import json
import itertools
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task230.onnx"
TASK = 230


def derive_weights():
    d = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    wins = {}
    for k in d:
        for ex in d[k]:
            i = np.array(ex["input"]); o = np.array(ex["output"])
            H, W = i.shape
            P = np.pad((i == 0).astype(float), 1)
            for a in range(H):
                for b in range(W):
                    wins[tuple(P[a:a + 3, b:b + 3].ravel())] = o[a, b]
    # Pad-safety: any cell whose own background bit (window center) is 0 is a
    # 5-cell or padding and must NOT fire channels 0..4. Training never shows an
    # all-empty 3x3 window, so add every center-0 window as an explicit negative
    # (sentinel 9) to gate channels 0..4 on the cell being in-grid background.
    for bits in itertools.product([0.0, 1.0], repeat=9):
        if bits[4] == 0.0 and bits not in wins:
            wins[bits] = 9
    X = np.array([list(w) for w in wins], np.float64)
    y = np.array([wins[w] for w in wins])
    A = np.hstack([X, np.ones((len(X), 1))])

    def perceptron(t, iters=2000000):
        w = np.zeros(A.shape[1])
        for _ in range(iters):
            err = 0
            for k in range(len(A)):
                if (1.0 if A[k] @ w > 0 else -1.0) != t[k]:
                    w += t[k] * A[k]; err += 1
            if err == 0:
                return w
        raise RuntimeError("not separable")

    Wfull = np.zeros((10, 5, 3, 3), np.float32)
    B = np.zeros(10, np.float32)
    for oc in range(5):
        w = perceptron(np.where(y == oc, 1.0, -1.0))
        Wfull[oc, 0] = w[:9].reshape(3, 3)
        B[oc] = w[9]
    Wfull[5, 0, 1, 1] = 1.0
    return Wfull, B


def build():
    Wfull, B = derive_weights()
    init = [
        numpy_helper.from_array(Wfull, "conv_weight"),
        numpy_helper.from_array(B, "conv_bias"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "conv_weight", "conv_bias"],
                         ["output"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         group=2),
    ]
    graph = helper.make_graph(
        nodes, "t230_block_markers",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
