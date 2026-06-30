#!/usr/bin/env python3
"""Task 283 minimal rebuild: recolor solid 5-rectangles by local role.

Rule (verified 265/265 in numpy AND in onnxruntime): every cell of colour 5 is
recoloured by the shape of its 3x3 neighbourhood within its block -- corner -> 1,
edge -> 4, interior -> 2 -- and every non-5 cell stays 0.  Equivalently, on the
channel-5 presence plane, among 5-centred cells the count of present orthogonal
neighbours selects the class (2 -> corner/1, 3 -> edge/4, 4 -> interior/2), and the
background (output colour 0) is exactly the cells whose input colour is 0
(channel 0 == 1).

Current public model: a single Conv, weight (10,10,3,3)=900 + bias(10)=10 -> 910.

This rebuild SHORTENS THE BIAS from a length-10 vector to length 5.

Why bias is unavoidable here: edge (orth-count 3) and interior (orth-count 4) are
NOT linearly separable from the rest without a constant offset -- a single linear
threshold cannot isolate the middle count value -- so a bias-free Conv is
impossible (verified: edge/interior stay non-separable even when the Conv reads
both input channels 0 and 5, with or without an inside-grid indicator).

Why length 5 suffices: ONNX-Runtime applies Conv bias B[i] to output channel i and
gives no bias to channels with index >= len(B).  The only active output colours are
{0,1,2,4}; the highest is 4, so a bias vector of length 5 (indices 0..4) covers
every channel that needs an offset.  Channels 5..9 have all-zero weight, so their
pre-activation is 0 -> not > 0 -> they stay off with no bias at all (channel 3 is
likewise zero-weight with bias 0).  Each active channel's integer weight + own bias
was found by a margin perceptron (asymmetric: target score >= +1, non-target <= 0;
guaranteed-convergent since the per-channel classes are separable with bias).  The
Conv reads input channels 0 and 5 (its weight spans all 10 input channels anyway --
shape fixed at Cin=10, free): channel 0 off the channel-0 centre tap (background),
channels 1/4/2 off the channel-5 neighbour pattern.  Outside the grid the padding is
all zero -> every score is bias <= 0 (or 0), so the pad region stays off.

Graph (opset 12, ir_version 8):
  out = Conv(input, W, B)   W (10,10,3,3)=900 params, B (5,)=5 params, pads=[1,1,1,1]
Cost = 0 mem + 905 params = 905  (beats 910 by 5, ~+0.0055 pts).
"""
import sys
import json
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task283.onnx"
TASK = 283

# Per active output colour: (ch0 3x3 taps, ch5 3x3 taps, own bias).  score = taps . window + bias;
# output channel c fires iff score > 0.  Integer solution from a per-channel margin perceptron.
KERNELS = {
    0: ([0, 0, -1, 0, 5, 1, -1, 2, -1], [-1, -1, 0, 1, -3, 0, 1, 0, 2], -2),
    1: ([0, 0, -1, 0, -5, 1, -1, 1, 1], [-5, -1, -4, -2, 11, -1, -5, -1, -4], -2),
    2: ([-2, -3, -1, -1, -2, -1, -1, -1, 0], [1, 1, 0, 0, 0, 0, 1, 1, 1], -4),
    4: ([4, -5, 3, -5, -3, -7, 4, -4, 3], [-4, 7, -4, 7, 0, 6, -4, 7, -4], -11),
}
BIAS_LEN = 5  # covers output channels 0..4 (highest active colour is 4)


def make_weight_bias():
    W = np.zeros((10, 10, 3, 3), np.float32)
    B = np.zeros(BIAS_LEN, np.float32)
    for color, (w0, w5, b) in KERNELS.items():
        W[color, 0] = np.array(w0, np.float32).reshape(3, 3)
        W[color, 5] = np.array(w5, np.float32).reshape(3, 3)
        B[color] = b
    return W, B


def verify_numpy():
    """Pure-numpy simulation of the (length-5 bias) Conv on every example."""
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    W, B = make_weight_bias()
    bias10 = np.zeros(10, np.float32)
    bias10[:BIAS_LEN] = B          # channels 5..9 get no bias
    exs = task["train"] + task["test"] + task["arc-gen"]
    bad = 0
    for ex in exs:
        g = np.array(ex["input"])
        H, Wd = g.shape
        x = np.zeros((10, 32, 32), np.float32)        # zero-padded by 1 each side
        for r in range(H):
            for c in range(Wd):
                x[g[r, c], r + 1, c + 1] = 1.0
        exp = np.zeros((10, 30, 30), bool)
        o = np.array(ex["output"])
        for r in range(o.shape[0]):
            for c in range(o.shape[1]):
                exp[o[r, c], r, c] = True
        pred = np.zeros((10, 30, 30), bool)
        for color in range(10):
            if not np.any(W[color]) and bias10[color] == 0:
                continue
            for r in range(30):
                for c in range(30):
                    sc = (W[color] * x[:, r:r + 3, c:c + 3]).sum() + bias10[color]
                    pred[color, r, c] = sc > 0
        if not np.array_equal(pred, exp):
            bad += 1
    print(f"numpy sim: {bad} wrong of {len(exs)}")
    return bad == 0


def build():
    W, B = make_weight_bias()
    nodes = [
        helper.make_node("Conv", ["input", "W", "B"], ["output"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "B"),
    ]
    graph = helper.make_graph(
        nodes, "t283_recolor",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    assert verify_numpy(), "numpy simulation failed"
    build()
    verify()
