#!/usr/bin/env python3
"""Task 322 minimal rebuild: downward color fill on a 3x3 grid.

Rule (verified 266/266 in numpy): every grid is exactly 3x3 and each column has at
most one nonzero pixel. Each nonzero pixel propagates its color straight down to
the bottom of its column; cells above the (single) nonzero stay 0. With <=1
nonzero per column this is exactly: out[r,col] = the nonzero value at-or-above r in
that column, else 0.

Single Conv (group=1) over the one-hot input, opset 12. The grid is one-hot, so
for color channel c the vertical cumulative sum down the column is 1 wherever
color c has appeared at-or-above the row (since each column has <=1 nonzero total).

  Conv weight W (10, 10, 3, 1), bias b (10), pads=[2,0,0,0], kernel (3,1).
  Output cell (oc, r, col) = b[oc] + sum_{k=0..2} sum_{ic} W[oc,ic,k,0]*in[ic, r-2+k, col]
  (taps k read input rows r-2, r-1, r; top-pad 2 supplies the rows above row 0).

  Color channel c>=1:  W[c,c,:,0]=1  -> cumsum of color c down the column.
  Presence guard (needed so colors don't bleed onto the rows just below the 3x3
  grid, and so nothing fires outside the grid): every output channel adds
  +B*P(r,col) and bias -B, where P = sum over ALL input channels at the *current*
  row (tap k=2). P=1 at a real grid cell, 0 in the zero-padded region. So inside
  the grid out=SIG (fires iff SIG>0); outside out=SIG-B<0 (never fires).

  Channel 0 must fire (output color 0) wherever no color reached the cell from
  above. SIG0 = 0.5 - M*cumsum_colors(r,col): uncovered -> 0.5>0; covered -> <0.

Params = 300 (weight) + 10 (bias) = 310. Zero intermediate memory (the output is
the only non-input tensor, which is free). Cost 310 vs current 867.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task322.onnx"
TASK = 322

M = 2.0   # color-coverage penalty for channel 0
B = 10.0  # presence guard magnitude


def _weights():
    W = np.zeros((10, 10, 3, 1), np.float32)
    b = np.zeros((10,), np.float32)
    # color channels: vertical cumsum of own one-hot channel
    for c in range(1, 10):
        W[c, c, :, 0] = 1.0
        for ic in range(10):          # presence (current row, all channels)
            W[c, ic, 2, 0] += B
        b[c] = -B
    # channel 0: fire iff no color reached this cell from above
    for c in range(1, 10):
        W[0, c, :, 0] += -M           # subtract color cumsum
    for ic in range(10):              # presence guard
        W[0, ic, 2, 0] += B
    b[0] = -B + 0.5
    return W, b


def build():
    W, b = _weights()
    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(b, "b"),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["input", "W", "b"], ["output"],
            kernel_shape=[3, 1], pads=[2, 0, 0, 0]),
    ]
    graph = helper.make_graph(
        nodes, "t322_filldown",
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
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK:03d}.json"))
    W, b = _weights()

    def onehot(g):
        x = np.zeros((10, 30, 30), np.float32)
        H, Wd = g.shape
        for r in range(H):
            for c in range(Wd):
                x[g[r, c], r, c] = 1.0
        return x

    def conv(x):
        xp = np.zeros((10, 32, 30), np.float32)
        xp[:, 2:, :] = x
        out = np.zeros((10, 30, 30), np.float32)
        for oc in range(10):
            for r in range(30):
                for col in range(30):
                    s = 0.0
                    for k in range(3):
                        s += float((W[oc, :, k, 0] * xp[:, r + k, col]).sum())
                    out[oc, r, col] = s + b[oc]
        return out

    bad = tot = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            gi = np.array(ex["input"])
            go = np.array(ex["output"])
            pred = conv(onehot(gi)) > 0.0
            exp = np.zeros((10, 30, 30), bool)
            H, Wd = go.shape
            for r in range(H):
                for col in range(Wd):
                    exp[go[r, col], r, col] = True
            tot += 1
            if not np.array_equal(pred, exp):
                bad += 1
    print(f"numpy sim: {bad} wrong of {tot}")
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
