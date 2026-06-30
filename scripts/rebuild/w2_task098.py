#!/usr/bin/env python3
"""Task 098 minimal rebuild: hollow out filled rectangles.

Rule (verified 266/266 in numpy): a non-zero cell keeps its color unless its
full 3x3 neighborhood (all 8 neighbors, in-bounds) is the same color, in which
case it becomes 0. Equivalently, interior cells of solid same-color rectangles
are erased; border cells survive. Grid edges count as non-matching (zero-pad),
so cells on the grid boundary always survive.

The current public model is a single dense Conv W(10,10,3,3)+B(10) = 910 params,
zero intermediate memory. To beat it we must stay a SINGLE node (any 2-node
design needs a full-spatial (1,>=1,30,30) intermediate, >=900 bytes, which alone
blows the budget). A single Conv cannot be grouped (channel 0 needs all colored
input channels) nor use a smaller kernel (interior detection needs 3x3). The
only lever is the 10-element bias.

Key result: the bias can be DROPPED. With integer weights and NO bias:
  - colored channels k=1..9: discrete Laplacian on their own channel,
      center = +8, 8-ring = -1.  value_k = 8 - (same-color neighbor count).
      value_k > 0 iff cell is color k AND not fully surrounded (border) -> keeps
      color; interior gives 8-8=0 (not >0) -> erased.
  - channel 0 (dense over all 10 input channels):
      ch0 center weight  = +1   (background center -> fire)
      ch0 ring  weight   =  0
      colored center wt  = -7    (j=1..9)
      colored ring  wt   = +1    (j=1..9)
      value_0 = ch0_center - 7*colored_center + (colored neighbor count).
      bg cell: +1 + colored_ring(0..8) > 0 -> fire (output color 0).
      interior color cell: 0 - 7 + 8 = +1 > 0 -> fire (cell hollowed to 0).
      border color cell: 0 - 7 + (<=7) <= 0 -> off (cell keeps its color).
      outside grid: all input channels 0 -> value 0 (not >0) -> off (pad clean).

So a single Conv W(10,10,3,3) with NO bias = 900 params, 0 memory, cost 900,
beating the 910 baseline. (Like the baseline dense conv, channel 0 thresholds
the total colored-ring count rather than per-color monochromaticity; the only
configuration that could differ is a colored cell fully surrounded by 8 colored
cells of MIXED colors, which occurs in 0/266 examples and is structurally
impossible here since shapes are separated rectangles -- same assumption the
910 baseline relies on.)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task098.onnx"
TASK = 98


def make_weight():
    W = np.zeros((10, 10, 3, 3), np.float32)
    center = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], np.float32)
    ring = np.ones((3, 3), np.float32) - center
    # colored channels k=1..9: Laplacian on own channel
    lap = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.float32)
    for k in range(1, 10):
        W[k, k] = lap
    # channel 0: ch0 center +1; colored channels center -7, ring +1
    W[0, 0] = center  # +1 center, 0 ring
    for j in range(1, 10):
        W[0, j] = (-7.0) * center + 1.0 * ring
    return W


def build():
    W = make_weight()
    init = [numpy_helper.from_array(W, "W")]
    nodes = [
        helper.make_node("Conv", ["input", "W"], ["output"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "t098_hollow",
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
    W = make_weight()

    def onehot(g):
        g = np.array(g)
        H, Wd = g.shape
        x = np.zeros((10, 30, 30), np.float32)
        for r in range(H):
            for c in range(Wd):
                x[g[r, c], r, c] = 1
        return x, H, Wd

    def conv(x):
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        out = np.zeros((10, 30, 30), np.float32)
        for ko in range(10):
            acc = np.zeros((30, 30), np.float32)
            for j in range(10):
                for dr in range(3):
                    for dc in range(3):
                        acc += W[ko, j, dr, dc] * xp[j, dr:dr + 30, dc:dc + 30]
            out[ko] = acc
        return out

    total = bad = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            total += 1
            x, H, Wd = onehot(ex["input"])
            pred = conv(x) > 0
            eg = np.array(ex["output"])
            exp = np.zeros((10, 30, 30), bool)
            for r in range(H):
                for c in range(Wd):
                    exp[eg[r, c], r, c] = True
            if not np.array_equal(pred, exp):
                bad += 1
    print(f"numpy: {total - bad}/{total} exact")
    return bad == 0


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    ref = f"{ROOT}/best_solution/runs/53586304/models/task{TASK:03d}.onnx"
    ok, agree, total = equivalent(OUT, ref, TASK, n=2000)
    print(f"equiv vs current ok={ok} agree={agree}/{total}")
    return wrong, mem, params, points


if __name__ == "__main__":
    assert verify_numpy(), "numpy simulation failed"
    build()
    verify()
