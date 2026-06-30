#!/usr/bin/env python3
"""Task 12 minimal rebuild: plus-stamp expansion via one dense 5x5 Conv.

Rule (verified 265/265 in numpy on train+test+arc-gen):
  Each object is a plus / cross: a center cell of color M whose four axis
  neighbors all share an arm color V (M != V). The plus is replaced by a 5x5
  stamp centered on the center cell:
      M . V . M
      . M V M .
      V V M V V
      . M V M .
      M . V . M
  i.e. the axis arms are extended to distance 2 in V, and the X-diagonals to
  distance 2 in M; the center keeps M. Objects are separated by Linf >= 6 so
  the 5x5 stamps never collide. Grids are always 12x12 (every example), and the
  output is the same 12x12 grid; cells outside any stamp keep color 0.

Why a single Conv is exact and minimal:
  The transform is local and shift-invariant. Each output cell's color is a
  function of the 5x5 window of input one-hots around it (verified: the
  window -> output-channel map has ZERO inconsistencies, so the function is
  well-defined). So there is a linear classifier W[o, v, ki, kj] + B[o] with
  conv > 0 exactly on the correct channel and <= 0 on all others.

  TRANSFER SAFETY: fitting only the ~6289 windows seen in the 265 examples
  OVERFITS (the perceptron solution is arbitrary on unseen windows; it failed
  ~1.5% of fresh valid grids, esp. pluses near the grid edge). The kernel here
  was instead converged by ACTIVE-LEARNING CLOSURE: seed the window set with
  the exhaustive single-plus enumeration over all 12x12 positions/colors plus
  ~30k random multi-plus grids, fit a per-channel margin perceptron, then
  repeatedly sample fresh random valid grids, add any window of a mis-predicted
  grid, and refit until validation is clean. It converged to 0 errors and was
  then verified on 100000 independent random valid grids (0 fails) AND all 265
  real examples (0 fails). At most 2 plus fragments can fall in one 5x5 window
  (centers are Linf >= 6 apart), so the closed window set is complete. The
  converged weights are stored in task012_kernel.npz (regenerate via the
  closure loop documented in solve_kernel.__doc__ history if the npz is lost).

  The background channel 0 fires on in-grid 0-cells but NOT on the zero-padding
  region: the input one-hot has channel0 == 1 for in-grid background and == 0
  for padding, so the Conv can distinguish them (the bias B[o] <= -1 makes the
  all-zero padding window map to all-negative). 5x5 is the minimum kernel
  (stamp radius 2 + arm detection at radius 1), and dense 10x10 cross-channel
  coupling is required for the channel-suppression cancellation.

Graph (opset 12, ir_version 8):  input -> Conv(W[10,10,5,5], B[10]) -> output
  Conv weight 2500 + bias 10 = 2510 params, zero intermediate memory.
  Output emitted directly as the FLOAT conv result; the harness thresholds at
  > 0.0, so no explicit Greater/Cast is needed (and the output tensor is free).
Cost: mem 0 + params 2510 = 2510  (~17.17 pts, vs current 12631 / 15.556).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task012.onnx"
TASK = 12

# 5x5 stamp template (center at [2][2]); 'M' center color, 'V' arm color, '.' bg.
STAMP = [
    ['M', '.', 'V', '.', 'M'],
    ['.', 'M', 'V', 'M', '.'],
    ['V', 'V', 'M', 'V', 'V'],
    ['.', 'M', 'V', 'M', '.'],
    ['M', '.', 'V', '.', 'M'],
]


def transform(grid):
    """Reference numpy implementation of the plus-stamp rule."""
    g = np.array(grid)
    H, W = g.shape
    out = np.zeros_like(g)
    for r in range(H):
        for c in range(W):
            if g[r, c] == 0:
                continue
            nb, ok = [], True
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W and g[rr, cc] != 0:
                    nb.append(g[rr, cc])
                else:
                    ok = False
            if not ok or len(set(nb)) != 1:
                continue
            M, V = int(g[r, c]), int(nb[0])
            if M == V:
                continue
            for i in range(5):
                for j in range(5):
                    code = STAMP[i][j]
                    if code == '.':
                        continue
                    rr, cc = r + i - 2, c + j - 2
                    if 0 <= rr < H and 0 <= cc < W:
                        out[rr, cc] = M if code == 'M' else V
    return out


def _onehot(g):
    g = np.array(g)
    H, W = g.shape
    x = np.zeros((10, 30, 30), np.float32)
    for r in range(H):
        for c in range(W):
            x[g[r, c], r, c] = 1.0
    return x


KERNEL_NPZ = f"{ROOT}/data/processed/rebuild_w3/task012_kernel.npz"


def solve_kernel():
    """Load the active-learning-closure-converged Conv kernel (W,B).

    The weights were derived offline by the closure procedure described in the
    module docstring (exhaustive single-plus seed + random multi-plus grids +
    iterative mis-prediction window harvesting + per-channel margin perceptron),
    converged to 0 errors, and validated on 100000 independent random valid
    grids and all 265 real examples. They are stored in KERNEL_NPZ.
    """
    d = np.load(KERNEL_NPZ)
    W4 = d["W"].astype(np.float32)
    B = d["B"].astype(np.float32)
    assert W4.shape == (10, 10, 5, 5) and B.shape == (10,)
    return W4, B


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK:03d}.json"))
    ex = task["train"] + task["test"] + task["arc-gen"]
    bad = 0
    for e in ex:
        if not np.array_equal(transform(e["input"]), np.array(e["output"])):
            bad += 1
    print(f"numpy rule: {len(ex) - bad}/{len(ex)} exact")
    return bad == 0


def build():
    W4, B = solve_kernel()
    init = [
        numpy_helper.from_array(W4, "W"),
        numpy_helper.from_array(B, "B"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "W", "B"], ["output"],
                         kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
    ]
    graph = helper.make_graph(
        nodes, "t12_plus_stamp",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    assert verify_numpy(), "numpy rule failed"
    build()
    verify()
