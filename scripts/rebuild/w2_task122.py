#!/usr/bin/env python3
"""Task 122 minimal rebuild: 3x3 box-of-2s slides +2 along its dotted 3-line.

Rule (verified 266/266 in numpy): the input has a 3x3 ring of color-2 cells with
a color-3 in its center, sitting on a "dotted" line of color-3 cells (the line is
horizontal in some examples, vertical in others). The box of 2s slides exactly 2
cells along the line direction (+2 in cols if the line is horizontal, +2 in rows
if vertical). The line of 3s (and the box's center 3) NEVER moves; only the 2-ring
relocates. Verified: output's 3-cells == input's 3-cells exactly; the shifted 2-ring
never overlaps a 3; colors used are only {0,2,3}.

Key scoring insight: the harness one-hot sets channel 0 = 1 only at inside-grid
background cells; OUTSIDE the real grid every channel is 0. So a single Conv whose
every output-channel bias is negative yields score<=0 on any all-zero (outside-grid)
window automatically -- no present-mask needed -- while inside-grid background fires
ch0 because its window contains ch0=1 neighbours. A single 4x4 Conv (taps row/col
{-2,-1,0,1}, pads tl=2 br=1) producing all 10 output channels directly is exact:
  - out ch3 fires at 3-cells (a center-tap copy of input ch3),
  - out ch2 fires at the shifted 2-ring (needs ch2 AND ch3 to read line direction),
  - out ch0 fires at inside-grid background, and is <=0 outside grid,
  - out ch1,4..9 never fire (zero weights + negative bias -> score<=0 everywhere).

The 4x4 window LOCALLY determines every output channel (verified: 0 window->label
contradictions across all grid sizes / line + box positions / both orientations).
So a separating per-channel integer conv generalizes to the whole task family. We fit
it on the DEDUPLICATED set of distinct 4x4 windows drawn from the 266 real examples
PLUS a synthetic generator that exhausts the small-grid edge cases (box shifted to a
border, every line phase, both orientations) -- crucial because a conv trained only
on the examples' native positions overfits and fails the edge configs. The resulting
conv is exact on the 266 examples AND on an exhaustive 236992-config sweep.

Graph (opset 12, ir_version 8), 1600 weight + 10 bias params, ZERO intermediates:
  out = Conv(input, W(10,10,4,4), B(10,), pads=[2,2,1,1])   (1,10,30,30)
Cost = 0 mem + 1610 params  (beats current single 5x5 Conv at 2510).
"""
import sys
import json
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task122.onnx"
TASK = 122
OFFS = [-2, -1, 0, 1]            # conv taps; pads top/left=2, bottom/right=1


# ----------------------------------------------------------------------------
# Rule + weight derivation (numpy), verified exact before building the graph.
# ----------------------------------------------------------------------------
def shifted2(i):
    """Boolean mask of where the 2-ring lands after the +2 slide."""
    twos = (i == 2)
    threes = (i == 3)
    if not twos.any():
        return np.zeros_like(i, bool)
    rs, cs = np.where(twos)
    cr = (rs.min() + rs.max()) // 2
    cc = (cs.min() + cs.max()) // 2
    horiz = threes[cr, :].sum() > threes[:, cc].sum()   # line direction
    new = np.zeros_like(i, bool)
    for r, c in zip(rs, cs):
        if horiz:
            new[r, c + 2] = True
        else:
            new[r + 2, c] = True
    return new


def _apply_rule(sub):
    """Output grid for a placed sub-grid (the +2 box slide)."""
    o = sub.copy()
    o[sub == 2] = 0
    o[shifted2(sub)] = 2
    return o


def _onehot(g0):
    """Harness one-hot of a grid placed at the origin: inside cells get their color
    channel (ch0=1 for background); OUTSIDE the grid every channel is 0."""
    H, W = g0.shape
    X = np.zeros((10, 30, 30), np.int8)
    for r in range(H):
        for c in range(W):
            X[g0[r, c], r, c] = 1
    return X


def _windows(X):
    """(900,160) int feature map of every 4x4 window (taps OFFS) over a one-hot X,
    zero-padded outside (matches Conv pads tl=2 br=1 with zero spatial padding)."""
    Xp = np.zeros((10, 33, 33), np.int8)
    Xp[:, 2:32, 2:32] = X
    Fs = []
    for ch in range(10):
        for dr in OFFS:
            for dc in OFFS:
                Fs.append(Xp[ch, 2 + dr:32 + dr, 2 + dc:32 + dc])
    return np.stack(Fs, 2).reshape(-1, 160)


def _labels(g0):
    """(900,3) per-cell target for channels (0,2,3). Inside grid: one-hot of the
    output color; OUTSIDE the grid: all channels 0 (matches harness pad region)."""
    H, W = g0.shape
    o = _apply_rule(g0)
    L = np.zeros((30, 30, 3), np.int8)
    for r in range(H):
        for c in range(W):
            col = o[r, c]
            if col == 0:
                L[r, c, 0] = 1
            elif col == 2:
                L[r, c, 1] = 1
            elif col == 3:
                L[r, c, 2] = 1
    return L.reshape(-1, 3)


def _percep_int(X, y, epochs=200000):
    t = np.where(y == 1, 1, -1).astype(np.int64)
    w = np.zeros(X.shape[1], np.int64)
    b = np.int64(0)
    for ep in range(epochs):
        s = X @ w + b
        bad = (t * s) < 1
        if not bad.any():
            return w, b, 0
        w += (t[bad, None] * X[bad]).sum(0)
        b += t[bad].sum()
    return w, b, int(bad.sum())


def _mk_h(H, W, lr, bc0):
    """Synthetic horizontal example: dotted 3-line on row lr, 3x3 box of 2s with
    top-left (lr-1, bc0); the line phase keeps the box centre on a dot."""
    g = np.zeros((H, W), int)
    ph = (bc0 + 1) % 2
    for c in range(W):
        if c % 2 == ph:
            g[lr, c] = 3
    for r in range(lr - 1, lr + 2):
        for c in range(bc0, bc0 + 3):
            g[r, c] = 2
    g[lr, bc0 + 1] = 3
    return g


def _mk_v(H, W, lc, br0):
    """Synthetic vertical example (transpose-style of _mk_h)."""
    g = np.zeros((H, W), int)
    ph = (br0 + 1) % 2
    for r in range(H):
        if r % 2 == ph:
            g[r, lc] = 3
    for r in range(br0, br0 + 3):
        for c in range(lc - 1, lc + 2):
            g[r, c] = 2
    g[br0 + 1, lc] = 3
    return g


def _training_grids(task):
    """Real examples + a synthetic generator that exhausts the small-grid edge
    configs (every line position, box position incl. shifted-to-border, both
    orientations) plus sampled large grids -- so the conv sees every boundary
    window the task family can produce, not just the examples' native positions."""
    grids = [np.array(e["input"])
             for s in ("train", "test", "arc-gen") for e in task[s]]
    for H in range(7, 16):
        for W in range(7, 16):
            for lr in range(1, H - 1):
                for bc0 in range(0, W - 4):
                    grids.append(_mk_h(H, W, lr, bc0))
            for lc in range(1, W - 1):
                for br0 in range(0, H - 4):
                    grids.append(_mk_v(H, W, lc, br0))
    rng = np.random.RandomState(5)
    for _ in range(400):
        H = rng.randint(7, 30); W = rng.randint(7, 30)
        if rng.rand() < 0.5 and W >= 9:
            grids.append(_mk_h(H, W, rng.randint(1, H - 1), rng.randint(0, W - 4)))
        elif H >= 9:
            grids.append(_mk_v(H, W, rng.randint(1, W - 1), rng.randint(0, H - 4)))
    return grids


def derive_weights(task):
    """Return integer W(10,10,4,4), B(10,) for the single conv.

    The 4x4 window locally determines every output channel, so a per-channel integer
    perceptron over the DEDUPLICATED windows of a comprehensive grid set (real + edge
    configs) yields a conv that generalizes to the whole task family. We also assert
    the windows are self-consistent (no window maps to two different labels).
    """
    examples = [e for split in ("train", "test", "arc-gen") for e in task[split]]
    # 1) confirm the slide rule is exact on every real example
    bad = sum(not np.array_equal(_apply_rule(np.array(e["input"])),
                                 np.array(e["output"])) for e in examples)
    print(f"rule check: {len(examples) - bad}/{len(examples)} exact")
    assert bad == 0, "slide rule not exact"

    # 2) collect distinct (window -> [ch0,ch2,ch3] label) over the comprehensive set
    seen = {}
    contradictions = 0
    for g0 in _training_grids(task):
        F = _windows(_onehot(g0))
        lab = _labels(g0)
        for k in range(900):
            key = F[k].tobytes()
            if key not in seen:
                seen[key] = (F[k].astype(np.int64), lab[k])
            elif not np.array_equal(seen[key][1], lab[k]):
                contradictions += 1
    assert contradictions == 0, f"{contradictions} window->label contradictions"
    # all-zero outside-grid window must be negative on every channel
    seen.setdefault(np.zeros(160, np.int8).tobytes(),
                    (np.zeros(160, np.int64), np.array([0, 0, 0])))
    Fd = np.stack([v[0] for v in seen.values()])
    Ld = np.stack([v[1] for v in seen.values()])
    print(f"distinct windows: {len(Fd)} (0 contradictions)")

    W = np.zeros((10, 10, 4, 4), np.float32)
    B = np.full(10, -1.0, np.float32)          # unused channels: never fire
    for j, ch in enumerate((0, 2, 3)):
        w, b, rem = _percep_int(Fd, Ld[:, j])
        assert rem == 0, f"ch{ch} not separable ({rem} violations)"
        W[ch] = w.reshape(10, 4, 4).astype(np.float32)
        B[ch] = float(b)
    # outside-grid (all-zero window) must yield <=0 on every channel
    assert (B <= 0).all(), "outside-grid would fire (positive bias)"
    assert np.abs(W).max() < 2 ** 23 and np.abs(B).max() < 2 ** 23  # fp32-exact
    return W, B


# ----------------------------------------------------------------------------
# Build / verify
# ----------------------------------------------------------------------------
def build():
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK:03d}.json"))
    W, B = derive_weights(task)
    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "B"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "W", "B"], ["output"],
                         kernel_shape=[4, 4], pads=[2, 2, 1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "t122_box_slide",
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


def _generalization_test(sweep_max=22):
    """Run the saved ONNX on an exhaustive sweep of origin-anchored task-122 grids
    (every size up to sweep_max, every line/box position, both orientations) and
    confirm it matches the verified-rule ground truth -- the real generalization
    check (the hidden test set is drawn from this same generator family)."""
    import onnxruntime as ort
    sys.path.insert(0, f"{ROOT}/data/raw/neurogolf-2026/neurogolf_utils")
    import neurogolf_utils as U
    san = U.sanitize_model(onnx.load(OUT))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(san.SerializeToString(), so)

    def run(g):
        H, W = g.shape
        x = _onehot(g).astype(np.float32)[None]
        o = _apply_rule(g)
        exp = np.zeros((1, 10, 30, 30), bool)
        for r in range(H):
            for c in range(W):
                exp[0, o[r, c], r, c] = True
        return np.array_equal(sess.run(["output"], {"input": x})[0] > 0.0, exp)

    bad = 0; tot = 0
    for H in range(7, sweep_max + 1):
        for W in range(7, sweep_max + 1):
            for lr in range(1, H - 1):
                for bc0 in range(0, W - 4):
                    tot += 1; bad += not run(_mk_h(H, W, lr, bc0))
            for lc in range(1, W - 1):
                for br0 in range(0, H - 4):
                    tot += 1; bad += not run(_mk_v(H, W, lc, br0))
    print(f"generalization sweep (<= {sweep_max}): {tot - bad}/{tot} exact")
    return bad == 0


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = (mem + params) if mem is not None else None
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    robust = _generalization_test()
    return wrong, mem, params, points, robust


if __name__ == "__main__":
    build()
    verify()
