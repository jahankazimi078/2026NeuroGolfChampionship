#!/usr/bin/env python
"""task262 minimal ONNX rebuild (target cost 140, beats current 3770).

Rule (verified on all 11 examples): 3x3 grid, exactly one 5 per row (rest 0).
Output row r is uniformly colored by the 5's column: col0->2, col1->4, col2->3.

Key insight: a single Conv over the full 3-column view CANNOT solve this for ANY
kernel width.  For windows fully covering the grid, out(p,j) = B(j) + c[p-j+t]
(B from the grid-indicator x0+x5, c = a-b on x5).  The middle color needs
c[t+1]-c[t] >= 1 (j=0) AND c[t]-c[t+1] >= 1 (j=1) -- a hard contradiction.
Partial-view variants (k=2..7, all alignments) were shown infeasible numerically.

Workaround: drop column 2 from the view.  Classes on (x0,x5) over cols {0,1}:
  5@0 -> x5=(1,0) x0=(0,1);  5@1 -> x5=(0,1) x0=(1,0);  5@2 -> x5=(0,0) x0=(1,1)
All distinct (and distinct from the all-zero empty row), and no class is a
translate of another, so a width-4 conv with pads (left=2) can paint columns
0..2 with per-j kernel taps.  Kernels found by exhaustive integer search.

Graph (opset 13):
  input (1,10,30,30) f32
   -> Slice(starts=[0,0,0], ends=[10,3,2], axes=[1,2,3], steps=[5,1,1])   12 params
      => (1,2,3,2) f32 intermediate = 48 bytes   [ch0 = x0 plane, ch1 = x5 plane]
   -> Conv W(10,2,1,4), pads=(0,2,27,29)  => output (1,10,30,30) f32      80 params
Cost = 48 mem + 92 params = 140.
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w1/task262.onnx'

# per-color kernels over taps k=0..3 (tap k reads input col u = j-2+k)
# A on x5 (sliced ch1), B on x0 (sliced ch0); from exhaustive search in [-3,3]^8
KERNELS = {  # color: (A, B)
    2: ([0, 3, -1, 0], [-3, 1, -2, 2]),   # 5 at col 0
    4: ([0, 1, 1, 2], [0, 0, -1, -1]),    # 5 at col 1
    3: ([-1, 0, -1, 0], [0, 1, 0, 1]),    # 5 at col 2
}


def build():
    W = np.zeros((10, 2, 1, 4), np.float32)
    for color, (A, B) in KERNELS.items():
        W[color, 0, 0, :] = B   # sliced channel 0 = x0
        W[color, 1, 0, :] = A   # sliced channel 1 = x5
    nodes = [
        helper.make_node('Slice', ['input', 'st', 'en', 'ax', 'sp'], ['s']),
        helper.make_node('Conv', ['s', 'W'], ['output'],
                         pads=[0, 2, 27, 29], kernel_shape=[1, 4]),
    ]
    inits = [
        helper.make_tensor('st', TensorProto.INT64, [3], [0, 0, 0]),
        helper.make_tensor('en', TensorProto.INT64, [3], [10, 3, 2]),
        helper.make_tensor('ax', TensorProto.INT64, [3], [1, 2, 3]),
        helper.make_tensor('sp', TensorProto.INT64, [3], [5, 1, 1]),
        helper.make_tensor('W', TensorProto.FLOAT, list(W.shape),
                           W.flatten().tolist()),
    ]
    graph = helper.make_graph(
        nodes, 'task262',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
        inits,
        value_info=[helper.make_tensor_value_info('s', TensorProto.FLOAT, [1, 2, 3, 2])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    """Pure-numpy simulation of the graph on every example."""
    import json
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task262.json'))
    W = np.zeros((10, 2, 4), np.float32)
    for color, (A, B) in KERNELS.items():
        W[color, 0, :] = B
        W[color, 1, :] = A
    bad = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            g = np.array(ex['input'])
            x = np.zeros((10, 30, 30), np.float32)
            for r in range(g.shape[0]):
                for c in range(g.shape[1]):
                    x[g[r, c], r, c] = 1
            s = x[::5, :3, :2]                      # (2,3,2): ch0=x0, ch1=x5
            sp = np.zeros((2, 30, 2 + 2 + 29))      # pads l=2 r=29, b=27 via range
            sp[:, :3, 2:4] = s
            out = np.zeros((10, 30, 30))
            for o in range(10):
                for r in range(30):
                    for j in range(30):
                        out[o, r, j] = (W[o, :, :] * sp[:, r, j:j + 4]).sum()
            pred = out > 0
            exp = np.zeros((10, 30, 30), bool)
            og = np.array(ex['output'])
            for r in range(og.shape[0]):
                for c in range(og.shape[1]):
                    exp[og[r, c], r, c] = True
            # harness semantics: inside expected grid exactly the color channel >0,
            # everywhere else all channels <= 0
            if not np.array_equal(pred, exp):
                bad += 1
    print(f'numpy sim: {bad} wrong of '
          f'{sum(len(task[s]) for s in ("train", "test", "arc-gen"))}')
    return bad == 0


def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, 262)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={mem + params} points={points:.4f}')
    assert wrong == 0
    ref = f'{ROOT}/best_solution/runs/53581199/models/task262.onnx'
    if os.path.exists(ref):
        ok, agree, total = equivalent(OUT, ref, 262, n=800)
        print(f'equivalent vs current: ok={ok} agree={agree}/{total}')


if __name__ == '__main__':
    main()
