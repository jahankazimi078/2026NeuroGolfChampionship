#!/usr/bin/env python
"""task266 minimal ONNX rebuild (target cost ~322, beats current 910).

Rule (verified 20/20 in numpy on train+test+arc-gen): every input is a 3x5 grid
with colors {0,2} and exactly one 2 at (r,c). The 2 is removed and spawns four
diagonal dots, clipped to the 3x5 grid:
  UL=(r-1,c-1)=3,  UR=(r-1,c+1)=6,  DL=(r+1,c-1)=8,  DR=(r+1,c+1)=7.

Golf insight: the transform depends only on input channels 0 (background) and 2
(the dot). The current 910-param model is a full Conv(10,10,3,3)+B reading all 10
input channels. We instead Slice channels [0,2] over the 3x5 grid window
(rows 0:3, cols 0:5) into a tiny slab (1,2,3,5) and run a single Conv(10,2,3,3)+B.

Single-Conv construction (cross-correlation, opset 12):
  Let p0 = sliced ch0 (==0 indicator), p2 = sliced ch1 (==2 indicator).
  Spawn channel k at target (i,j):  out[k] = p2[diag-corner-tap] + p0[center] - 1.5
    valid spawn  : 1 + 1 - 1.5 =  0.5 > 0
    off-grid leak: 1 + 0 - 1.5 = -0.5 <= 0   (target outside 3x5 -> p0 center = 0)
    non-spawn bg : 0 + 1 - 1.5 = -0.5 <= 0
  Background channel 0:  out[0] = (p0+p2)[center] - sum(p2 at 4 diag corners)
    in-grid bg cell: 1 - 0 = 1 > 0  (also the removed-2 cell: p2 center = 1)
    spawn cell     : 1 - 1 = 0 <= 0
    outside grid   : 0
  Top/left off-grid spawns are killed by Conv's implicit zero padding; the -1.5
  bias kills the bottom/right (row 3 / col 5) leaks via the in-grid p0 center test.

Graph (opset 12, ir_version 8):
  Slice(input, ch[0:3:2], H[0:3], W[0:5]) -> slab (1,2,3,5) f32  (120 B mem)
  Conv(slab, W(10,2,3,3), B(10), pads=[1,1,28,26]) -> output (1,10,30,30)
Cost = 120 mem + (12 slice + 180 W + 10 B) params = 322.
"""
import sys
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w2/task266.onnx'
TASK = 266

# spawn taps (u,v) in the 3x3 kernel, mapping diagonal SOURCE -> target color channel
SPAWN = {3: (2, 2), 6: (2, 0), 8: (0, 2), 7: (0, 0)}


def make_weights():
    W = np.zeros((10, 2, 3, 3), np.float32)
    B = np.zeros((10,), np.float32)
    # slab channel 0 = p0 (input ch0, ==0 indicator); slab channel 1 = p2 (input ch2)
    for k, (u, v) in SPAWN.items():
        W[k, 1, u, v] = 1.0   # p2 at diagonal corner
        W[k, 0, 1, 1] = 1.0   # p0 at center (target must be in-grid)
        B[k] = -1.5
    # background channel 0: present(center) - spawns(corners)
    W[0, 0, 1, 1] = 1.0       # p0 center
    W[0, 1, 1, 1] = 1.0       # p2 center (the removed-2 cell -> bg)
    W[0, 1, 0, 0] = -1.0
    W[0, 1, 0, 2] = -1.0
    W[0, 1, 2, 0] = -1.0
    W[0, 1, 2, 2] = -1.0
    return W, B


def build():
    W, B = make_weights()
    nodes = [
        helper.make_node('Slice', ['input', 'st', 'en', 'ax', 'sp'], ['slab']),
        helper.make_node('Conv', ['slab', 'W', 'B'], ['output'],
                         pads=[1, 1, 28, 26], kernel_shape=[3, 3]),
    ]
    inits = [
        # axes: channel(1), H(2), W(3); channels [0,2] via step 2
        helper.make_tensor('st', TensorProto.INT64, [3], [0, 0, 0]),
        helper.make_tensor('en', TensorProto.INT64, [3], [3, 3, 5]),
        helper.make_tensor('ax', TensorProto.INT64, [3], [1, 2, 3]),
        helper.make_tensor('sp', TensorProto.INT64, [3], [2, 1, 1]),
        numpy_helper.from_array(W, 'W'),
        numpy_helper.from_array(B, 'B'),
    ]
    graph = helper.make_graph(
        nodes, 'task266',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
        inits,
        value_info=[helper.make_tensor_value_info('slab', TensorProto.FLOAT, [1, 2, 3, 5])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    import json
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{TASK}.json'))
    W, B = make_weights()

    def slab(grid):
        g = np.array(grid)
        s = np.zeros((2, 3, 5), np.float32)
        s[0] = (g[:3, :5] == 0).astype(np.float32)
        s[1] = (g[:3, :5] == 2).astype(np.float32)
        return s

    def conv(s):
        padT, padL, padB, padR = 1, 1, 28, 26
        p = np.pad(s, ((0, 0), (padT, padB), (padL, padR)))
        Ho = p.shape[1] - 3 + 1
        Wo = p.shape[2] - 3 + 1
        out = np.zeros((10, Ho, Wo), np.float32)
        for k in range(10):
            acc = np.zeros((Ho, Wo), np.float32)
            for ch in range(2):
                for u in range(3):
                    for v in range(3):
                        if W[k, ch, u, v] != 0:
                            acc += W[k, ch, u, v] * p[ch, u:u + Ho, v:v + Wo]
            out[k] = acc + B[k]
        return out

    bad = 0
    tot = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            pred = conv(slab(ex['input'])) > 0
            og = np.array(ex['output'])
            exp = np.zeros((10, 30, 30), bool)
            for r in range(og.shape[0]):
                for c in range(og.shape[1]):
                    exp[og[r, c], r, c] = True
            tot += 1
            if not np.array_equal(pred, exp):
                bad += 1
    print(f'numpy sim: {bad} wrong of {tot}')
    return bad == 0


def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={None if mem is None else mem + params} points={points}')
    ref = f'{ROOT}/best_solution/runs/53586304/models/task{TASK:03d}.onnx'
    if os.path.exists(ref):
        from golf_equiv import equivalent
        ok, agree, total = equivalent(OUT, ref, TASK, n=800)
        print(f'equivalent vs current: ok={ok} agree={agree}/{total}')


if __name__ == '__main__':
    main()
