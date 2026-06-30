#!/usr/bin/env python
"""task282 minimal ONNX rebuild (cost 840, beats current 900).

Rule (verified exact on all 265 examples: 2 train + 1 test + 262 arc-gen):
Input is a 9x9 grid (always top-left, colors {0,5}) with isolated 5-pixels.
Each 5 is replaced by a 3x3 RING centered on its location:
    corners -> 5, edge-midpoints -> 1, center -> 0 (background).
Rings never overlap/conflict in the distribution (verified: 0 conflicts), so the
stamp is a pure local 3x3 cross-correlation of the 5-indicator plane.

Output one-hot semantics (harness thresholds output > 0):
    ch5 > 0  at ring CORNERS         = corr(in5, [[1,0,1],[0,0,0],[1,0,1]])
    ch1 > 0  at ring EDGE-mids       = corr(in5, [[0,1,0],[1,0,1],[0,1,0]])
    ch0 > 0  at BACKGROUND cells     = present - 3*corr(in5, neighbors)
where present = in0 + in5 (cell is inside the grid; input colors are only 0,5)
contributed by the center taps, and the -3*neighbors term suppresses ch0 on any
ring cell. All other channels (2,3,4,6,7,8,9) have zero weights -> never > 0.
Padding region (outside the 9x9) has zero input -> all channels 0 -> all <= 0. OK.

Graph (opset 12, 2 nodes):
  input (1,10,30,30) f32
   -> Slice(start=[0,0,0] end=[10,9,9] axes=[1,2,3] steps=[5,1,1])  12 params
      => s (1,2,9,9) f32 intermediate = 648 bytes  [ch0=in0 plane, ch1=in5 plane]
   -> Conv W(10,2,3,3) pads=[1,1,22,22]  => output (1,10,30,30)     180 params
Cost = 648 mem + 192 params = 840  (current model = 900, all params).
"""
import sys
import json
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task282.onnx'

cK = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], np.float32)   # corners
eK = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)   # edge-mids
iK = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], np.float32)   # center tap
nK = cK + eK                                                   # all 8 neighbors


def make_weight():
    W = np.zeros((10, 2, 3, 3), np.float32)   # in-ch0 = color0 plane, in-ch1 = color5 plane
    W[5, 1] = cK                              # ch5 = corners of in5
    W[1, 1] = eK                              # ch1 = edges of in5
    W[0, 1] = iK - 3 * nK                     # ch0 from in5: +1 center, -3 each neighbor
    W[0, 0] = iK                              # ch0 from in0: +1 center (present)
    return W


def build():
    W = make_weight()
    nodes = [
        helper.make_node('Slice', ['input', 'st', 'en', 'ax', 'sp'], ['s']),
        helper.make_node('Conv', ['s', 'W'], ['output'],
                         pads=[1, 1, 22, 22], kernel_shape=[3, 3]),
    ]
    inits = [
        helper.make_tensor('st', TensorProto.INT64, [3], [0, 0, 0]),
        helper.make_tensor('en', TensorProto.INT64, [3], [10, 9, 9]),
        helper.make_tensor('ax', TensorProto.INT64, [3], [1, 2, 3]),
        helper.make_tensor('sp', TensorProto.INT64, [3], [5, 1, 1]),
        helper.make_tensor('W', TensorProto.FLOAT, list(W.shape), W.flatten().tolist()),
    ]
    graph = helper.make_graph(
        nodes, 'task282',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
        inits,
        value_info=[helper.make_tensor_value_info('s', TensorProto.FLOAT, [1, 2, 9, 9])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


def corr30(a, k):
    H, Wd = a.shape
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    ap = np.zeros((H + 2 * ph, Wd + 2 * pw))
    ap[ph:ph + H, pw:pw + Wd] = a
    o = np.zeros((H, Wd))
    for r in range(H):
        for c in range(Wd):
            o[r, c] = (ap[r:r + kh, c:c + kw] * k).sum()
    return o


def verify_numpy():
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task282.json'))
    exs = task['train'] + task['test'] + task['arc-gen']
    bad = 0
    for ex in exs:
        g = np.array(ex['input'])
        H, Wd = g.shape
        in0 = np.zeros((30, 30)); in5 = np.zeros((30, 30))
        for r in range(H):
            for c in range(Wd):
                if g[r, c] == 0:
                    in0[r, c] = 1
                elif g[r, c] == 5:
                    in5[r, c] = 1
        O = np.zeros((10, 30, 30))
        O[5] = corr30(in5, cK)
        O[1] = corr30(in5, eK)
        O[0] = corr30(in0, iK) + corr30(in5, iK) - 3 * corr30(in5, nK)
        pred = (O > 0).astype(float)
        o = np.array(ex['output'])
        exp = np.zeros((10, 30, 30))
        for r in range(o.shape[0]):
            for c in range(o.shape[1]):
                exp[o[r, c], r, c] = 1
        if not np.array_equal(pred, exp):
            bad += 1
    print(f'numpy sim: {bad} wrong of {len(exs)}')
    return bad == 0


def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 282)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={mem + params} points={points:.4f}')
    assert wrong == 0


if __name__ == '__main__':
    main()
