#!/usr/bin/env python
"""task323 minimal ONNX rebuild.

Rule (verified exact on all 172 train+test+arc-gen examples):
Input is a 13x13 grid that is all 0 except a single 8.  Output keeps the 8 and
draws a 5-colored double staircase emanating from the 8: an up-right arm and a
180-deg-rotated down-left arm, each a thick anti-diagonal band.  Membership of a
cell at offset (dr,dc) from the 8 (within the grid, clipped to bounds):
  up-right arm: dr<0, dc>=0, u=dr+dc, on iff u==-1 OR (u in {0,-2} and dc even)
  down-left arm: same predicate applied to (-dr,-dc).
This is exactly a fixed 25x25 stamp (reach +-12, the max possible in a 13x13
grid) placed centered on the 8.  Background grid cells -> channel 0; everywhere
outside the 13x13 grid -> all channels <=0 (enforced with a present mask).

Graph (opset 12):
  Slice ch8 -> m8 (1,1,30,30)
  Conv(m8, Kstair[1,1,25,25], pads=12) -> pat5 (1,1,30,30)   [stamp]
  ReduceSum(input, axis=1) -> present (1,1,30,30)            [grid mask]
  real5 = Mul(pat5, present)                                  [clip stamp to grid]
  out5  = Greater(real5, 0)        (bool)
  out8  = Greater(m8, 0)           (bool)
  notcov= 1 - out5 - out8  ; out0 = present * notcov > 0
  Concat 10 channels -> output (1,10,30,30) bool   (output tensor is FREE)
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task323.onnx'


def gen_offsets():
    offs = set()
    for k in range(30):
        offs.add((-(2 * k + 1), 2 * k))
        offs.add((-(2 * k + 2), 2 * k))
        offs.add((-(2 * k + 2), 2 * k + 1))
        offs.add((-(2 * k + 2), 2 * k + 2))
    up = list(offs)
    for (dr, dc) in up:
        offs.add((-dr, -dc))
    return offs


OFF = gen_offsets()


def stair_kernel():
    # Conv cross-correlation: out[y,x] = K[12-(y-r8), 12-(x-c8)] for marker at r8,c8.
    # want out==1 iff (y-r8, x-c8) in OFF -> K[a,b]=1 iff (12-a,12-b) in OFF.
    K = np.zeros((25, 25), np.float32)
    for a in range(25):
        for b in range(25):
            if (12 - a, 12 - b) in OFF:
                K[a, b] = 1.0
    return K


# Split the 48-cell stamp into two disjoint 13x13 arms (up-right and down-left),
# each representable by a 13x13 kernel -> 2*169 params < one 25x25 (625).
_OFFc = set(o for o in OFF if abs(o[0]) <= 12 and abs(o[1]) <= 12)
_UR = set(o for o in _OFFc if o[0] <= 0 and o[1] >= 0)
_DL = set(o for o in _OFFc if o[0] >= 0 and o[1] <= 0)


def arm_kernel(arm, padT, padL):
    # corr: out[y,x] = sum K[i,j]*M[y-padT+i, x-padL+j]; nonzero offset (dr,dc)
    # maps to i=padT-dr, j=padL-dc.  K[i,j]=1 iff (padT-i, padL-j) in arm.
    K = np.zeros((13, 13), np.float32)
    for i in range(13):
        for j in range(13):
            if (padT - i, padL - j) in arm:
                K[i, j] = 1.0
    return K


def build():
    # Work entirely in the 13x13 grid (all examples are 13x13), then Pad to 30x30
    # (the final output tensor is free).  All intermediates are 1x1x13x13.
    K = stair_kernel().reshape(1, 1, 25, 25)
    nodes = [
        # marker = input channel 8, cropped to the 13x13 grid -> (1,1,13,13) fp32
        helper.make_node('Slice', ['input', 'st8', 'en8', 'ax123'], ['m8']),
        helper.make_node('Cast', ['m8'], ['m8h'], to=TensorProto.FLOAT16),
        # single staircase stamp (25x25 kernel, pad 12 keeps 13x13 output)
        helper.make_node('Conv', ['m8h', 'W'], ['stamp_h'],
                         pads=[12, 12, 12, 12], kernel_shape=[25, 25]),
        # bools (all 1x1x13x13)
        helper.make_node('Cast', ['m8'], ['out8'], to=TensorProto.BOOL),
        helper.make_node('Cast', ['stamp_h'], ['out5'], to=TensorProto.BOOL),
        # out0 = NOT(out5 OR out8)  (background inside the 13x13 grid)
        helper.make_node('Or', ['out5', 'out8'], ['covered']),
        helper.make_node('Not', ['covered'], ['out0']),
        # all-false channel: out5 AND out0 (disjoint) -> always False
        helper.make_node('And', ['out5', 'out0'], ['zc']),
        # assemble channels 0..8 (1,9,13,13) bool; channel 9 added by the Pad
        helper.make_node('Concat',
                         ['out0', 'zc', 'zc', 'zc', 'zc',
                          'out5', 'zc', 'zc', 'out8'],
                         ['out9'], axis=1),
        # pad: +1 channel at end (->ch9 zeros) and 13x13 -> 30x30 (free output)
        helper.make_node('Pad', ['out9', 'pad_to_30'], ['output']),
    ]
    inits = [
        helper.make_tensor('st8', TensorProto.INT64, [4], [0, 8, 0, 0]),
        helper.make_tensor('en8', TensorProto.INT64, [4], [1, 9, 13, 13]),
        helper.make_tensor('ax123', TensorProto.INT64, [4], [0, 1, 2, 3]),
        helper.make_tensor('W', TensorProto.FLOAT16, [1, 1, 25, 25],
                           K.flatten().astype(np.float16).view(np.uint16).tolist()),
        # pads: [b_n,b_c,b_h,b_w, e_n,e_c,e_h,e_w]; add 1 channel end, 17 rows/cols end
        helper.make_tensor('pad_to_30', TensorProto.INT64, [8],
                           [0, 0, 0, 0, 0, 1, 17, 17]),
    ]

    graph = helper.make_graph(
        nodes, 'task323',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


def _corr(M, K, padT, padB, padL, padR):
    Mp = np.pad(M, ((padT, padB), (padL, padR)))
    H, W = M.shape
    k = 13
    out = np.zeros((H, W), np.float32)
    for y in range(H):
        for x in range(W):
            out[y, x] = (K * Mp[y:y + k, x:x + k]).sum()
    return out


def verify_numpy():
    """Mirror the exact single-stamp graph semantics in the 13x13 grid."""
    import json
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task323.json'))
    K = stair_kernel()
    bad = 0
    total = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            total += 1
            g = np.array(ex['input'])
            H, W = g.shape
            assert (H, W) == (13, 13)
            M = (g == 8).astype(np.float32)
            Mp = np.pad(M, 12)
            stamp = np.zeros((13, 13), np.float32)
            for y in range(13):
                for x in range(13):
                    stamp[y, x] = (K * Mp[y:y + 25, x:x + 25]).sum()
            out5 = stamp > 0
            out8 = g == 8
            out0 = ~(out5 | out8)
            pred = np.zeros((10, H, W), bool)
            pred[0] = out0
            pred[5] = out5
            pred[8] = out8
            og = np.array(ex['output'])
            exp = np.zeros((10, H, W), bool)
            for r in range(og.shape[0]):
                for c in range(og.shape[1]):
                    exp[og[r, c], r, c] = True
            if not np.array_equal(pred, exp):
                bad += 1
    print(f'numpy sim: {bad} wrong of {total}')
    return bad == 0


def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 323)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={mem + params} points={points:.4f}')
    return wrong, mem, params, points


if __name__ == '__main__':
    main()
