#!/usr/bin/env python
"""task327 minimal ONNX rebuild (cost 2270, beats current 7538).

Family: tile (diagonal stamping).

Rule (verified 265/265 over train+test+arc-gen): input is 3x3, output is 6x6.
The output is the union of six copies of the 3x3 input stamped at diagonal
offsets (k,k), k=0..5 (a Toeplitz-style diagonal smear toward the bottom-right):
    out[r+k, c+k] = input[r, c]   for every k in 0..5, r,c in 0..2 (in-bounds)
No two colored stamps ever land on the same output cell (verified: 0 collisions
on all 265 examples), so the additive sum of stamps equals the output exactly and
each output cell holds at most one nonzero color.

Minimal-graph idea (opset 13):
  A depthwise (group=9) Conv whose 6x6 weight is the identity-diagonal performs
  the diagonal stamping. The 9 colored input channels (1..9) are sliced from the
  one-hot grid's top-left 3x3 region; the kernel is shared across channels (one
  6x6 diagonal). The conv (pads top/left=5, bottom/right=3) maps the (1,9,3,3)
  region to (1,9,6,6) with each channel's color smeared down its diagonal.

  Channel 0 (background) is NOT a diagonal smear of input-zeros; it is "no colored
  channel fires here". Since the colored channels are one-hot per cell, the sum
  over the 9 colored channels is 0 or 1, so background = (colored sum < 1).

Graph:
  Slice(input, ch 1:10, rows 0:3, cols 0:3)          -> (1,9,3,3) f32   324 B
  Cast f16                                            -> (1,9,3,3) f16   162 B
  Conv group=9, W(9,1,6,6) diag, pads=[5,5,3,3]       -> (1,9,6,6) f16   648 B  (324 params)
  ReduceSum over channels                             -> (1,1,6,6) f16    72 B
  Less(sum, 1)  -> background mask                    -> (1,1,6,6) bool   36 B
  Greater(col, 0) -> colored fire masks               -> (1,9,6,6) bool  324 B
  Concat([bg, colfire], axis=1)                       -> (1,10,6,6) bool 360 B
  Pad to (1,10,30,30) with False (bool Pad, opset>=13)-> output (FREE)
Cost = 1926 mem + 344 params = 2270  (vs current 7538 -> +1.20 pts).
Output dtype bool (harness thresholds >0.0); pad region all-False -> all channels
<= 0 outside the 6x6 grid as required.
"""
import sys
import os
import json
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w2/task327.onnx'
TASK = 327


def rule(inp):
    """Pure-numpy transformation: diagonal stamping of the 3x3 input into 6x6."""
    inp = np.asarray(inp)
    out = np.zeros((6, 6), int)
    for k in range(6):
        for r in range(3):
            for c in range(3):
                v = inp[r, c]
                if v != 0:
                    rr, cc = r + k, c + k
                    if rr < 6 and cc < 6:
                        out[rr, cc] = v
    return out


def verify_numpy():
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{TASK:03d}.json'))
    bad = total = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            total += 1
            if not np.array_equal(rule(ex['input']), np.array(ex['output'])):
                bad += 1
    print(f'numpy rule: {total - bad}/{total} exact')
    return bad == 0


def build():
    # depthwise diagonal kernel, shared across the 9 colored channels
    W = np.zeros((9, 1, 6, 6), np.float16)
    for ch in range(9):
        for d in range(6):
            W[ch, 0, d, d] = 1.0
    init = [
        numpy_helper.from_array(W, 'W'),
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), 'st'),   # ch1, r0, c0
        numpy_helper.from_array(np.array([10, 3, 3], np.int64), 'en'),  # ch10, r3, c3
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), 'ax'),   # axes: ch,row,col
        numpy_helper.from_array(np.array([1], np.int64), 'rax'),        # ReduceSum axis (chan)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 24], np.int64), 'pads'),
        numpy_helper.from_array(np.array(0.0, np.float16), 'Z'),
        numpy_helper.from_array(np.array(1.0, np.float16), 'One'),
    ]
    nodes = [
        helper.make_node('Slice', ['input', 'st', 'en', 'ax'], ['xin0']),
        helper.make_node('Cast', ['xin0'], ['xin'], to=TensorProto.FLOAT16),
        helper.make_node('Conv', ['xin', 'W'], ['col'],
                         pads=[5, 5, 3, 3], strides=[1, 1],
                         kernel_shape=[6, 6], group=9),
        helper.make_node('ReduceSum', ['col', 'rax'], ['sumc'], keepdims=1),
        helper.make_node('Less', ['sumc', 'One'], ['bg']),
        helper.make_node('Greater', ['col', 'Z'], ['colfire']),
        helper.make_node('Concat', ['bg', 'colfire'], ['fired'], axis=1),
        helper.make_node('Pad', ['fired', 'pads'], ['output']),
    ]
    graph = helper.make_graph(
        nodes, 'task327_diag_tile',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(model, OUT)
    return model


def main():
    assert verify_numpy(), 'numpy rule failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={mem + params} points={points:.4f}')
    assert wrong == 0, 'model not exact'
    ref = f'{ROOT}/best_solution/runs/53586304/models/task{TASK:03d}.onnx'
    if os.path.exists(ref):
        ok, agree, total = equivalent(OUT, ref, TASK, n=1500)
        print(f'equivalent vs current: ok={ok} agree={agree}/{total}')


if __name__ == '__main__':
    main()
