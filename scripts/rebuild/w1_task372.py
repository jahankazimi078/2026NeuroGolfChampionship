#!/usr/bin/env python
"""Task 372: 11x11 grid, row 5 all 5s. Output 5x11 = cellwise union of top half
(rows 0-4) and bottom half (rows 6-10); halves never overlap and contain no 5s.

Single dilated Conv (zero memory, 210 params):
  weight (10,10,2,1), dilation (6,1), pads (0,0,6,0)  -> taps at row offsets 0 and +6
    tap0: identity I            -> X_c(r, c)
    tap1: identity I + K * J    -> X_c(r+6, c) + K * sum_c' X_c'(r+6, c)
  bias: -K everywhere, -K-1 for channel 0.

sum_c' X_c'(r+6, c) is the "row r+6 is inside the 11x11 grid" indicator, which is 1
exactly for r in 0..4, c in 0..10 (the output region) and 0 elsewhere (zero padding).
Inside: out_c = X_c(r) + X_c(r+6)  (ch0 additionally -1, so background needs both
halves zero); exactly one channel ends > 0. Outside: out <= 1 - K <= 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = ROOT + '/data/processed/rebuild_w1/task372.onnx'
K = 2.0


def build():
    w = np.zeros((10, 10, 2, 1), dtype=np.float32)
    for c in range(10):
        w[c, c, 0, 0] = 1.0          # identity tap at offset 0
        w[c, :, 1, 0] = K            # in-grid indicator of row r+6
        w[c, c, 1, 0] += 1.0         # identity tap at offset +6
    b = np.full(10, -K, dtype=np.float32)
    b[0] -= 1.0                      # ch0 needs both halves zero

    node = helper.make_node(
        'Conv', ['input', 'W', 'B'], ['output'],
        dilations=[6, 1], kernel_shape=[2, 1], pads=[0, 0, 6, 0], strides=[1, 1])
    graph = helper.make_graph(
        [node], 't372',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor('W', TensorProto.FLOAT, w.shape, w.flatten()),
         helper.make_tensor('B', TensorProto.FLOAT, b.shape, b)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return OUT


if __name__ == '__main__':
    path = build()
    sys.path.insert(0, ROOT + '/scripts')
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(path, 372)
    print(f'wrong={wrong} mem={mem} params={params} cost={mem + params} points={points}')
    ok, agree, total = equivalent(
        path, ROOT + '/best_solution/runs/53581199/models/task372.onnx', 372, n=800)
    print(f'equiv ok={ok} agree={agree}/{total}')
