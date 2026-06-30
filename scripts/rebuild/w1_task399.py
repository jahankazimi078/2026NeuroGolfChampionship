#!/usr/bin/env python
"""Task 399 minimal ONNX rebuild.

Rule (verified on all 273 examples): input contains only colors 0 and 2;
the 2-cells come in 2x2 blocks, n = count(2)/4 in 1..5. Output is always 3x3
with color 1 at the first n of the cumulative positions
(0,0),(0,2),(1,1),(2,0),(2,2) and color 0 elsewhere.

Graph (opset 13, all intermediates tiny, output bool = free):
  GlobalAveragePool(input)            -> (1,10,1,1) fp32   40 B, 0 params
  Gather(axis=1, idx=[2])             -> (1,1,1,1)  fp32    4 B, 1 param
  Greater(avg2, T(1,1,3,3))           -> (1,1,3,3)  bool    9 B, 9 params
     avg2 = s/900; position k lit iff s >= 4(k+1) iff avg2 > (4k+2)/900;
     non-pattern cells threshold 1.0 (never lit since avg2 <= 49/900)
  Not                                  -> (1,1,3,3)  bool    9 B  (channel-0 plane)
  Concat([not, greater], axis=1)       -> (1,2,3,3)  bool   18 B
  Pad(pads=[0,0,0,0,0,8,27,27])        -> (1,10,30,30) bool  FREE (graph output)

Cost: mem 80 + params 18 = 98 (current model: 1184).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w1/task399.onnx'


def build():
    # thresholds in avg-space; lit_k iff s > 4k  <=>  avg > (4k+2)/900 (safe midpoint)
    big = 1.0  # avg2 <= 49/900 << 1
    T = np.array([[2, 900, 6],
                  [900, 10, 900],
                  [14, 900, 18]], dtype=np.float32) / 900.0
    T = T.reshape(1, 1, 3, 3)

    inits = [
        numpy_helper.from_array(np.array([2], dtype=np.int64), 'idx'),
        numpy_helper.from_array(T, 'T'),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 8, 27, 27], dtype=np.int64), 'pads'),
    ]
    nodes = [
        helper.make_node('GlobalAveragePool', ['input'], ['avg']),
        helper.make_node('Gather', ['avg', 'idx'], ['s'], axis=1),
        helper.make_node('Greater', ['s', 'T'], ['lit']),
        helper.make_node('Not', ['lit'], ['unlit']),
        helper.make_node('Concat', ['unlit', 'lit'], ['pat'], axis=1),
        helper.make_node('Pad', ['pat', 'pads'], ['output'], mode='constant'),
    ]
    graph = helper.make_graph(
        nodes, 'task399',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, 399)
    print(f'wrong={wrong} mem={mem} params={params} cost={mem + params} points={points}')
    cur = f'{ROOT}/best_solution/runs/53581199/models/task399.onnx'
    ok, agree, total = equivalent(OUT, cur, 399, n=800)
    print(f'equiv ok={ok} agree={agree}/{total}')
    return wrong, mem, params, points, ok, agree, total


if __name__ == '__main__':
    build()
    verify()
