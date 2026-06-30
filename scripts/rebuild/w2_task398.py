#!/usr/bin/env python
"""task398 minimal ONNX rebuild (target cost < 76803; current ~13.75 pts).

Rule (verified 268/268 in numpy): input is a 1x5 color row with K nonzero
entries.  Output is N x N with N = 5*K, an anti-diagonal smear of the row:
    out[r][c] = row[r + c - N + 1]   if 0 <= r+c-N+1 < 5 and r<N and c<N
              = 0 (background)        if inside the grid but the index is off-band
    cells with r>=N or c>=N are outside the grid (all channels <= 0 -> padding).

Construction (two Gathers; the second's output is the graph output and FREE):
  Source one-hot matrix S (1, 10, 7):
    cols 0..4 = the row's one-hot  (channel ch set where row[j]==ch)
    col 5     = background one-hot  [1,0,...,0]   (in-grid, off-band cells)
    col 6     = all zeros                         (outside-grid / pad cells)
  An index map J (30,30) in {0..6}; output[0,:,r,c] = S[0,:,J[r,c]].
  J depends only on K (K in 1..5), so precompute the 5 possible index maps as a
  constant stack Jstack (5,30,30) and select the K-th with a Gather:
    J = Gather(Jstack, K-1, axis=0)
  K = ReduceSum over input channels 1..9 of the row region (each nonzero row
  cell is one-hot there; color-0 / padding cells set channel 0 only).
  Per-cell map (used to build Jstack offline):
    base    = (r+c) - (5K-1);  outside = max(r,c) >= 5K;  bad = base<0 or base>=5
    J       = 6 if outside else (5 if bad else base)
Only one (30,30) int32 intermediate (the Gather index J); everything else is
scalar / tiny.  Cost ~ 4500 params (Jstack) + ~3600 mem.
"""
import sys
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w2/task398.onnx'
TASK = 398

_R = np.arange(30).reshape(30, 1) * np.ones((1, 30), np.int32)
_C = np.ones((30, 1), np.int32) * np.arange(30).reshape(1, 30)
_M = (_R + _C).astype(np.int32)           # r + c
_X = np.maximum(_R, _C).astype(np.int32)  # max(r, c)


def _build_J(N):
    base = _M - (N - 1)
    outside = _X >= N
    bad = (base < 0) | (base >= 5)
    return np.where(outside, 6, np.where(bad, 5, base)).astype(np.int32)


JSTACK = np.stack([_build_J(5 * k) for k in range(1, 6)]).astype(np.int32)  # (5,30,30)


def build():
    inits = [
        # K = ReduceSum(input[:, 1:10, 0:1, 0:5])  (count of nonzero row cells)
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), 'c1'),
        numpy_helper.from_array(np.array([10, 1, 5], np.int64), 'c10'),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), 'ax1'),
        numpy_helper.from_array(np.array(1, np.int32), 'one'),
        numpy_helper.from_array(JSTACK, 'Jstack'),
        # row one-hot: input[:, :, 0:1, 0:5] -> reshape (1,10,5)
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), 'rs'),
        numpy_helper.from_array(np.array([1, 10, 1, 5], np.int64), 're'),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), 'ra'),
        numpy_helper.from_array(np.array([1, 10, 5], np.int64), 'rshape'),
        # S = concat(rowoh, [bg col, zero col]) on axis 2 -> (1,10,7)
        numpy_helper.from_array(
            np.array([[[1, 0]] + [[0, 0]] * 9], np.float32), 'BG'),  # (1,10,2)
    ]
    nodes = [
        helper.make_node('Slice', ['input', 'c1', 'c10', 'ax1'], ['s19']),
        helper.make_node('ReduceSum', ['s19'], ['Kf'], keepdims=0),
        helper.make_node('Cast', ['Kf'], ['K'], to=TensorProto.INT32),
        helper.make_node('Sub', ['K', 'one'], ['Km1']),
        helper.make_node('Gather', ['Jstack', 'Km1'], ['J'], axis=0),
        helper.make_node('Slice', ['input', 'rs', 're', 'ra'], ['rsl']),
        helper.make_node('Reshape', ['rsl', 'rshape'], ['rowoh']),
        helper.make_node('Concat', ['rowoh', 'BG'], ['S'], axis=2),
        helper.make_node('Gather', ['S', 'J'], ['output'], axis=2),
    ]
    graph = helper.make_graph(
        nodes, 'task398',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={(mem or 0) + (params or 0)} points={points}')
    return wrong, mem, params, points


if __name__ == '__main__':
    main()
