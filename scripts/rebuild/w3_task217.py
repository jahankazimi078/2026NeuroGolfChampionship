#!/usr/bin/env python
"""task217 minimal ONNX rebuild (beat current cost 17924, pts 15.206).

Rule (VERIFIED exact on all 266 examples train+test+arc-gen):
  Fixed 9x9 grid = a 3x3 grid of 3x3 blocks.  Exactly ONE block is nonzero; it
  holds a 3x3 pattern P (which may sit in ANY of the 9 blocks).  Output is the
  ARC "fractal": for each pattern cell (bR,bC) that is nonzero, the whole pattern
  P is stamped into output block (bR,bC); other blocks are 0.
      out[bR,R,bC,C] = P[R,C]  if  P[bR,bC] != 0  else  0.

Index-space graph (opset 12) -- everything tiny, output via free Equal:
  Slice input -> s (1,10,9,9)                         (the only fp32 tensor)
  Conv 1x1 weight [0..9]  -> g (1,1,9,9)  color-index map
  Cast uint8 -> reshape (1,1,3,3,3,3)
  ReduceMax over the two BLOCK axes -> Pidx (1,1,3,3) = pattern colour index
       (only the single nonzero block contributes, so max recovers P exactly)
  mask = Cast(Pidx, bool)                              (pattern cell occupied)
  out_idx[bR,R,bC,C] = Where(mask[bR,bC], Pidx[R,C], 0)   via two reshapes
  Pad with SENTINEL 255 -> (1,1,30,30) uint8  (pad must match no channel)
  Equal(out_idx, [0..9] (1,10,1,1)) -> (1,10,30,30) bool output (FREE).
Pad value 255 (>9) ensures every pad cell matches no channel -> all <=0 outside.
"""
import sys
import json
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w3/task217.onnx'
TASK = 217


def build():
    # weight [1..9]; channel 0 (colour 0) is dropped from the slice (it adds 0)
    Wconv = np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1)
    init = [
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), 'st'),
        numpy_helper.from_array(np.array([10, 9, 9], np.int64), 'en'),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), 'ax'),
        numpy_helper.from_array(Wconv, 'W'),
        numpy_helper.from_array(np.array([1, 1, 3, 3, 3, 3], np.int64), 'sh6'),
        # Pidx reshaped so its (R,C) sit in the pattern axes (broadcast bR,bC)
        numpy_helper.from_array(np.array([1, 1, 1, 3, 1, 3], np.int64), 'shp'),
        # mask reshaped so its (R,C) act as (bR,bC) block selector
        numpy_helper.from_array(np.array([1, 1, 3, 1, 3, 1], np.int64), 'shm'),
        numpy_helper.from_array(np.array([1, 1, 9, 9], np.int64), 'sh4'),
        numpy_helper.from_array(np.array(0, np.uint8), 'zero'),
        # Pad fills the out-of-grid region with sentinel 255 (matches no channel)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), 'pads'),
        numpy_helper.from_array(np.array(255, np.uint8), 'sent'),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), 'rng'),
    ]
    nodes = [
        helper.make_node('Slice', ['input', 'st', 'en', 'ax'], ['s']),
        # colour-index map of the 9x9 region
        helper.make_node('Conv', ['s', 'W'], ['g']),
        helper.make_node('Cast', ['g'], ['gu'], to=TensorProto.UINT8),
        helper.make_node('Reshape', ['gu', 'sh6'], ['r6']),
        # pattern colour index Pidx (1,1,3,3) = max over block axes (2=bR,4=bC)
        helper.make_node('ReduceMax', ['r6'], ['Pidx'], axes=[2, 4], keepdims=0),
        helper.make_node('Cast', ['Pidx'], ['mb'], to=TensorProto.BOOL),
        # outer placement: Where(mask[bR,bC], Pidx[R,C], 0)
        helper.make_node('Reshape', ['Pidx', 'shp'], ['p']),   # (1,1,1,3,1,3)
        helper.make_node('Reshape', ['mb', 'shm'], ['m']),     # (1,1,3,1,3,1)
        helper.make_node('Where', ['m', 'p', 'zero'], ['out6']),
        helper.make_node('Reshape', ['out6', 'sh4'], ['out9']),  # (1,1,9,9)
        # pad with sentinel, decode one-hot via Equal (free output)
        helper.make_node('Pad', ['out9', 'pads', 'sent'], ['outp']),
        helper.make_node('Equal', ['outp', 'rng'], ['output']),
    ]
    graph = helper.make_graph(
        nodes, 'task217_fractal',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{TASK}.json'))
    W = np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1)
    bad = 0
    tot = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            tot += 1
            g = np.array(ex['input'])
            X = np.zeros((1, 10, 30, 30), np.float32)
            for r in range(g.shape[0]):
                for c in range(g.shape[1]):
                    X[0, g[r, c], r, c] = 1.0
            s = X[:, 1:10, :9, :9]
            gi = (s * W).sum(axis=1, keepdims=True)
            gu = gi.astype(np.uint8)
            r6 = gu.reshape(1, 1, 3, 3, 3, 3)
            Pidx = r6.max(axis=(2, 4))
            mb = Pidx.astype(bool)
            p = Pidx.reshape(1, 1, 1, 3, 1, 3)
            m = mb.reshape(1, 1, 3, 1, 3, 1)
            out6 = np.where(m, p, np.uint8(0))
            out9 = out6.reshape(1, 1, 9, 9)
            outp = np.full((1, 1, 30, 30), 255, np.uint8)
            outp[:, :, :9, :9] = out9
            rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)
            pred = (outp == rng)[0]
            exp = np.zeros((10, 30, 30), bool)
            og = np.array(ex['output'])
            for r in range(og.shape[0]):
                for c in range(og.shape[1]):
                    exp[og[r, c], r, c] = True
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
    cost = None if mem is None else mem + params
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={cost} points={points}')
    assert wrong == 0, 'graph not exact'


if __name__ == '__main__':
    main()
