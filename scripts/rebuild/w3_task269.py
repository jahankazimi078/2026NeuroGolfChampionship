#!/usr/bin/env python
"""task269 minimal ONNX rebuild (Gather upscale; beats current cost 8602).

Rule (verified 266/266 in numpy): the input is always a 3x3 grid placed at the
top-left of the (1,10,30,30) one-hot frame.  Let k = number of nonzero cells in
the 3x3 grid (k in 2..8).  The output is the (3k)x(3k) nearest-neighbour
upscale of the grid: out[r][c] = in[r//k][c//k].

Minimal graph (opset 12).  Build a row/col index vector idx[r] = clip(r//k,0,3)
for r in 0..29 (a runtime value derived from the input), then upscale the 3x3
grid by two Gathers over a 4x4 slice of the input.  Index 3 hits the 4th
row/col of the slice, which is pure zero padding, so every out-of-grid cell maps
to the all-zero column (all channels <= 0, exactly what the harness wants for
the pad region).  In-grid background cells (color 0) keep input channel 0 = True,
so channel 0 fires for them.  Output is BOOL (free, harness thresholds > 0).

  kreg = Slice(input, ch 1:10, rows 0:3, cols 0:3)   (1,9,3,3) f32  324 B
  k    = ReduceSum(kreg)                              ()             scalar
  q    = Div(arange(30), k)                           (30,)  f32
  fl   = Floor(q)
  cl   = Clip(fl, 0, 3)
  idx  = Cast(cl -> int64)                            (30,)
  src  = Cast(Slice(input, 0:4, 0:4) -> bool)         (1,10,4,4) bool 160 B
  g1   = Gather(src, idx, axis=2)                     (1,10,30,4) bool 1200 B
  out  = Gather(g1,  idx, axis=3)                     (1,10,30,30) bool  FREE
"""
import sys
import os
import json
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w3/task269.onnx'
TASK = 269


def build():
    inits = [
        # k-region slice (channels 1..9, rows/cols 0..2)
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), 'kst'),
        numpy_helper.from_array(np.array([10, 3, 3], np.int64), 'ken'),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), 'kax'),
        # 4x4 source slice (all channels, rows/cols 0..3)
        numpy_helper.from_array(np.array([0, 0], np.int64), 'sst'),
        numpy_helper.from_array(np.array([4, 4], np.int64), 'sen'),
        numpy_helper.from_array(np.array([2, 3], np.int64), 'sax'),
        # index machinery
        numpy_helper.from_array(np.arange(30, dtype=np.float32), 'ar'),
        numpy_helper.from_array(np.array(0.0, np.float32), 'lo'),
        numpy_helper.from_array(np.array(3.0, np.float32), 'hi'),
    ]
    nodes = [
        helper.make_node('Slice', ['input', 'kst', 'ken', 'kax'], ['kreg']),
        helper.make_node('ReduceSum', ['kreg'], ['k'], keepdims=0),
        helper.make_node('Div', ['ar', 'k'], ['q']),
        helper.make_node('Floor', ['q'], ['fl']),
        helper.make_node('Clip', ['fl', 'lo', 'hi'], ['cl']),
        helper.make_node('Cast', ['cl'], ['idx'], to=TensorProto.INT64),
        helper.make_node('Slice', ['input', 'sst', 'sen', 'sax'], ['srcf']),
        helper.make_node('Cast', ['srcf'], ['src'], to=TensorProto.BOOL),
        helper.make_node('Gather', ['src', 'idx'], ['g1'], axis=2),
        helper.make_node('Gather', ['g1', 'idx'], ['output'], axis=3),
    ]
    graph = helper.make_graph(
        nodes, 'task269_upscale',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{TASK}.json'))
    exs = task['train'] + task['test'] + task['arc-gen']
    ar = np.arange(30, dtype=np.float32)
    bad = 0
    for e in exs:
        g = np.array(e['input'])
        x = np.zeros((1, 10, 30, 30), np.float32)
        for r in range(g.shape[0]):
            for c in range(g.shape[1]):
                x[0, g[r, c], r, c] = 1.0
        k = x[0, 1:10, 0:3, 0:3].sum()
        idx = np.clip(np.floor(ar / k), 0.0, 3.0).astype(np.int64)
        src = (x[:, :, 0:4, 0:4] != 0)
        g1 = src[:, :, idx, :]
        out = g1[:, :, :, idx]            # (1,10,30,30) bool
        og = np.array(e['output'])
        H, W = og.shape
        # in-grid: channel argmax == expected color, channel fires
        crop = out[0, :, :H, :W]
        fired = crop.any(axis=0)
        am = crop.argmax(axis=0)
        pred = np.where(fired, am, 0)
        inside_ok = np.array_equal(pred, og)
        mask = np.ones((30, 30), bool)
        mask[:H, :W] = False
        outside_ok = not out[0][:, mask].any()
        if not (inside_ok and outside_ok):
            bad += 1
    print(f'numpy sim: {bad} wrong of {len(exs)}')
    return bad == 0


def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={None if mem is None else mem + params} '
          f'points={None if points is None else round(points, 4)}')
    return wrong, mem, params, points


if __name__ == '__main__':
    main()
