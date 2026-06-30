#!/usr/bin/env python
"""task214 minimal ONNX rebuild.

Rule (verified 266/266 train+test+arc-gen): input is a 3x11 grid: a 3x3 block A
in cols 0-2, a color-5 separator in col 3, zeros in cols 4-6, a 5 in col 7,
zeros in cols 8-10. Output keeps cols 0-3 unchanged, fills cols 4-6 with
rot270(A) (np.rot90(A,3): out[i,j]=A[2-j,i]) and cols 8-10 with rot180(A)
(out[i,j]=A[2-i,2-j]).

Every one of the 33 output cells in the 3x11 region copies the channel vector
of some cell in the input 3x4 region cols 0-3 (blocks source cols 0-2; the two
5-separators source col 3). So the whole transform is a fixed spatial
permutation-gather over the 12 positions of the 3x4 source region.

Graph (opset 12), final Pad writes 'output' (FREE). Intermediates kept bool:
  s   = Slice(input, rows0-2 cols0-3)        (1,10,3,4) f32
  b   = Cast(s -> bool)                       (1,10,3,4) bool
  bf  = Reshape(b, [1,10,12])                 (1,10,12)  bool
  g   = Gather(bf, idx33, axis=2)             (1,10,33)  bool
  gr  = Reshape(g, [1,10,3,11])               (1,10,3,11)bool
  out = Pad(gr, [0,0,0,0, 0,0,27,19], False)  (1,10,30,30) bool  (FREE output)
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task214.onnx'
TASK = 214

IDX = [0, 1, 2, 3, 8, 4, 0, 3, 10, 9, 8, 4, 5, 6, 7, 9, 5, 1, 7, 6, 5,
       4, 8, 9, 10, 11, 10, 6, 2, 11, 2, 1, 0]


def build():
    inits = [
        helper.make_tensor('st', TensorProto.INT64, [4], [0, 0, 0, 0]),
        helper.make_tensor('en', TensorProto.INT64, [4], [1, 10, 3, 4]),
        helper.make_tensor('ax', TensorProto.INT64, [4], [0, 1, 2, 3]),
        helper.make_tensor('idx', TensorProto.INT64, [3, 11], IDX),
        helper.make_tensor('sh1', TensorProto.INT64, [3], [1, 10, 12]),
        helper.make_tensor('pads', TensorProto.INT64, [8],
                           [0, 0, 0, 0, 0, 0, 27, 19]),
        helper.make_tensor('pv', TensorProto.UINT8, [], [0]),
    ]
    nodes = [
        helper.make_node('Slice', ['input', 'st', 'en', 'ax'], ['s']),
        helper.make_node('Cast', ['s'], ['b'], to=TensorProto.UINT8),
        helper.make_node('Reshape', ['b', 'sh1'], ['bf']),
        helper.make_node('Gather', ['bf', 'idx'], ['gr'], axis=2),
        helper.make_node('Pad', ['gr', 'pads', 'pv'], ['output'],
                         mode='constant'),
    ]
    vi = [
        helper.make_tensor_value_info('s', TensorProto.FLOAT, [1, 10, 3, 4]),
        helper.make_tensor_value_info('b', TensorProto.UINT8, [1, 10, 3, 4]),
        helper.make_tensor_value_info('bf', TensorProto.UINT8, [1, 10, 12]),
        helper.make_tensor_value_info('gr', TensorProto.UINT8, [1, 10, 3, 11]),
    ]
    graph = helper.make_graph(
        nodes, 'task214',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        inits, value_info=vi)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def main():
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'wrong={wrong} mem={mem} params={params} '
          f'cost={None if mem is None else mem + params} points={points}')


if __name__ == '__main__':
    main()
