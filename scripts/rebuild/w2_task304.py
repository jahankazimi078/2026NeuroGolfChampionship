#!/usr/bin/env python
"""Task 304 minimal rebuild: 3x3 -> 9x9 most-frequent-color fractal.

Rule (VERIFIED 266/266 in numpy): the 3x3 input contains no 0; let m be the
most-frequent color (unique, no ties). The output is 9x9: block (i,j) (a 3x3
slot) is a stamped copy of the whole 3x3 input iff input(i,j) == m, else all 0.

Equivalently, with idx3[r,c] = color index of input(r,c) and
mask3[i,j] = 1{input(i,j)==m}, the output value grid is the Kronecker product
g9 = kron(mask3, idx3): g9[3i+r, 3j+c] = mask3[i,j] * idx3[r,c].
Off blocks become color 0 (background); on blocks reproduce the input.

Graph (opset 12). Front-end stays fp32 (one-hot reductions are exact); the 9x9
value-grid arithmetic uses fp16 (small ints, exact); the 30x30 pad uses uint8.
  s      = Slice(input,[0:10,0:3,0:3])             (1,10,3,3) f32  intermediate
  s16    = Cast(s, f16)                             (1,10,3,3) f16
  idx3   = Conv(s16, Warange (1,10,1,1) f16)        (1,1,3,3)  f16  color index
  counts = ReduceSum(s, axes=[2,3])                 (1,10,1,1) f32  per-color count
  mx     = ReduceMax(counts, axes=[1])              (1,1,1,1)  f32
  ismax  = GreaterOrEqual(counts, mx)               (1,10,1,1) bool argmax one-hot
  mfcv   = Mul(Cast(ismax,f16), Warange-vec)        (1,10,1,1) f16
  mfc    = ReduceSum(mfcv, axes=[1])                (1,1,1,1)  f16  the m color value
  mask3  = Equal(idx3, mfc) -> Cast f16             (1,1,3,3)  f16  in {0,1}
  mask9  = ConvTranspose(mask3, ones(1,1,3,3) f16, stride3) (1,1,9,9) f16  kron-expand
  idxt   = Tile(idx3,[1,1,3,3])                     (1,1,9,9)  f16  repeat pattern
  g9     = Cast(Mul(mask9, idxt), uint8)            (1,1,9,9)  u8   value grid
  G      = Pad(g9,[...], 255)                       (1,1,30,30) u8  sentinel pad
  output = Equal(G, arange10 u8 (1,10,1,1))         (1,10,30,30) bool  (FREE)
Pad cells (255) match no channel; off-block cells (0) fire channel 0; on-block
cells fire their color channel; outside-grid all channels stay False.
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w2/task304.onnx'
TASK = 304


def build():
    arange16 = np.arange(10, dtype=np.float16)
    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), 'st'),
        numpy_helper.from_array(np.array([10, 3, 3], np.int64), 'en'),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), 'ax'),
        numpy_helper.from_array(arange16.reshape(1, 10, 1, 1), 'Warange'),
        numpy_helper.from_array(np.ones((1, 1, 3, 3), np.float16), 'ones'),
        numpy_helper.from_array(np.array([1, 1, 3, 3], np.int64), 'reps'),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), 'pads'),
        numpy_helper.from_array(np.array(255, np.uint8), 'sent'),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), 'rng'),
    ]
    nodes = [
        helper.make_node('Slice', ['input', 'st', 'en', 'ax'], ['s']),
        helper.make_node('Cast', ['s'], ['s16'], to=TensorProto.FLOAT16),
        helper.make_node('Conv', ['s16', 'Warange'], ['idx3']),
        helper.make_node('ReduceSum', ['s'], ['counts'], axes=[2, 3], keepdims=1),
        helper.make_node('ReduceMax', ['counts'], ['mx'], axes=[1], keepdims=1),
        helper.make_node('GreaterOrEqual', ['counts', 'mx'], ['ismaxb']),
        helper.make_node('Cast', ['ismaxb'], ['ismaxf'], to=TensorProto.FLOAT16),
        helper.make_node('Mul', ['ismaxf', 'Warange'], ['mfcv']),
        helper.make_node('ReduceSum', ['mfcv'], ['mfc'], axes=[1], keepdims=1),
        helper.make_node('Equal', ['idx3', 'mfc'], ['mask3b']),
        helper.make_node('Cast', ['mask3b'], ['mask3'], to=TensorProto.FLOAT16),
        helper.make_node('ConvTranspose', ['mask3', 'ones'], ['mask9'],
                         strides=[3, 3]),
        helper.make_node('Tile', ['idx3', 'reps'], ['idxt']),
        helper.make_node('Mul', ['mask9', 'idxt'], ['g9f']),
        helper.make_node('Cast', ['g9f'], ['g9'], to=TensorProto.UINT8),
        helper.make_node('Pad', ['g9', 'pads', 'sent'], ['G']),
        helper.make_node('Equal', ['G', 'rng'], ['output']),
    ]
    vi = [
        helper.make_tensor_value_info('s', TensorProto.FLOAT, [1, 10, 3, 3]),
        helper.make_tensor_value_info('s16', TensorProto.FLOAT16, [1, 10, 3, 3]),
        helper.make_tensor_value_info('idx3', TensorProto.FLOAT16, [1, 1, 3, 3]),
        helper.make_tensor_value_info('counts', TensorProto.FLOAT, [1, 10, 1, 1]),
        helper.make_tensor_value_info('mx', TensorProto.FLOAT, [1, 1, 1, 1]),
        helper.make_tensor_value_info('ismaxb', TensorProto.BOOL, [1, 10, 1, 1]),
        helper.make_tensor_value_info('ismaxf', TensorProto.FLOAT16, [1, 10, 1, 1]),
        helper.make_tensor_value_info('mfcv', TensorProto.FLOAT16, [1, 10, 1, 1]),
        helper.make_tensor_value_info('mfc', TensorProto.FLOAT16, [1, 1, 1, 1]),
        helper.make_tensor_value_info('mask3b', TensorProto.BOOL, [1, 1, 3, 3]),
        helper.make_tensor_value_info('mask3', TensorProto.FLOAT16, [1, 1, 3, 3]),
        helper.make_tensor_value_info('mask9', TensorProto.FLOAT16, [1, 1, 9, 9]),
        helper.make_tensor_value_info('idxt', TensorProto.FLOAT16, [1, 1, 9, 9]),
        helper.make_tensor_value_info('g9f', TensorProto.FLOAT16, [1, 1, 9, 9]),
        helper.make_tensor_value_info('g9', TensorProto.UINT8, [1, 1, 9, 9]),
        helper.make_tensor_value_info('G', TensorProto.UINT8, [1, 1, 30, 30]),
    ]
    graph = helper.make_graph(
        nodes, 'task304',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init, value_info=vi)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'wrong={wrong} mem={mem} params={params} '
          f'cost={(mem + params) if mem is not None else None} '
          f'points={points if points is None else round(points, 4)}')
    return wrong, mem, params, points


if __name__ == '__main__':
    build()
    verify()
