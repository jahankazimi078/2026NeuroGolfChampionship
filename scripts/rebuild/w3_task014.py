#!/usr/bin/env python
"""Task 14 minimal ONNX rebuild (family=crop). Beat current cost 39049 (~14.43 pts).

Rule (verified 266/266 in numpy): every grid contains exactly TWO colored blocks
(two distinct nonzero colors), separated by zero gaps. The "odd-one-out" is the
color with the FEWEST pixels; output is that color's bounding-box crop. The bbox
of the minority color contains only that color and 0 (no other color leaks in),
and the bbox is fully spanned (every row/col of the bbox contains the color), so
height = #rows containing the color, width = #cols containing it, and the bbox
top-left = (first row with the color, first col with it).

Graph (opset 12). All shapes static; small uint8/bool intermediates.
  cnt    = ReduceSum(input, axes=[2,3])            (1,10,1,1) f32   per-color count
  pres   = Greater(cnt, 0)                         (1,10,1,1) bool  present colors
  okc    = And(pres, notch0)                       (1,10,1,1) bool  present & color>=1
  cm     = Where(okc, cnt, BIG)                    (1,10,1,1) f32   absent/ch0 -> BIG
  oc     = ArgMin(cm, axis=1, keepdims=0)          (1,1,1) int64    minority color
  ocs    = Squeeze(oc) -> scalar; ocu = Cast u8
  M      = Gather(input, ocs, axis=1)              (1,1,30,30) f32  minority mask {0,1}
  ranyf  = ReduceMax(M, axis=3)                    (1,1,30,1) f32   row has color
  canyf  = ReduceMax(M, axis=2)                    (1,1,1,30) f32   col has color
  rany   = Cast ranyf -> bool ; cany likewise
  rmin   = ArgMax(rany, axis=2, keepdims=0)        first row with color  (scalar)
  cmin   = ArgMax(cany, axis=3, keepdims=0)        first col with color  (scalar)
  h      = ReduceSum(ranyf, axes=[2])              bbox height (rows are contiguous)
  w      = ReduceSum(canyf, axes=[3])              bbox width
  ridx   = Clip(arange30 + rmin, 0, 29)            (30,) int64  gather rows
  cidx   = Clip(arange30 + cmin, 0, 29)            (30,) int64  gather cols
  Mr     = Gather(M, ridx, axis=2)                 (1,1,30,30) f32  shift up
  Ms     = Gather(Mr, cidx, axis=3)                (1,1,30,30) f32  shift left
  insR   = Less(arangeR(30,1), h)                  (30,1) bool inside-row
  insC   = Less(arangeC(1,30), w)                  (1,30) bool inside-col
  inside = And(insR, insC)                         (30,30) bool inside bbox
  Lfg    = Where(Mb, ocu, u0)                       (1,1,30,30) u8  oc on color cells
  L      = Where(inside, Lfg, sent)                (1,1,30,30) u8  outside -> 255
  output = Equal(L, rng)                           (1,10,30,30) bool (FREE)
The shift gathers run on a bool mask (Mbool) so the (1,1,30,30) shift tensors are
1-byte, not fp32. cost = 9961 mem + 117 params = 10078 (15.78 pts) vs 39049 base.
Channel c fires iff L==c: channel oc on color cells, channel 0 on inside-bg,
sentinel 255 outside matches no channel (all <=0 in pad region).
"""
import sys
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w3/task014.onnx'
TASK = 14


def build():
    notch0 = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1], bool).reshape(1, 10, 1, 1)
    rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)
    init = [
        numpy_helper.from_array(notch0, 'notch0'),
        numpy_helper.from_array(np.array(1e9, np.float32), 'BIG'),
        numpy_helper.from_array(np.arange(30, dtype=np.int32), 'ar30'),
        numpy_helper.from_array(np.array(0, np.int32), 'i0'),
        numpy_helper.from_array(np.array(29, np.int32), 'i29'),
        numpy_helper.from_array(np.array([1], np.int64), 'sh1'),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(30, 1), 'arR'),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 30), 'arC'),
        numpy_helper.from_array(np.array(255, np.uint8), 'sent'),
        numpy_helper.from_array(np.array(0, np.uint8), 'u0'),
        numpy_helper.from_array(rng, 'rng'),
    ]
    init.append(numpy_helper.from_array(np.array(0.0, np.float32), 'f0'))
    nodes = [
        helper.make_node('ReduceSum', ['input'], ['cnt'],
                         axes=[2, 3], keepdims=1),
        helper.make_node('Greater', ['cnt', 'f0'], ['pres']),
        helper.make_node('And', ['pres', 'notch0'], ['okc']),
        helper.make_node('Where', ['okc', 'cnt', 'BIG'], ['cm']),
        helper.make_node('ArgMin', ['cm'], ['ockd'], axis=1, keepdims=1),
        # ockd (1,1,1,1) int64 -> (1,) gather index and scalar uint8 value
        helper.make_node('Reshape', ['ockd', 'sh1'], ['ocs1']),
        helper.make_node('Squeeze', ['ockd'], ['ocs']),
        helper.make_node('Cast', ['ocs'], ['ocu'], to=TensorProto.UINT8),
        # minority mask M (1,1,30,30) fp32; cast to bool for the cheap shifts
        helper.make_node('Gather', ['input', 'ocs1'], ['M'], axis=1),
        helper.make_node('Cast', ['M'], ['Mbool'], to=TensorProto.BOOL),
        # row/col any
        helper.make_node('ReduceMax', ['M'], ['ranyf'], axes=[3], keepdims=1),
        helper.make_node('ReduceMax', ['M'], ['canyf'], axes=[2], keepdims=1),
        # rmin / cmin (first index of the max=1 in the {0,1} any-vector)
        helper.make_node('ArgMax', ['ranyf'], ['rminkd'], axis=2, keepdims=0),
        helper.make_node('ArgMax', ['canyf'], ['cminkd'], axis=3, keepdims=0),
        helper.make_node('Squeeze', ['rminkd'], ['rmin64']),
        helper.make_node('Squeeze', ['cminkd'], ['cmin64']),
        helper.make_node('Cast', ['rmin64'], ['rmin'], to=TensorProto.INT32),
        helper.make_node('Cast', ['cmin64'], ['cmin'], to=TensorProto.INT32),
        # h / w (contiguous bbox -> count of any-rows/cols), as scalars
        helper.make_node('ReduceSum', ['ranyf'], ['hkd'], axes=[2], keepdims=0),
        helper.make_node('ReduceSum', ['canyf'], ['wkd'], axes=[3], keepdims=0),
        helper.make_node('Squeeze', ['hkd'], ['h11']),
        helper.make_node('Squeeze', ['wkd'], ['w11']),
        # gather index vectors
        helper.make_node('Add', ['ar30', 'rmin'], ['radd']),
        helper.make_node('Add', ['ar30', 'cmin'], ['cadd']),
        helper.make_node('Clip', ['radd', 'i0', 'i29'], ['ridx']),
        helper.make_node('Clip', ['cadd', 'i0', 'i29'], ['cidx']),
        helper.make_node('Gather', ['Mbool', 'ridx'], ['Mr'], axis=2),
        helper.make_node('Gather', ['Mr', 'cidx'], ['Mb'], axis=3),
        # inside-bbox mask
        helper.make_node('Less', ['arR', 'h11'], ['insR']),
        helper.make_node('Less', ['arC', 'w11'], ['insC']),
        helper.make_node('And', ['insR', 'insC'], ['inside']),
        # label map L: oc on color cells, 0 inside-bg, 255 outside bbox
        helper.make_node('Where', ['Mb', 'ocu', 'u0'], ['Lfg']),
        helper.make_node('Where', ['inside', 'Lfg', 'sent'], ['L']),
        helper.make_node('Equal', ['L', 'rng'], ['output']),
    ]
    graph = helper.make_graph(
        nodes, 'task014',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(model, OUT)
    return model


def main():
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={cost} points={points}')


if __name__ == '__main__':
    main()
