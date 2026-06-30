#!/usr/bin/env python3
"""Task 057 minimal ONNX rebuild.

Rule (verified on all 265 examples): input is always an 8x8 grid containing one
single-colored object whose nonzero-cell bounding box is exactly 3x3. Output 3x6 =
the 3x3 bbox crop tiled twice horizontally.

Construction (exploits the fixed 8x8 grid + single color invariants):
  - color c       = ArgMax(per-channel presence, select_last_index) -> last present
                    channel (channel 0 = background always present, object color > 0)
  - bbox row/col  = ArgMin over row/col profiles of channel-0 within the 8x8 slice
                    (channel 0 is 1 on background, 0 on object cells; grid is always
                    exactly 8x8 so the slice never sees outside-grid zeros)
  - crop          = two tiny Gathers on the uint8-cast channel-0 slice
  - color values  = Where(bgmask, 0, c)  (uint8)
  - one-hot       = Equal(tiled values, iota(10,1,1)) -> bool (1,10,3,6)
  - final Pad to (1,10,30,30) bool: last node's output is FREE in the harness.

Cost: mem 698 + params 30 = 728 (vs current 29304).
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = os.path.join(ROOT, 'data/processed/rebuild_w1/task057.onnx')
TASK = 57


def build():
    f32, u8, i64, i32, b8 = (TensorProto.FLOAT, TensorProto.UINT8, TensorProto.INT64,
                             TensorProto.INT32, TensorProto.BOOL)

    inits = [
        helper.make_tensor('sl_st', i64, [4], [0, 0, 0, 0]),
        helper.make_tensor('sl_en', i64, [4], [1, 1, 8, 8]),
        # bbox offsets, shifted by -8: Gather index -8+j on a length-8 axis is j, and
        # ArgMin in 0..7 always yields in-bounds [-8,-1] (no crash on OOD inputs).
        helper.make_tensor('k3', i32, [3], [-8, -7, -6]),
        helper.make_tensor('zero', u8, [], [0]),
        helper.make_tensor('iota', u8, [10, 1, 1], list(range(10))),
        helper.make_tensor('pads', i64, [8], [0, 0, 0, 0, 0, 0, 27, 24]),
    ]

    nodes = [
        # object color = last present channel
        helper.make_node('ReduceMax', ['input'], ['pres'], axes=[2, 3], keepdims=0),     # (1,10) f32
        helper.make_node('ArgMax', ['pres'], ['ci'], axis=1, keepdims=0,
                         select_last_index=1),                                           # (1,) i64
        helper.make_node('Cast', ['ci'], ['cc'], to=u8),                                 # (1,) u8
        # channel-0 of the 8x8 grid: 1 = background, 0 = object
        helper.make_node('Slice', ['input', 'sl_st', 'sl_en'], ['c0f']),                 # (1,1,8,8) f32
        helper.make_node('Cast', ['c0f'], ['c0'], to=u8),                                # (1,1,8,8) u8
        # bbox left col / top row = first profile position containing an object cell
        helper.make_node('ReduceMin', ['c0'], ['cm'], axes=[1, 2], keepdims=0),          # (1,8) u8
        helper.make_node('ArgMin', ['cm'], ['ca'], axis=1, keepdims=0),                  # (1,) i64
        helper.make_node('Add', ['ca', 'k3'], ['cols']),                                 # (3,) i64
        helper.make_node('ReduceMin', ['c0'], ['rm'], axes=[1, 3], keepdims=0),          # (1,8) u8
        helper.make_node('ArgMin', ['rm'], ['ra'], axis=1, keepdims=0),                  # (1,) i64
        helper.make_node('Add', ['ra', 'k3'], ['rows']),                                 # (3,) i64
        # 3x3 crop of the background mask
        helper.make_node('Gather', ['c0', 'cols'], ['g1'], axis=3),                      # (1,1,8,3) u8
        helper.make_node('Gather', ['g1', 'rows'], ['g2'], axis=2),                      # (1,1,3,3) u8
        # color-value crop: 0 on background, c on object
        helper.make_node('Cast', ['g2'], ['bg'], to=b8),                                 # (1,1,3,3) bool
        helper.make_node('Where', ['bg', 'zero', 'cc'], ['cv']),                         # (1,1,3,3) u8
        # tile twice horizontally, expand to one-hot, pad to the free 30x30 output
        helper.make_node('Concat', ['cv', 'cv'], ['t'], axis=3),                         # (1,1,3,6) u8
        helper.make_node('Equal', ['t', 'iota'], ['eq']),                                # (1,10,3,6) bool
        helper.make_node('Pad', ['eq', 'pads'], ['output']),                             # (1,10,30,30) bool FREE
    ]

    graph = helper.make_graph(
        nodes, 'task057',
        [helper.make_tensor_value_info('input', f32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', b8, [1, 10, 30, 30])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    model = build()
    onnx.save(model, OUT)
    print('saved', OUT, os.path.getsize(OUT), 'bytes')

    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'wrong={wrong} mem={mem} params={params} cost={mem + params} points={points}')
    assert wrong == 0, 'model is not exact on all examples'

    ref = os.path.join(ROOT, 'best_solution/runs/53581199/models/task057.onnx')
    ok, agree, total = equivalent(OUT, ref, TASK, n=800)
    print(f'equivalent ok={ok} agree={agree}/{total}')


if __name__ == '__main__':
    main()
