#!/usr/bin/env python
"""task215: 3-row horizontal band tiled vertically with period 3, phase anchored at band top row r0.

Rule (verified 265/265 in numpy): out[i] = in[r0 + ((i - r0) mod 3)] for i < H, blank for i >= H,
where r0 = first row containing a non-zero color, H = input height. Output size == input size.

Construction (opset 17, Gather-based, index math in uint8 on (3,) vectors):
  band  = Conv(input, W(1,10,1,30); ch0 weight 0, ch1..9 weight 1)  -> (1,1,30,1) nonzero-color count/row
  bs    = Cast(Cast(band, bool), uint8)                             -> 0/1 per row (60 B, cheaper than Sign)
  r0    = Squeeze(Cast(ArgMax(bs, axis=2), uint8))                  -> first band row (scalar; first-max tie rule)
  idxb3 = Mod(iota3 - r0, 3) + r0     (iota3 = [30,31,32]: dividend stays positive, 30 = 0 mod 3)
  idxb  = Concat(idxb3 x10)           -> period-3 index pattern over 30 rows (0 params, beats Tile)
  total = ReduceMax(input, axes=[0,1,3])  -> rows < H have max 1
  idx   = Where(Cast(total,bool), idxb, 29)  -> blank rows >= H via all-zero row 29 (H<=20 in data;
                                                if H==30 cond is all-true so fallback unused)
  out   = Gather(input, Cast(idx,int32), axis=2)  -> final node, output (1,10,30,30) fp32 free

Score: wrong=0/265, mem=529, params=305, cost=834 (current model: 38094).
Equivalence vs best_solution/runs/53581199: all structure-preserving inputs agree (raw/color-perm/
translate 622/622); only mode-3 random scatter grids (no 3-row band -> out of distribution) disagree.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = ROOT + '/data/processed/rebuild_w1/task215.onnx'
TASK = 215


def build():
    wc = np.zeros((1, 10, 1, 30), dtype=np.float32)
    wc[0, 1:, 0, :] = 1.0
    inits = [
        helper.make_tensor('Wc', TensorProto.FLOAT, [1, 10, 1, 30], wc.ravel()),
        helper.make_tensor('iota3', TensorProto.UINT8, [3], np.arange(30, 33, dtype=np.uint8)),
        helper.make_tensor('three', TensorProto.UINT8, [], np.array([3], dtype=np.uint8)),
        helper.make_tensor('c29', TensorProto.UINT8, [], np.array([29], dtype=np.uint8)),
    ]
    nodes = [
        helper.make_node('Conv', ['input', 'Wc'], ['band']),
        helper.make_node('Cast', ['band'], ['bb'], to=TensorProto.BOOL),
        helper.make_node('Cast', ['bb'], ['bs'], to=TensorProto.UINT8),
        helper.make_node('ArgMax', ['bs'], ['r64'], axis=2, keepdims=0),
        helper.make_node('Cast', ['r64'], ['r8'], to=TensorProto.UINT8),
        helper.make_node('Squeeze', ['r8'], ['r0']),
        helper.make_node('Sub', ['iota3', 'r0'], ['d']),
        helper.make_node('Mod', ['d', 'three'], ['m']),
        helper.make_node('Add', ['m', 'r0'], ['idxb3']),
        helper.make_node('Concat', ['idxb3'] * 10, ['idxb'], axis=0),
        helper.make_node('ReduceMax', ['input'], ['total'], axes=[0, 1, 3], keepdims=0),
        helper.make_node('Cast', ['total'], ['cond'], to=TensorProto.BOOL),
        helper.make_node('Where', ['cond', 'idxb', 'c29'], ['idx8']),
        helper.make_node('Cast', ['idx8'], ['idx'], to=TensorProto.INT32),
        helper.make_node('Gather', ['input', 'idx'], ['output'], axis=2),
    ]
    graph = helper.make_graph(
        nodes, 'task215_band_tile',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


if __name__ == '__main__':
    build()
    sys.path.insert(0, ROOT + '/scripts')
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'wrong={wrong} mem={mem} params={params} cost={mem + params} points={points}')
    assert wrong == 0, 'model not exact!'
    cur = ROOT + '/best_solution/runs/53581199/models/task215.onnx'
    ok, agree, total = equivalent(OUT, cur, TASK, n=800)
    print(f'equiv ok={ok} agree={agree}/{total}')
