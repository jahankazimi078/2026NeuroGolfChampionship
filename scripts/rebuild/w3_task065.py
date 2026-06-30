#!/usr/bin/env python
"""task065: NxN grid (N in {3,5,..,15}) split by a full uniform cross at row/col
m=(N-1)/2 into four m x m quadrants; output the quadrant that contains the unique
anomaly cell (the color whose GLOBAL count is exactly 1; may be color 0).

Rule (verified 266/266 in numpy): let rare = the single color with total count 1,
at position (r,c) (never on the cross). Quadrant offset r0 = (r>m)?(m+1):0,
c0 = (c>m)?(m+1):0. Output = input[r0:r0+m, c0:c0+m] placed at the top-left;
every cell outside the m x m region is all-zero (matches harness output padding).

Construction (opset 12). Work in a single (color+1) index plane so the two gathers
touch only (1,1,16,16) tensors, then re-expand to one-hot for free at the output:
  cnt    = ReduceSum(input, axes=[0,2,3])         (10,)  count per color
  rare   = Equal(cnt, 1)  -> Cast float           (1,10) the anomaly color selector
  rowcnt = ReduceSum(input, axes=[0,3])           (10,30) color x row
  colcnt = ReduceSum(input, axes=[0,2])           (10,30) color x col
  rowind = MatMul(rare, rowcnt)                    (1,30) one-hot at anomaly row r
  colind = MatMul(rare, colcnt)                    (1,30) one-hot at anomaly col c
  r,c    = ReduceSum(ind * iota30)                 scalars
  rowtot = ReduceSum(input, axes=[0,1,3])          (30,) cells per row = N on present rows
  N      = ReduceSum(Cast(rowtot>0))               grid size (odd)
  m      = (N-1)/2 ; r0 = (r>m)?(m+1):0 ; c0 = (c>m)?(m+1):0
  ridx[i]= Min((i<m)?(r0+i):15, 15) ; cidx likewise (16,) gather idx; 15 = pad row/col
  g      = Conv(input, W=[1..10])                  (1,1,30,30) color+1 (pad cells -> 0)
  gu     = Cast(g, uint8)                          (1,1,30,30) uint8 index plane
  gsl    = Slice gu to (1,1,16,16)
  gr,gc  = Gather rows then cols                   (1,1,16,16) selected quadrant index
  gp     = Pad gc to (1,1,30,30) value 0
  output = Equal(gp, [1..10] as (1,10,1,1) uint8)  (1,10,30,30) bool one-hot (FREE)
Pad cells of the original grid (and gather index 15, and the Pad border) have g=0,
which equals none of 1..10 -> all channels off there (correct all-zero outside grid).
N<=15 so index 15 in a 16x16 slice is always a pad cell (all-zero). The Min-clamp is
a no-op on valid task inputs (max real index 2m<=14) but prevents OOB Gather crashes
on malformed off-distribution grids. Verified wrong=0 on all 266 examples;
cost mem+params = 9894+85 = 9979 (current model 34763).
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = ROOT + '/data/processed/rebuild_w3/task065.onnx'
TASK = 65


def build():
    wconv = np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1)  # color+1
    onehot_k = np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1)
    inits = [
        helper.make_tensor('one_f', TensorProto.FLOAT, [], [1.0]),
        helper.make_tensor('zero_i', TensorProto.INT32, [], [0]),
        helper.make_tensor('two_i', TensorProto.INT32, [], [2]),
        helper.make_tensor('one_i', TensorProto.INT32, [], [1]),
        helper.make_tensor('c15', TensorProto.INT32, [], [15]),
        helper.make_tensor('iota30f', TensorProto.FLOAT, [1, 30],
                           np.arange(30, dtype=np.float32)),
        helper.make_tensor('iota16i', TensorProto.INT32, [16],
                           np.arange(16, dtype=np.int32)),
        helper.make_tensor('Wconv', TensorProto.FLOAT, [1, 10, 1, 1], wconv.ravel()),
        helper.make_tensor('Konehot', TensorProto.UINT8, [1, 10, 1, 1],
                           np.arange(1, 11, dtype=np.uint8).ravel()),
        helper.make_tensor('sl_start', TensorProto.INT64, [2], [0, 0]),
        helper.make_tensor('sl_end', TensorProto.INT64, [2], [16, 16]),
        helper.make_tensor('sl_axes', TensorProto.INT64, [2], [2, 3]),
        helper.make_tensor('pads', TensorProto.INT64, [8],
                           [0, 0, 0, 0, 0, 0, 14, 14]),
    ]
    nodes = [
        # --- rare (anomaly) color selector ---
        helper.make_node('ReduceSum', ['input'], ['cnt'], axes=[0, 2, 3], keepdims=0),  # (10,)
        helper.make_node('Equal', ['cnt', 'one_f'], ['rareb']),                    # (10,) bool
        helper.make_node('Cast', ['rareb'], ['rare0'], to=TensorProto.FLOAT),      # (10,)
        helper.make_node('Unsqueeze', ['rare0'], ['rare'], axes=[0]),              # (1,10)
        # --- anomaly row r ---
        helper.make_node('ReduceSum', ['input'], ['rowcnt'], axes=[0, 3], keepdims=0),  # (10,30)
        helper.make_node('MatMul', ['rare', 'rowcnt'], ['rowind']),                # (1,30) one-hot row
        helper.make_node('Mul', ['rowind', 'iota30f'], ['rprod']),
        helper.make_node('ReduceSum', ['rprod'], ['rf'], keepdims=0),
        helper.make_node('Cast', ['rf'], ['r'], to=TensorProto.INT32),
        # --- anomaly col c ---
        helper.make_node('ReduceSum', ['input'], ['colcnt'], axes=[0, 2], keepdims=0),  # (10,30)
        helper.make_node('MatMul', ['rare', 'colcnt'], ['colind']),                # (1,30) one-hot col
        helper.make_node('Mul', ['colind', 'iota30f'], ['cprod']),
        helper.make_node('ReduceSum', ['cprod'], ['cf'], keepdims=0),
        helper.make_node('Cast', ['cf'], ['c'], to=TensorProto.INT32),
        # --- grid size N and m=(N-1)/2 ---
        helper.make_node('ReduceSum', ['input'], ['rowtot'], axes=[0, 1, 3], keepdims=0),  # (30,)
        helper.make_node('Cast', ['rowtot'], ['rowpres_b'], to=TensorProto.BOOL),
        helper.make_node('Cast', ['rowpres_b'], ['rowpres'], to=TensorProto.FLOAT),
        helper.make_node('ReduceSum', ['rowpres'], ['Nf'], keepdims=0),
        helper.make_node('Cast', ['Nf'], ['N'], to=TensorProto.INT32),
        helper.make_node('Sub', ['N', 'one_i'], ['Nm1']),
        helper.make_node('Div', ['Nm1', 'two_i'], ['m']),                          # (N-1)/2
        helper.make_node('Add', ['m', 'one_i'], ['mp1']),
        # --- quadrant offsets r0, c0 ---
        helper.make_node('Greater', ['r', 'm'], ['rbig']),
        helper.make_node('Where', ['rbig', 'mp1', 'zero_i'], ['r0']),
        helper.make_node('Greater', ['c', 'm'], ['cbig']),
        helper.make_node('Where', ['cbig', 'mp1', 'zero_i'], ['c0']),
        # --- gather index vectors (len 16; i>=m -> pad index 15) ---
        helper.make_node('Less', ['iota16i', 'm'], ['inrow']),
        helper.make_node('Add', ['iota16i', 'r0'], ['rshift']),
        helper.make_node('Where', ['inrow', 'rshift', 'c15'], ['ridx0']),
        helper.make_node('Min', ['ridx0', 'c15'], ['ridx']),   # clamp to pad index 15 (no-op on valid data)
        helper.make_node('Add', ['iota16i', 'c0'], ['cshift']),
        helper.make_node('Where', ['inrow', 'cshift', 'c15'], ['cidx0']),
        helper.make_node('Min', ['cidx0', 'c15'], ['cidx']),
        # --- single-plane color+1 index (uint8), slice, two gathers, one-hot, pad ---
        helper.make_node('Conv', ['input', 'Wconv'], ['g']),                       # (1,1,30,30) float
        helper.make_node('Cast', ['g'], ['gu'], to=TensorProto.UINT8),             # (1,1,30,30) uint8
        helper.make_node('Slice', ['gu', 'sl_start', 'sl_end', 'sl_axes'], ['gsl']),  # (1,1,16,16)
        helper.make_node('Gather', ['gsl', 'ridx'], ['gr'], axis=2),               # (1,1,16,16)
        helper.make_node('Gather', ['gr', 'cidx'], ['gc'], axis=3),                # (1,1,16,16)
        helper.make_node('Pad', ['gc', 'pads'], ['gp'], mode='constant'),          # (1,1,30,30) uint8, pad=0
        helper.make_node('Equal', ['gp', 'Konehot'], ['output']),                  # (1,10,30,30) bool (FREE)
    ]
    graph = helper.make_graph(
        nodes, 'task065_quadrant',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


if __name__ == '__main__':
    build()
    sys.path.insert(0, ROOT + '/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'wrong={wrong} mem={mem} params={params} cost={mem + params} points={points}')
