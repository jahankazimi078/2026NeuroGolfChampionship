#!/usr/bin/env python
"""Task 253 minimal rebuild.

Rule: 13x13 input holds four 3-cell L-trominoes (2x2 minus one corner) in
distinct colors, exactly one per missing-corner orientation. Output 4x4 places
each tromino at the corner whose missing corner faces the center; center 2x2
is background (color 0).

Key facts (verified over all 265 examples in numpy):
- For a tromino with bbox top-left (r,c): sum of its cell row indices = 3r+1
  (2 cells in top row -> goes to a TOP corner) or 3r+2 (bottom-heavy ->
  BOTTOM corner). Same for columns -> LEFT/RIGHT. So
  (sum_rows mod 3, sum_cols mod 3) in {1,2}^2 picks the corner, and the
  stamped 2x2-minus-corner pattern is determined by the same pair.
- Background channel 0 invariants: count = 157 (157 mod 3 = 1),
  sum of (y mod 3) over bg cells ≡ 0 (mod 3), sum of (x mod 3) ≡ 0 (mod 3).

Construction (opset 12, 8 nodes, mem 400 B, params 182, cost 582):
  Sy  = Einsum('bcyx,y->bc', input, YW)   YW[y] = 2*(y%3) + 2
  My  = Mod(Sy, 6.0, fmod=1)              colored: +2*3 cells == 0 mod 6 ->
                                          My = 2*(rowsum mod 3) in {2,4};
                                          ch0: 2*157 mod 6 = 2 -> My = 2;
                                          absent: 0
  Sx  = Einsum('bcyx,x->bc', input, XW)   XW[x] = x%3
  Mx  = Mod(Sx, 3.0, fmod=1)              colored: colsum mod 3 in {1,2};
                                          ch0/absent: 0
  code = Cast(My + Mx, int32)             absent 0, ch0 2, corners 3..6
                                          (always in [0,6]: My even <=4)
  G   = Gather(P (7,4,4) uint8, code)     -> (1,10,4,4) uint8
  output = Pad(G, [0,0,0,0,0,0,26,26])    -> (1,10,30,30) uint8 (free: output)

The +2 in YW is the channel-0 discriminator: each colored tromino has exactly
3 cells so the offset contributes 6 == 0 (mod 6) and is invisible; channel 0
has 157 cells so it contributes 314 == 2 (mod 6), separating ch0 (code 2,
center pattern) from absent channels (code 0, blank).
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w1/task253.onnx'


def build():
    YW = np.array([2.0 * (y % 3) + 2.0 for y in range(30)], np.float32)
    XW = np.array([float(x % 3) for x in range(30)], np.float32)

    # P[code] = 4x4 stamp. code: 0 absent, 1 unused, 2 ch0 center, 3 TL,
    # 4 TR, 5 BL, 6 BR (tromino drawn with missing corner facing center).
    P = np.zeros((7, 4, 4), np.uint8)
    P[2][1, 1] = P[2][1, 2] = P[2][2, 1] = P[2][2, 2] = 1          # center
    P[3][0, 0] = P[3][0, 1] = P[3][1, 0] = 1                       # TL
    P[4][0, 2] = P[4][0, 3] = P[4][1, 3] = 1                       # TR
    P[5][2, 0] = P[5][3, 0] = P[5][3, 1] = 1                       # BL
    P[6][2, 3] = P[6][3, 2] = P[6][3, 3] = 1                       # BR

    inits = [
        helper.make_tensor('yw', TensorProto.FLOAT, [30], YW),
        helper.make_tensor('xw', TensorProto.FLOAT, [30], XW),
        helper.make_tensor('c6', TensorProto.FLOAT, [], [6.0]),
        helper.make_tensor('c3', TensorProto.FLOAT, [], [3.0]),
        helper.make_tensor('pat', TensorProto.UINT8, [7, 4, 4], P.flatten()),
        helper.make_tensor('pads', TensorProto.INT64, [8],
                           [0, 0, 0, 0, 0, 0, 26, 26]),
    ]
    nodes = [
        helper.make_node('Einsum', ['input', 'yw'], ['sy'],
                         equation='bcyx,y->bc'),
        helper.make_node('Mod', ['sy', 'c6'], ['my'], fmod=1),
        helper.make_node('Einsum', ['input', 'xw'], ['sx'],
                         equation='bcyx,x->bc'),
        helper.make_node('Mod', ['sx', 'c3'], ['mx'], fmod=1),
        helper.make_node('Add', ['my', 'mx'], ['codef']),
        helper.make_node('Cast', ['codef'], ['code'], to=TensorProto.INT32),
        helper.make_node('Gather', ['pat', 'code'], ['g'], axis=0),
        helper.make_node('Pad', ['g', 'pads'], ['output'], mode='constant'),
    ]
    graph = helper.make_graph(
        nodes, 'task253',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(model, OUT)
    return OUT


if __name__ == '__main__':
    path = build()
    print('saved', path, os.path.getsize(path), 'bytes')
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(path, 253)
    print(f'wrong={wrong} mem={mem} params={params} '
          f'cost={mem + params if mem is not None else None} points={points}')
    ref = f'{ROOT}/best_solution/runs/53581199/models/task253.onnx'
    ok, agree, total = equivalent(path, ref, 253, n=800)
    print(f'equiv ok={ok} agree={agree}/{total}')
