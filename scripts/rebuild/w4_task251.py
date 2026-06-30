#!/usr/bin/env python
"""task251 minimal ONNX rebuild (beats current cost 89780).

Rule (verified exact on all 266 train+test+arc-gen examples):
  Color-0 cells NOT reachable from the grid border via a 4-connected flood of
  0-cells become color 1 (the interior of a closed shape gets filled with 1);
  every other cell is unchanged.

Fixed-depth flood (no Loop), worked on a 16x16 top-left window (all grids are
<=12x12, top-left anchored, so 16 is a safe margin):
  is0      = window channel 0  (color-0 cells; 0 in pad)
  present  = ReduceSum(window over channels) -> 1 in real grid, 0 in pad
  passable = max(is0, 1-present)   (color-0 cells AND the all-0 pad ring)
  seed     = passable * border16   (border16 = 1 on the 16x16 boundary)
  reach    = ITERS x of  Min(passable, MaxPool3x3(reach))   (3x3 = 8-connected
             dilation clamped to passable; shapes are solid box outlines so the
             OUTSIDE 8-connected flood == 4-connected flood -- verified.  Max BFS
             depth is 12; ITERS=14 gives margin)
  enclosed = is0 * present * (1 - reach)
  delta    = enclosed * v  (v=(1,10,1,1): ch0=-1, ch1=+1), padded to 30x30
  output   = inp16 + delta   (turns enclosed 0-cells into color 1, threshold >0
             then selects exactly one channel)
All flood intermediates are (1,1,16,16) fp16.
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task251.onnx'
ITERS = 16
WIN = 14
FP16 = TensorProto.FLOAT16


def f16(name, arr):
    arr = np.asarray(arr, np.float16)
    return helper.make_tensor(name, FP16, list(arr.shape), arr.tobytes(), raw=True)


def build():
    nodes, inits = [], []

    # window = (1,10,WIN,WIN) top-left of input, cast to fp16
    inits += [
        helper.make_tensor('w_s', TensorProto.INT64, [2], [0, 0]),
        helper.make_tensor('w_e', TensorProto.INT64, [2], [WIN, WIN]),
        helper.make_tensor('w_ax', TensorProto.INT64, [2], [2, 3]),
    ]
    nodes.append(helper.make_node('Slice', ['input', 'w_s', 'w_e', 'w_ax'], ['win_f']))
    nodes.append(helper.make_node('Cast', ['win_f'], ['win'], to=FP16))

    # is0 = channel 0 of window
    inits += [
        helper.make_tensor('s0', TensorProto.INT64, [1], [0]),
        helper.make_tensor('e1', TensorProto.INT64, [1], [1]),
        helper.make_tensor('ax1', TensorProto.INT64, [1], [1]),
    ]
    nodes.append(helper.make_node('Slice', ['win', 's0', 'e1', 'ax1'], ['is0']))

    # present = ReduceSum over channels
    nodes.append(helper.make_node('ReduceSum', ['win'], ['present'],
                                  axes=[1], keepdims=1))

    # passable = max(is0, 1 - present)
    inits.append(f16('one', np.ones((1, 1, 1, 1), np.float16)))
    nodes.append(helper.make_node('Sub', ['one', 'present'], ['notpres']))
    nodes.append(helper.make_node('Max', ['is0', 'notpres'], ['pass']))

    # border16 from row/col constants via Max-broadcast
    rowv = np.zeros((1, 1, WIN, 1), np.float16); rowv[0, 0, 0, 0] = 1; rowv[0, 0, WIN - 1, 0] = 1
    colv = np.zeros((1, 1, 1, WIN), np.float16); colv[0, 0, 0, 0] = 1; colv[0, 0, 0, WIN - 1] = 1
    inits += [f16('rowv', rowv), f16('colv', colv)]
    nodes.append(helper.make_node('Max', ['rowv', 'colv'], ['border']))
    nodes.append(helper.make_node('Mul', ['pass', 'border'], ['r0']))

    cur = 'r0'
    for k in range(ITERS):
        mp, nxt = f'mp{k}', f'r{k+1}'
        nodes.append(helper.make_node('MaxPool', [cur], [mp],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                                      strides=[1, 1]))
        nodes.append(helper.make_node('Min', ['pass', mp], [nxt]))
        cur = nxt
    reach = cur

    nodes.append(helper.make_node('Sub', ['one', reach], ['notreach']))
    nodes.append(helper.make_node('Mul', ['is0', 'present'], ['ip']))
    nodes.append(helper.make_node('Mul', ['ip', 'notreach'], ['enc']))

    v = np.zeros((1, 10, 1, 1), np.float16); v[0, 0] = -1; v[0, 1] = 1
    inits.append(f16('v', v))
    nodes.append(helper.make_node('Mul', ['enc', 'v'], ['delta_w']))

    # apply delta on the window, then pad the result back to 30x30 (free output)
    nodes.append(helper.make_node('Add', ['win', 'delta_w'], ['out_w']))
    inits.append(helper.make_tensor('pad', TensorProto.INT64, [8],
                                    [0, 0, 0, 0, 0, 0, 30 - WIN, 30 - WIN]))
    nodes.append(helper.make_node('Pad', ['out_w', 'pad'], ['output'], mode='constant'))

    graph = helper.make_graph(
        nodes, 'task251',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', FP16, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    import json
    from collections import deque
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task251.json'))

    def truth(i):
        H, W = i.shape; reach = np.zeros((H, W), bool); q = deque()
        for r in range(H):
            for c in range(W):
                if (r in (0, H - 1) or c in (0, W - 1)) and i[r, c] == 0:
                    reach[r, c] = True; q.append((r, c))
        while q:
            r, c = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and i[nr, nc] == 0 and not reach[nr, nc]:
                    reach[nr, nc] = True; q.append((nr, nc))
        o = i.copy(); o[(i == 0) & (~reach)] = 1; return o

    def dil3(r):
        out = r.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                src = np.zeros_like(r)
                src[max(0, -dr):WIN - max(0, dr), max(0, -dc):WIN - max(0, dc)] = \
                    r[max(0, dr):WIN - max(0, -dr), max(0, dc):WIN - max(0, -dc)]
                out = np.maximum(out, src)
        return out

    border = np.zeros((WIN, WIN), np.float32); border[0] = 1; border[WIN - 1] = 1
    border[:, 0] = 1; border[:, WIN - 1] = 1

    bad = 0; tot = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            i = np.array(ex['input']); H, W = i.shape; tot += 1
            assert H <= WIN and W <= WIN
            isc0 = np.zeros((WIN, WIN), np.float32); isc0[:H, :W] = (i == 0)
            present = np.zeros((WIN, WIN), np.float32); present[:H, :W] = 1
            passable = np.maximum(isc0, 1 - present)
            r = passable * border
            for _ in range(ITERS):
                r = np.minimum(passable, dil3(r))
            enc = isc0 * present * (1 - r)
            P = np.zeros((WIN, WIN), np.float32); P[:H, :W] = i
            o = P.copy(); o[enc > 0] = 1
            if not np.array_equal(o[:H, :W], truth(i)):
                bad += 1
    print(f'numpy sim: {bad} wrong of {tot}')
    return bad == 0


def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 251)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={mem + params} points={points:.4f}')
    assert wrong == 0, 'not exact'


if __name__ == '__main__':
    main()
