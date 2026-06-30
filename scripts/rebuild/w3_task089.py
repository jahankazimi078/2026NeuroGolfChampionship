#!/usr/bin/env python
"""task089 minimal ONNX rebuild.

Rule (verified 267/267 in numpy on train+test+arc-gen):
Per anchor color ac in {2,3} there is exactly one multicell "template" shape that
contains a single anchor cell of color ac (the only cell of that color in a
connected component of size>1); every *isolated* dot of color ac (a single-cell
component) receives a stamped copy of that template, the template anchored at the
dot.  ac=2 copies are horizontally mirrored, ac=3 copies are the original.
Copies never collide.  Grids are 13x13.

ONNX formulation (no labeling / no banned ops; all shapes static):
  idx  = Conv1x1(input,[0..9]) cropped to 13x13          color-index plane
  nz   = idx>0 ;  nb = Conv(nz, 3x3 ring)                nonzero 8-neighbour count
  idxp = Pad(idx, 2)                                     once, shared
  per ac in {2,3}:
    isc    = idx==ac ; anchor = isc&(nb>=1) ; dot = isc&(nb<1)
    (ar,ac)= ArgMax of anchor row/col projections
    W5     = idxp[ar:ar+5, aco:aco+5]   (1,1,5,5)        5x5 window at the anchor
    comp5  = center seed grown 4x within (W5>0)          drop foreign-component cells
    P      = W5*comp5  (ac=2 -> flip horizontally)       the template patch
    shifted= Conv(dot, shift-bank (25,1,5,5), pads=2)    25 translated dot copies
    stamp  = ReduceSum(P_flat[1,25,1,1]*shifted, axis=1) dot convolved with P
    out    = Where(stamp>0, stamp, out)
  Pad out to 30x30 with sentinel 99; Equal vs [0..9] -> bool (1,10,30,30) output.

fp16 used for the big shifted-dot Conv tensors (values are tiny ints, exact).
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w3/task089.onnx'
TASK = 89
N = 13
F16 = TensorProto.FLOAT16


def _f16(arr, name):
    return numpy_helper.from_array(arr.astype(np.float16), name)


def build():
    colormap = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    ring = np.zeros((1, 1, 3, 3), np.float32)
    for u in range(3):
        for v in range(3):
            if (u, v) != (1, 1):
                ring[0, 0, u, v] = 1.0
    # im2col index matrix G (25,169): for offset k=(dy,dx) and output cell
    # m=(rm,cm) in 13x13, D[k,m] = dotp[rm-dy+2, cm-dx+2] where dotp is the
    # dot map zero-padded by 2 (17x17) and flattened.  stamp = P_flat @ D.
    # dot is flattened to (169,) with a sentinel 0 appended at index 169;
    # offsets that read outside the grid map to that sentinel.
    offs = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
    G = np.full((25, N * N), N * N, np.int64)
    for k, (dy, dx) in enumerate(offs):
        for m in range(N * N):
            rm, cm = divmod(m, N)
            sr, sc = rm - dy, cm - dx
            if 0 <= sr < N and 0 <= sc < N:
                G[k, m] = sr * N + sc

    init = [
        numpy_helper.from_array(colormap, 'colormap'),          # fp32
        _f16(ring, 'ring'),
        numpy_helper.from_array(G, 'Gmat'),
        numpy_helper.from_array(np.array([N * N], np.int64), 'shp169'),
        numpy_helper.from_array(np.array([1, 25], np.int64), 'shp1x25'),
        numpy_helper.from_array(np.array([1, 1, N, N], np.int64), 'shp13'),
        numpy_helper.from_array(np.array(0, np.float16), 'zeroh'),
        numpy_helper.from_array(np.array([0], np.float16), 'zeroh1'),
        numpy_helper.from_array(np.array(1, np.float16), 'oneh'),
        numpy_helper.from_array(np.arange(5, dtype=np.int64), 'ar5'),
        numpy_helper.from_array(np.array([1], np.int64), 'one_i'),
        numpy_helper.from_array(np.array(99, np.uint8), 'sentu8'),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N],
                                        np.int64), 'fpad'),
        numpy_helper.from_array(np.array([0, 0, 2, 2, 0, 0, 2, 2], np.int64),
                                'pad2'),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), 'rng10u8'),
        numpy_helper.from_array(np.array([0, 0], np.int64), 'sl_s'),
        numpy_helper.from_array(np.array([N, N], np.int64), 'sl_e'),
        numpy_helper.from_array(np.array([2, 3], np.int64), 'sl_a'),
        # 5x5 center seed
        _f16(_seed5(), 'seed5'),
        # horizontal-flip slice consts
        numpy_helper.from_array(np.array([4], np.int64), 'flip_s'),
        numpy_helper.from_array(np.array([-100], np.int64), 'flip_e'),
        numpy_helper.from_array(np.array([3], np.int64), 'flip_a'),
        numpy_helper.from_array(np.array([-1], np.int64), 'flip_t'),
    ]

    nodes = []
    nodes.append(helper.make_node('Conv', ['input', 'colormap'], ['idx30']))
    nodes.append(helper.make_node('Slice', ['idx30', 'sl_s', 'sl_e', 'sl_a'],
                                  ['idx32']))
    nodes.append(helper.make_node('Cast', ['idx32'], ['idx'], to=F16))
    nodes.append(helper.make_node('Greater', ['idx', 'zeroh'], ['nzb']))
    nodes.append(helper.make_node('Cast', ['nzb'], ['nz'], to=F16))
    nodes.append(helper.make_node('Conv', ['nz', 'ring'], ['nb'],
                                  pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Pad', ['idx', 'pad2', 'zeroh'], ['idxp']))
    # shared "has a nonzero 8-neighbour" mask (1 at anchors, 0 at isolated dots)
    nodes.append(helper.make_node('GreaterOrEqual', ['nb', 'oneh'], ['hb']))
    nodes.append(helper.make_node('Cast', ['hb'], ['hbf'], to=F16))

    out_name = 'idx'
    for ac in [2, 3]:
        mir = (ac == 2)
        p = f'c{ac}_'
        init.append(numpy_helper.from_array(np.array(ac, np.float16), p + 'ac'))
        nodes.append(helper.make_node('Equal', ['idx', p + 'ac'], [p + 'iscb']))
        nodes.append(helper.make_node('Cast', [p + 'iscb'], [p + 'isc'], to=F16))
        nodes.append(helper.make_node('Mul', [p + 'isc', 'hbf'],
                                      [p + 'anchor']))
        nodes.append(helper.make_node('Sub', [p + 'isc', p + 'anchor'],
                                      [p + 'dot']))
        # anchor row/col
        nodes.append(helper.make_node('ReduceMax', [p + 'anchor'], [p + 'rm'],
                                      axes=[3], keepdims=0))
        nodes.append(helper.make_node('ArgMax', [p + 'rm'], [p + 'ar'], axis=2,
                                      keepdims=0))
        nodes.append(helper.make_node('ReduceMax', [p + 'anchor'], [p + 'cm'],
                                      axes=[2], keepdims=0))
        nodes.append(helper.make_node('ArgMax', [p + 'cm'], [p + 'aco'], axis=2,
                                      keepdims=0))
        nodes.append(helper.make_node('Reshape', [p + 'ar', 'one_i'],
                                      [p + 'arr']))
        nodes.append(helper.make_node('Reshape', [p + 'aco', 'one_i'],
                                      [p + 'acc']))
        nodes.append(helper.make_node('Add', [p + 'arr', 'ar5'], [p + 'ridx']))
        nodes.append(helper.make_node('Add', [p + 'acc', 'ar5'], [p + 'cidx']))
        nodes.append(helper.make_node('Gather', ['idxp', p + 'ridx'],
                                      [p + 'grow'], axis=2))
        nodes.append(helper.make_node('Gather', [p + 'grow', p + 'cidx'],
                                      [p + 'W5'], axis=3))          # (1,1,5,5)
        # clean window: keep cells 8-connected to the center
        nodes.append(helper.make_node('Greater', [p + 'W5', 'zeroh'],
                                      [p + 'nz5b']))
        nodes.append(helper.make_node('Cast', [p + 'nz5b'], [p + 'nz5'], to=F16))
        cur = 'seed5'
        for s in range(4):
            mp = f'{p}d{s}'
            nodes.append(helper.make_node('MaxPool', [cur], [mp],
                                          kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
            nx = f'{p}c{s}'
            nodes.append(helper.make_node('Mul', [mp, p + 'nz5'], [nx]))
            cur = nx
        nodes.append(helper.make_node('Mul', [p + 'W5', cur], [p + 'P0']))
        Pname = p + 'P0'
        if mir:
            nodes.append(helper.make_node(
                'Slice', [Pname, 'flip_s', 'flip_e', 'flip_a', 'flip_t'],
                [p + 'P']))
            Pname = p + 'P'
        nodes.append(helper.make_node('Reshape', [Pname, 'shp1x25'], [p + 'Pf']))
        # im2col stamp: dotf = [flatten(dot), 0] (170,); D = dotf[Gmat] (25,169);
        # stamp = P_flat @ D.
        nodes.append(helper.make_node('Reshape', [p + 'dot', 'shp169'],
                                      [p + 'dotr']))               # (169,)
        nodes.append(helper.make_node('Concat', [p + 'dotr', 'zeroh1'],
                                      [p + 'dotf'], axis=0))        # (170,)
        nodes.append(helper.make_node('Gather', [p + 'dotf', 'Gmat'],
                                      [p + 'D']))                  # (25,169)
        nodes.append(helper.make_node('MatMul', [p + 'Pf', p + 'D'],
                                      [p + 'stampf']))             # (1,169)
        nodes.append(helper.make_node('Reshape', [p + 'stampf', 'shp13'],
                                      [p + 'stamp']))
        # stamps are >=0 and land on background (idx==0) or on their own dot
        # (value == stamp center == ac), so Max(prev, stamp) == overwrite.
        nxt = p + 'out'
        nodes.append(helper.make_node('Max', [out_name, p + 'stamp'], [nxt]))
        out_name = nxt

    # cast index plane to uint8, pad to 30x30 with sentinel 99, one-hot via
    # Equal vs [0..9] = FREE bool output (pad region 99 matches nothing).
    nodes.append(helper.make_node('Cast', [out_name], ['outu8'],
                                  to=TensorProto.UINT8))
    nodes.append(helper.make_node('Pad', ['outu8', 'fpad', 'sentu8'], ['outpad']))
    nodes.append(helper.make_node('Equal', ['outpad', 'rng10u8'], ['output']))

    graph = helper.make_graph(
        nodes, 'task089',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def _seed5():
    s = np.zeros((1, 1, 5, 5), np.float32)
    s[0, 0, 2, 2] = 1.0
    return s


def main():
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    c = (mem + params) if mem is not None else None
    print(f'score_model: wrong={wrong} mem={mem} params={params} cost={c} '
          f'points={(points if points is not None else -1):.4f}')


if __name__ == '__main__':
    main()
