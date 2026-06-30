#!/usr/bin/env python
"""task374 minimal ONNX rebuild.

Rule (verified exact on all 267 examples = 4 train + 1 test + 262 arc-gen):
  Input is a 10x10 grid containing exactly three straight line segments of color 5
  (horizontal or vertical, possibly sharing rows/cols).  The three segments always
  have DISTINCT lengths.  Recolor each segment by its length rank:
      longest  -> 1 ,  middle -> 4 ,  shortest -> 2 .
  Background (color 0) stays 0.

Method (all tensors are 10x10, fp16/bool -> tiny):
  g = input channel 5 (10x10).  Per-cell run length along each axis is
  left_inclusive + right_inclusive - 1, where the inclusive consecutive-5 counts
  are computed by log-doubling (max run in a 10-wide grid is 10, so 4 steps suffice):
      a = g ;  for k in {1,2,4,8}: a += where(a==k, shift(a,k), 0)
  (shift toward larger index for the left scan, smaller index for the right scan).
  size = max(horizontal_run, vertical_run).
  Global max / min over the line cells give the rank thresholds; channels are then
  assembled (ch0=background, ch1=longest, ch4=middle, ch2=shortest) and the 5-channel
  10x10 result is padded to (1,10,30,30) for the output.

All grids in train/test/arc-gen are 10x10, so slicing to 10x10 is exact and matches
the position-anchored distribution.
"""
import sys, os, json
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task374.onnx'
F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
B = TensorProto.BOOL

H = W = 10
SH = [1, 1, H, W]


def fp16(name, val):
    return helper.make_tensor(name, F16, [], [np.float16(val).astype(np.float16)])


def build():
    nodes, inits, vinfo = [], [], []

    def i64(name, vals):
        inits.append(helper.make_tensor(name, TensorProto.INT64, [len(vals)], vals))

    def vi(name, dtype, shape):
        vinfo.append(helper.make_tensor_value_info(name, dtype, shape))

    # g = input[:,5:6,:10,:10] as fp16
    i64('s5', [0, 5, 0, 0]); i64('e5', [1, 6, H, W]); i64('axc', [0, 1, 2, 3])
    nodes.append(helper.make_node('Slice', ['input', 's5', 'e5', 'axc'], ['g_f']))
    vi('g_f', F32, SH)
    inits.append(fp16('zero', 0.0))
    inits.append(helper.make_tensor('zerof', F32, [], [0.0]))

    def cummax(prefix, src, axis, side):
        # cumulative max along `axis` via one full-length MaxPool padded on one side.
        # side='begin' -> prefix max; side='end' -> suffix max. (grid is 10 wide.)
        N = SH[axis]
        ks = [1, 1]; ks[axis - 2] = N
        pads = [0, 0, 0, 0]  # [H_begin, W_begin, H_end, W_end]
        pads[(axis - 2) + (0 if side == 'begin' else 2)] = N - 1
        out = f'{prefix}cm'
        nodes.append(helper.make_node('MaxPool', [src], [out], kernel_shape=ks, pads=pads, strides=[1, 1]))
        vi(out, F16, SH)
        return out

    _idx_made = set()

    def pos_const(axis, side):
        # side='begin': positions 1..N along axis; side='end': positions N..1.
        name = f'pos_{axis}_{side}'
        if name not in _idx_made:
            _idx_made.add(name)
            shp = [1, 1, 1, 1]; shp[axis] = SH[axis]
            N = SH[axis]
            vals = list(range(1, N + 1)) if side == 'begin' else list(range(N, 0, -1))
            inits.append(helper.make_tensor(name, F16, shp, [float(v) for v in vals]))
        return name

    def cm_at_zeros(prefix, axis, side):
        # cummax_side of (pos at zero-cells, 0 at line-cells)
        pos = pos_const(axis, side)
        zp = f'{prefix}zp'
        nodes.append(helper.make_node('Where', ['zg', 'zero', pos], [zp])); vi(zp, F16, SH)
        return cummax(prefix + 'cm', zp, axis, side)

    # line mask (bool), computed once
    nodes.append(helper.make_node('Greater', ['g_f', 'zerof'], ['zg'])); vi('zg', B, SH)

    def cmsum(prefix, axis):
        # cmL + cmR ; then run_length+1 = (N+1) - cmsum  (N+1 == 11 for both axes)
        cmL = cm_at_zeros(prefix + 'L', axis, 'begin')
        cmR = cm_at_zeros(prefix + 'R', axis, 'end')
        t = prefix + 'cmsum'
        nodes.append(helper.make_node('Add', [cmL, cmR], [t])); vi(t, F16, SH)
        return t

    hcs = cmsum('H', 3)
    vcs = cmsum('V', 2)
    # mincm = min(cmsumH, cmsumV). run_length+1 == 11 - mincm, so SMALLER mincm => LONGER
    # line; off-line cells have mincm == 11 (the global max).
    nodes.append(helper.make_node('Min', [hcs, vcs], ['mincm'])); vi('mincm', F16, SH)
    # longest line  <-> smallest mincm (off-line == 11 doesn't affect the min)
    nodes.append(helper.make_node('ReduceMin', ['mincm'], ['mn'], axes=[2, 3], keepdims=1)); vi('mn', F16, [1, 1, 1, 1])
    nodes.append(helper.make_node('Equal', ['mincm', 'mn'], ['e1'])); vi('e1', B, SH)
    # shortest line <-> largest mincm among line cells (mask off-line to 0 first)
    nodes.append(helper.make_node('Where', ['zg', 'mincm', 'zero'], ['mcmask'])); vi('mcmask', F16, SH)
    nodes.append(helper.make_node('ReduceMax', ['mcmask'], ['mx'], axes=[2, 3], keepdims=1)); vi('mx', F16, [1, 1, 1, 1])
    nodes.append(helper.make_node('Equal', ['mincm', 'mx'], ['e2'])); vi('e2', B, SH)
    nodes.append(helper.make_node('And', ['e1', 'zg'], ['c1'])); vi('c1', B, SH)
    nodes.append(helper.make_node('And', ['e2', 'zg'], ['c2'])); vi('c2', B, SH)
    nodes.append(helper.make_node('Or', ['e1', 'e2'], ['e12'])); vi('e12', B, SH)
    nodes.append(helper.make_node('Not', ['e12'], ['ne12'])); vi('ne12', B, SH)
    nodes.append(helper.make_node('And', ['ne12', 'zg'], ['c4'])); vi('c4', B, SH)

    # ch0 = input channel0 10x10 > 0
    i64('s0', [0, 0, 0, 0]); i64('e0', [1, 1, H, W])
    nodes.append(helper.make_node('Slice', ['input', 's0', 'e0', 'axc'], ['ch0f'])); vi('ch0f', F32, SH)
    nodes.append(helper.make_node('Greater', ['ch0f', 'zerof'], ['ch0'])); vi('ch0', B, SH)

    # concat bool channels [ch0,c1,c2,EMPTY,c4], pad to (1,10,30,30). Output is bool
    # (harness thresholds >0, so a bool output is valid and free).
    inits.append(helper.make_tensor('emptych', B, [1, 1, H, W], [False] * (H * W)))
    nodes.append(helper.make_node('Concat', ['ch0', 'c1', 'c2', 'emptych', 'c4'], ['out5b'], axis=1))
    vi('out5b', B, [1, 5, H, W])
    i64('padout', [0, 0, 0, 0, 0, 5, 30 - H, 30 - W])
    inits.append(helper.make_tensor('falseb', B, [], [False]))
    nodes.append(helper.make_node('Pad', ['out5b', 'padout', 'falseb'], ['output']))

    graph = helper.make_graph(
        nodes, 'task374',
        [helper.make_tensor_value_info('input', F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', B, [1, 10, 30, 30])],
        inits, value_info=vinfo)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task374.json'))

    F = np.float16

    def cummax_fwd(x, axis):
        return np.maximum.accumulate(x, axis=axis)

    def cummax_rev(x, axis):
        return np.flip(np.maximum.accumulate(np.flip(x, axis), axis=axis), axis)

    def runlen(g, axis):
        N = g.shape[axis]; shp = [1] * g.ndim; shp[axis] = N
        idx1 = np.broadcast_to((np.arange(N) + 1).reshape(shp).astype(F), g.shape).astype(F)
        ridx = np.broadcast_to((N - np.arange(N)).reshape(shp).astype(F), g.shape).astype(F)
        zg = g > 0
        left = idx1 - cummax_fwd(np.where(zg, F(0), idx1), axis)
        right = ridx - cummax_rev(np.where(zg, F(0), ridx), axis)
        return left + right - 1

    bad = tot = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            i = np.array(ex['input'])
            x = np.zeros((1, 10, 30, 30), np.float32)
            for r in range(i.shape[0]):
                for c in range(i.shape[1]):
                    x[0, i[r, c], r, c] = 1
            g = x[:, 5:6, :10, :10].astype(np.float16)
            sz = np.maximum(runlen(g, 3), runlen(g, 2))
            gb = g > 0
            mx = np.where(gb, sz, np.float16(-1)).max((2, 3), keepdims=True)
            mn = np.where(gb, sz, np.float16(99)).min((2, 3), keepdims=True)
            c1 = (sz == mx) & gb; c2 = (sz == mn) & gb
            c4 = (~((sz == mx) | (sz == mn))) & gb
            ch0 = (x[:, 0:1, :10, :10] > 0)
            F1 = np.zeros_like(ch0)
            out5 = np.concatenate([ch0, c1, c2, F1, c4], axis=1)
            out = np.zeros((1, 10, 30, 30), bool)
            out[:, :5, :10, :10] = out5
            pred = out > 0
            exp = np.zeros((1, 10, 30, 30), bool)
            o = np.array(ex['output'])
            for r in range(o.shape[0]):
                for c in range(o.shape[1]):
                    exp[0, o[r, c], r, c] = True
            tot += 1
            if not np.array_equal(pred, exp):
                bad += 1
    print(f'numpy sim: {bad} wrong of {tot}')
    return bad == 0


def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 374)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={None if mem is None else mem + params} points={points}')


if __name__ == '__main__':
    main()
