#!/usr/bin/env python
"""Task 34 minimal ONNX rebuild (family=tile). Beat current cost 60503 (~13.99 pts).

Rule (verified 267/267 in numpy):
Every 9x9 input contains exactly one 2x2 block of two colors {2, C}. The color-2
cells are directional markers: a marker sitting in corner (mr,mc) of the 2x2 block
points along the outward diagonal d = (2*mr-1, 2*mc-1) (TL->up-left, TR->up-right,
BL->down-left, BR->down-right). For every active marker the whole 2x2 block is
stamped (painted color C) repeatedly, translated by k*d for k = 0,1,2,... until it
leaves the grid. The union of all stamps, painted C, is the output.

Direction is recoverable from local occupancy: for a marker with direction d, the
2x2 quadrant of the block lies in the -d direction and is fully occupied (the block
bulk), while everything else around the marker is empty. So a marker fires direction
d iff it is a color-2 cell AND the three back-quadrant cells (offsets -d, and the two
axis cells) are all occupied.

Graph (opset 12), all on a 9x9 frame then padded to 30x30:
  s     = Slice(input, ch all, rows 0:9, cols 0:9)        (1,10,9,9) f32
  det   = Conv(s, Wdet[4,10,3,3], B=-4, pad 1)            (1,4,9,9)  f32
          per direction d: +1 for each color 1..9 at the 3 back-quad cells,
          +2 for color-2 at center, bias -4  => equals 1 iff marker fires d.
  detf  = Relu(det)                                       (1,4,9,9)  {0,1}
  sm    = Conv(detf, Wsm[1,4,17,17], pad 8)               (1,1,9,9)  f32
          per direction d a diagonal-ray-of-2x2-trailing-box kernel; sums to >0
          exactly on painted cells.
  Mbin  = Greater(sm, 0)  -> Cast f32                     (1,1,9,9)  {0,1}
  pres  = ReduceSum(s, axes=[2,3], keepdims)              (1,10,1,1) color presence
  cvec  = Greater(pres * maskvec, 0) -> f32               (1,10,1,1) one-hot at C
          maskvec zeroes channels 0 and 2 so only the real color C survives.
  out9  = Mbin*cvec + (1-Mbin)*chan0onehot                (1,10,9,9)
          channel C = painted; channel 0 = inside-grid background (1-painted);
          channels 1..9 (c!=C) = 0.
  out   = Pad(out9, [0,0,0,0, 0,0,21,21])                 (1,10,30,30) f32 (FREE)
          pad region all 0 -> all channels <=0 outside the 9x9 grid.

Argmax/threshold: inside the 9x9, exactly one channel >0 per cell; outside all 0.
"""
import sys
import os
import json
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w2/task034.onnx'
TASK = 34

DIRS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
# trailing-box offsets per direction (cells of the 2x2 stamp relative to marker)
CFG = {
    (-1, -1): [(0, 0), (0, 1), (1, 0), (1, 1)],
    (-1, 1): [(0, -1), (0, 0), (1, -1), (1, 0)],
    (1, -1): [(-1, 0), (-1, 1), (0, 0), (0, 1)],
    (1, 1): [(-1, -1), (-1, 0), (0, -1), (0, 0)],
}
KMAX = 9  # steps to cross a 9x9 grid


def make_weights():
    # detection conv (4,10,3,3) + bias -4
    Wdet = np.zeros((4, 10, 3, 3), np.float32)
    for di, (dr, dc) in enumerate(DIRS):
        for (oa, ob) in [(-dr, 0), (0, -dc), (-dr, -dc)]:
            for ch in range(1, 10):
                Wdet[di, ch, 1 + oa, 1 + ob] = 1.0
        Wdet[di, 2, 1, 1] += 2.0
    Bdet = np.full((4,), -4.0, np.float32)
    # smear conv (1,4,17,17): per direction a forward-ray-of-trailing-box kernel
    offs = {d: set() for d in DIRS}
    for d in DIRS:
        dr, dc = d
        for k in range(KMAX):
            for (oa, ob) in CFG[d]:
                offs[d].add((-k * dr - oa, -k * dc - ob))
    allo = [o for d in DIRS for o in offs[d]]
    rmin = min(o[0] for o in allo)
    rmax = max(o[0] for o in allo)
    cmin = min(o[1] for o in allo)
    cmax = max(o[1] for o in allo)
    KH = rmax - rmin + 1
    KW = cmax - cmin + 1
    Wsm = np.zeros((1, 4, KH, KW), np.float32)
    for di, d in enumerate(DIRS):
        for (oa, ob) in offs[d]:
            Wsm[0, di, oa - rmin, ob - cmin] = 1.0
    pads_sm = (-rmin, -cmin, rmax, cmax)  # (pt, pl, pb, pr)
    return Wdet, Bdet, Wsm, pads_sm


def build():
    Wdet, Bdet, Wsm, pads_sm = make_weights()
    maskvec = np.array([0, 1, 0, 1, 1, 1, 1, 1, 1, 1], np.float32).reshape(1, 10, 1, 1)
    chan0 = np.zeros((1, 10, 1, 1), np.float32)
    chan0[0, 0, 0, 0] = 1.0

    chan0b = chan0.astype(bool)
    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), 'sl_st'),
        numpy_helper.from_array(np.array([10, 9, 9], np.int64), 'sl_en'),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), 'sl_ax'),
        numpy_helper.from_array(Wdet, 'Wdet'),
        numpy_helper.from_array(Bdet, 'Bdet'),
        numpy_helper.from_array(Wsm, 'Wsm'),
        numpy_helper.from_array(np.array(0.0, np.float32), 'zero'),
        numpy_helper.from_array(maskvec, 'maskvec'),
        numpy_helper.from_array(chan0b, 'chan0'),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), 'pads_out'),
    ]
    pt, pl, pb, pr = pads_sm
    nodes = [
        helper.make_node('Slice', ['input', 'sl_st', 'sl_en', 'sl_ax'], ['s']),
        helper.make_node('Conv', ['s', 'Wdet', 'Bdet'], ['det'],
                         pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
        helper.make_node('Relu', ['det'], ['detf']),
        helper.make_node('Conv', ['detf', 'Wsm'], ['sm'],
                         pads=[pt, pl, pb, pr],
                         kernel_shape=[int(Wsm.shape[2]), int(Wsm.shape[3])]),
        # Mb (1,1,9,9) bool: painted cells
        helper.make_node('Greater', ['sm', 'zero'], ['Mb']),
        # cvec (1,10,1,1) bool: one-hot at the real color C (channels 0 and 2 masked)
        helper.make_node('ReduceSum', ['s'], ['pres'], axes=[2, 3], keepdims=1),
        helper.make_node('Mul', ['pres', 'maskvec'], ['presm']),
        helper.make_node('Greater', ['presm', 'zero'], ['cvec']),
        # paint (1,10,9,9) bool: channel C set where painted
        helper.make_node('And', ['Mb', 'cvec'], ['paint']),
        # bg (1,10,9,9) bool: channel 0 set where inside-grid and not painted
        helper.make_node('Not', ['Mb'], ['notM']),
        helper.make_node('And', ['notM', 'chan0'], ['bg']),
        helper.make_node('Or', ['paint', 'bg'], ['out9']),
        helper.make_node('Pad', ['out9', 'pads_out'], ['output']),
    ]
    graph = helper.make_graph(
        nodes, 'task034',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])],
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
