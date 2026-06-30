#!/usr/bin/env python
"""task153 minimal ONNX rebuild.

Rule (verified 265/265 on train+test+arc-gen):
  The input (10x10) contains exactly two single-color shapes (colors colA<colB,
  each fitting in a <=3x3 bounding box).  The two shapes are exact complements:
  together their 9 cells partition a 3x3 grid.  Each shape, cropped to its bbox,
  is anchored to one of the four corners of a 3x3 output grid.  There is a UNIQUE
  pair of corner anchorings (one per shape) under which the two placements are
  disjoint and tile the 3x3 exactly.  That unique disjoint tiling, colored colA
  on shape-A cells and colB on shape-B cells, is the 3x3 output.

Feedforward construction (no search; all shapes static):
  1. Identify the two present colors colA=min, colB=max (channels 1..9).
  2. maskA, maskB = the 10x10 binary masks of those two channels.
  3. "Push" each mask to the top-left corner (remove leading empty rows/cols via
     ArgMax of first content line + Gather) -> 3x3 bbox-cropped mask Ac, Bc.
  4. The 4 corner placements of a TL-cropped 3x3 mask are: TL=Ac, TR=pushR(Ac),
     BL=pushD(Ac), BR=pushR(pushD(Ac)).  Build PA=(4,3,3), PB=(4,3,3).
  5. For all 16 pairs (broadcast), validity_ij = (sum|PA_i+PB_j-1| == 0); exactly
     one pair is valid (disjoint cover).  colored_ij = colA*PA_i + colB*PB_j.
     out3 = sum_ij validity_ij * colored_ij  -> the 3x3 colored answer.
  6. Pad out3 to 30x30 with sentinel 255 (top-left placement); output channel k
     fires where padded==k.  Cells carry colA/colB (>=1) so channel 0 never fires
     and pad/outside (255) matches nothing -> all <=0 outside the 3x3.  Output bool.

The "push" primitive (push content to start along an axis), here for rows:
  rowHas = ReduceMax(M, axis=1)                 (H,)  1 where row has content
  f      = ArgMax(rowHas)                        ()   index of first content row
  idx    = Clip(arange(H) + f, 0, H-1)           (H,)
  G      = Gather(M, idx, axis=0)                shift up by f (last row dup'd)
  keep   = (arange(H) < H - f)                   (H,)  zero the duplicated tail
  out    = G * keep
Column push = transpose, push rows, transpose back. Down/right push = reverse,
push, reverse.
"""
import sys
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task153.onnx'
TASK = 153
N = 10  # work on the top-left 10x10 region


def f32(arr, name):
    # float constants emitted as fp16 to halve intermediate memory; all values
    # used (0/1 masks, colors 1-9, counts<=16, arange<=9, 99 sentinel) are exact.
    return numpy_helper.from_array(arr.astype(np.float16), name)


FT = TensorProto.FLOAT16


def i64(arr, name):
    return numpy_helper.from_array(np.asarray(arr, np.int64), name)


def build():
    nodes = []
    init = []

    # ---- constants ----
    init += [
        i64([0], 'i0'),
        i64([1], 'i1'),
        i64([10], 'i10'),
        i64([0, 0], 'st_hw'),     # slice start for (H,W) -> 10x10
        i64([10, 10], 'en_hw'),
        i64([0, 1], 'ax_hw'),
        f32(np.arange(N), 'ar')   # arange(10) as float (for clip/keep & gather)
    ]

    # ---- presence & two colors ----
    # slice input (1,10,30,30) -> (1,10,10,10) top-left, squeeze batch -> (10,10,10)
    nodes.append(helper.make_node('Slice', ['input', 'st_in', 'en_in', 'ax_in'],
                                  ['xs']))                                  # (1,10,10,10) fp32
    nodes.append(helper.make_node('Cast', ['xs'], ['x4'], to=FT))          # (1,10,10,10) fp16
    init += [i64([0, 0], 'st_in'), i64([10, 10], 'en_in'), i64([2, 3], 'ax_in')]
    # presence per channel: ReduceMax over H,W -> (10,)
    nodes.append(helper.make_node('ReduceMax', ['x4'], ['present'],
                                  axes=[0, 2, 3], keepdims=0))
    # channel index vector 0..9
    init.append(f32(np.arange(10), 'chan'))
    # colA = min present color among 1..9 ; colB = max present color among 1..9
    # val_min[c] = c*present + 99*(1-present)*(c>=1)  -> simply where present use c else big;
    # but channel 0 is always present (background) -> exclude by forcing c>=1.
    # Build masks: presentColor = present * (chan>=1).  Use precomputed (chan>=1) const.
    init.append(f32((np.arange(10) >= 1).astype(np.float32), 'isclr'))
    nodes.append(helper.make_node('Mul', ['present', 'isclr'], ['pc']))  # 1 where color-channel present
    # forA: c where present else 99 -> ReduceMin
    init.append(f32(np.full(10, 99.0), 'big'))
    # cWhereA = chan*pc + 99*(1-pc) = chan*pc + big - big*pc
    nodes.append(helper.make_node('Mul', ['chan', 'pc'], ['cp']))
    nodes.append(helper.make_node('Mul', ['big', 'pc'], ['bp']))
    nodes.append(helper.make_node('Add', ['cp', 'big'], ['cp_big']))
    nodes.append(helper.make_node('Sub', ['cp_big', 'bp'], ['vmin']))
    nodes.append(helper.make_node('ReduceMin', ['vmin'], ['colA_f'], keepdims=0))
    nodes.append(helper.make_node('ReduceMax', ['cp'], ['colB_f'], keepdims=0))
    # int channel indices for Gather
    nodes.append(helper.make_node('Cast', ['colA_f'], ['colA_i'],
                                  to=TensorProto.INT64))
    nodes.append(helper.make_node('Cast', ['colB_f'], ['colB_i'],
                                  to=TensorProto.INT64))
    # broadcast color scalars (defined here so they precede use)
    init.append(i64([1, 1, 1, 1], 'sc1'))
    nodes.append(helper.make_node('Reshape', ['colA_f', 'sc1'], ['colA_b']))
    nodes.append(helper.make_node('Reshape', ['colB_f', 'sc1'], ['colB_b']))

    # ---- pick the two masks (gather channel from (1,10,10,10), -> (10,10)) ----
    for tag, idxname in (('A', 'colA_i'), ('B', 'colB_i')):
        nodes.append(helper.make_node('Gather', ['x4', idxname],
                                      [f'm{tag}4'], axis=1))   # (1,1,10,10)
        nodes.append(helper.make_node('Reshape', [f'm{tag}4', 'sh1010'],
                                      [f'm{tag}']))            # (10,10)
    init.append(i64([10, 10], 'sh1010'))

    # length-specific constants (L=10 for 10x10 masks, L=3 for 3x3 crops)
    init += [
        i64([0], 'i0z'),
        i64([0], 'ra'),                 # reverse axis 0
        i64([-1], 'rstep'),
        i64([-99], 're'),               # reverse end (very negative -> incl idx 0)
        f32(np.arange(10), 'ar10'),
        f32(np.array(10.0), 'f10'),
        i64([9], 'i9z10'),
        i64([9], 'rs10'),
        f32(np.arange(3), 'ar3'),
        f32(np.array(3.0), 'f3'),
        i64([2], 'i9z3'),
        i64([2], 'rs3'),
    ]

    def C(L, base):
        # name of per-length constant
        return {'ar': f'ar{L}', 'flen': f'f{L}', 'i9z': f'i9z{L}',
                'rs': f'rs{L}'}[base]

    # ---- push primitive helpers (emit nodes), L = axis length ----
    def push_up(src, pref, L):
        nodes.append(helper.make_node('ReduceMax', [src], [f'{pref}_rh'],
                                      axes=[1], keepdims=0))            # (L,)
        nodes.append(helper.make_node('ArgMax', [f'{pref}_rh'], [f'{pref}_f'],
                                      axis=0, keepdims=0))              # () int64
        nodes.append(helper.make_node('Cast', [f'{pref}_f'], [f'{pref}_ff'],
                                      to=FT))
        nodes.append(helper.make_node('Add', [C(L, 'ar'), f'{pref}_ff'],
                                      [f'{pref}_idxf']))
        nodes.append(helper.make_node('Cast', [f'{pref}_idxf'], [f'{pref}_idxi'],
                                      to=TensorProto.INT64))
        nodes.append(helper.make_node('Clip', [f'{pref}_idxi', 'i0z',
                                               C(L, 'i9z')], [f'{pref}_idxc']))
        nodes.append(helper.make_node('Gather', [src, f'{pref}_idxc'],
                                      [f'{pref}_g'], axis=0))           # (L,L)
        nodes.append(helper.make_node('Sub', [C(L, 'flen'), f'{pref}_ff'],
                                      [f'{pref}_lim']))
        nodes.append(helper.make_node('Less', [C(L, 'ar'), f'{pref}_lim'],
                                      [f'{pref}_kb']))                  # (L,) bool
        nodes.append(helper.make_node('Cast', [f'{pref}_kb'], [f'{pref}_kf'],
                                      to=FT))
        nodes.append(helper.make_node('Unsqueeze', [f'{pref}_kf'],
                                      [f'{pref}_k'], axes=[1]))         # (L,1)
        nodes.append(helper.make_node('Mul', [f'{pref}_g', f'{pref}_k'],
                                      [f'{pref}_out']))
        return f'{pref}_out'

    def transpose(src, pref):
        nodes.append(helper.make_node('Transpose', [src], [f'{pref}_t'],
                                      perm=[1, 0]))
        return f'{pref}_t'

    def reverse(src, pref, L):
        nodes.append(helper.make_node('Slice',
                                      [src, C(L, 'rs'), 're', 'ra', 'rstep'],
                                      [f'{pref}_r']))
        return f'{pref}_r'

    def push_left(src, pref, L):
        t = transpose(src, pref + 'TL')
        u = push_up(t, pref + 'LU', L)
        return transpose(u, pref + 'LB')

    def push_down(src, pref, L):
        r = reverse(src, pref + 'DR', L)
        u = push_up(r, pref + 'DU', L)
        return reverse(u, pref + 'DB', L)

    def push_right(src, pref, L):
        t = transpose(src, pref + 'RT')
        d = push_down(t, pref + 'RD', L)
        return transpose(d, pref + 'RB')

    # ---- build the 4 corner crops for each shape ----
    def corner_crops(mask, S):
        # TL crop: pushUp then pushLeft (on 10x10), take [:3,:3]
        u = push_up(mask, S + 'U', 10)
        tl = push_left(u, S + 'TL', 10)
        nodes.append(helper.make_node('Slice', [tl, 'st33', 'en33', 'ax33'],
                                      [S + '_c']))                     # (3,3) TL crop
        c = S + '_c'
        tr = push_right(c, S + 'TR', 3)
        bl = push_down(c, S + 'BL', 3)
        bld = push_down(c, S + 'BR0', 3)
        br = push_right(bld, S + 'BR', 3)
        # stack -> (4,3,3)
        for nm in (c, tr, bl, br):
            nodes.append(helper.make_node('Unsqueeze', [nm], [nm + '_e'],
                                          axes=[0]))
        nodes.append(helper.make_node('Concat',
                                      [c + '_e', tr + '_e', bl + '_e', br + '_e'],
                                      [S + '_P'], axis=0))             # (4,3,3)
        return S + '_P'

    init += [
        i64([0, 0], 'st33'),
        i64([3, 3], 'en33'),
        i64([0, 1], 'ax33'),
    ]

    PA = corner_crops('mA', 'A')   # (4,3,3)
    PB = corner_crops('mB', 'B')   # (4,3,3)

    # ---- 16 combos: PA (4,1,3,3) + PB (1,4,3,3) ----
    nodes.append(helper.make_node('Unsqueeze', [PA], ['PA4'], axes=[1]))   # (4,1,3,3)
    nodes.append(helper.make_node('Unsqueeze', [PB], ['PB4'], axes=[0]))   # (1,4,3,3)
    nodes.append(helper.make_node('Add', ['PA4', 'PB4'], ['sumAB']))       # (4,4,3,3)
    # validity = sum|sumAB-1| over last two axes == 0
    nodes.append(helper.make_node('Sub', ['sumAB', 'f1'], ['d']))
    nodes.append(helper.make_node('Abs', ['d'], ['ad']))
    nodes.append(helper.make_node('ReduceSum', ['ad'], ['err'],
                                  axes=[2, 3], keepdims=1))               # (4,4,1,1)
    nodes.append(helper.make_node('Equal', ['err', 'f0'], ['valid_b']))   # bool
    nodes.append(helper.make_node('Cast', ['valid_b'], ['valid'],
                                  to=FT))                  # (4,4,1,1)
    # colored combos = colA*PA + colB*PB (broadcast)
    nodes.append(helper.make_node('Mul', ['PA4', 'colA_b'], ['cA']))
    nodes.append(helper.make_node('Mul', ['PB4', 'colB_b'], ['cB']))
    nodes.append(helper.make_node('Add', ['cA', 'cB'], ['colored']))      # (4,4,3,3)
    nodes.append(helper.make_node('Mul', ['valid', 'colored'], ['sel']))  # (4,4,3,3)
    nodes.append(helper.make_node('ReduceSum', ['sel'], ['ssum'],
                                  axes=[0, 1], keepdims=0))               # (3,3)
    # several (aa,ab) combos can be valid and give the SAME colored grid -> average
    nodes.append(helper.make_node('ReduceSum', ['valid'], ['cnt'],
                                  axes=[0, 1], keepdims=0))               # (1,1)
    nodes.append(helper.make_node('Div', ['ssum', 'cnt'], ['out3']))      # (3,3)

    init += [
        f32(np.array(1.0), 'f1'),
        f32(np.array(0.0), 'f0'),
    ]
    # ---- to one-hot output ----
    # cast out3 to int, pad to (1,1,30,30) with sentinel 255, compare to channels.
    nodes.append(helper.make_node('Cast', ['out3'], ['out3i'],
                                  to=TensorProto.UINT8))                  # (3,3)
    nodes.append(helper.make_node('Reshape', ['out3i', 'sh1133'], ['out3r']))
    nodes.append(helper.make_node('Pad', ['out3r', 'padw', 'sent'],
                                  ['padded'], mode='constant'))          # (1,1,30,30) uint8
    # channels 0..9 -> (1,10,1,1); Equal broadcasts to the free (1,10,30,30) output
    init.append(numpy_helper.from_array(
        np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), 'rng'))
    nodes.append(helper.make_node('Equal', ['padded', 'rng'], ['output']))
    init += [
        i64([1, 1, 3, 3], 'sh1133'),
        i64([0, 0, 0, 0, 0, 0, 27, 27], 'padw'),  # pad bottom/right of (1,1,3,3)
        numpy_helper.from_array(np.array(255, np.uint8), 'sent'),
    ]

    graph = helper.make_graph(
        nodes, 'task153',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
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
          f'cost={mem + params} points={points:.4f}')
    return wrong, mem, params, points


if __name__ == '__main__':
    build()
    verify()
