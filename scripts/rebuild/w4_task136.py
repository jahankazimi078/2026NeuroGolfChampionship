#!/usr/bin/env python
"""task136 minimal ONNX rebuild.

Rule (verified 266/266 on train+test+arc-gen): the 10x10 input holds two 2x2
squares, one color-1 and one color-2. Output keeps both squares and draws a
single-cell-wide main-diagonal ray (slope +1):
  - color 1: from the square's TOP-LEFT corner, extending UP-LEFT to the edge;
  - color 2: from the square's BOTTOM-RIGHT corner, extending DOWN-RIGHT to edge.
The ray is the corner cell propagated along the (c-r=const) diagonal, NOT the
whole square shifted (which would give a 2-wide band).

Implementation (opset 13, ir_version 8). Operates on the 10x10 region in fp16
for convs / bool for logic.  The diagonal ray is one 10x10 Conv (reach 9) per
direction sharing ONE kernel; corners are isolated with a 2x2 Conv.  The final
channel assignment uses the Equal(M_padded, range) trick (one 30x30 uint8 grid)
instead of concatenating 10 boolean channels (smaller intermediate).

  m1,m2  = Slice(input ch1/ch2, 10x10)                       (1,1,10,10) f32
  m*_h   = Cast(m*, fp16);  m*_b = Cast(m*, bool)
  seed1  = m1_b AND Cast(Conv(m1_h, k_se [pad br]) )   # top-left corner
  seed2  = m2_b AND Cast(Conv(m2_h, k_nw [pad tl]) )   # bottom-right corner
  ray1   = Conv(Cast(seed1,fp16), k_diag [pad br]) ; out1 = m1_b OR Cast(ray1)
  ray2   = Conv(Cast(seed2,fp16), k_diag [pad tl]) ; out2 = m2_b OR Cast(ray2)
  M(uint8): out1 -> 1, out2 -> 2 (out1 priority), else 0
  Mp = Pad(M, br 20, value 11)                               (1,1,30,30) uint8
  output = Equal(Mp, range[0..9] (1,10,1,1))                 (1,10,30,30) bool
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task136.onnx'
TASK = 136


def build():
    nodes = []
    inits = []

    def add(arr, name):
        inits.append(numpy_helper.from_array(arr, name))

    f16 = np.float16
    # corner kernels (2x2): k_se reads the cell itself, k_nw likewise; combined
    # with the AND against the original mask + the asymmetric padding this leaves
    # only the leading corner of the 2x2 square.
    add(np.array([[[[0, 0], [0, 1]]]], f16), 'k_se')   # pad bottom-right
    add(np.array([[[[1, 0], [0, 0]]]], f16), 'k_nw')   # pad top-left
    add(np.eye(10, dtype=f16).reshape(1, 1, 10, 10), 'k_diag')  # main-diagonal

    add(np.array([0, 1, 0, 0], np.int64), 's_ch1')
    add(np.array([1, 2, 10, 10], np.int64), 'e_ch1')
    add(np.array([0, 2, 0, 0], np.int64), 's_ch2')
    add(np.array([1, 3, 10, 10], np.int64), 'e_ch2')
    add(np.array([0, 1, 2, 3], np.int64), 'ax')

    add(np.array(0, np.uint8), 'zero8')
    add(np.array(1, np.uint8), 'one8')
    add(np.array(2, np.uint8), 'two8')
    add(np.array(11, np.uint8), 'sent')
    add(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), 'padM')
    add(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), 'rng')

    nodes += [
        helper.make_node('Slice', ['input', 's_ch1', 'e_ch1', 'ax'], ['m1_f']),
        helper.make_node('Slice', ['input', 's_ch2', 'e_ch2', 'ax'], ['m2_f']),
        helper.make_node('Cast', ['m1_f'], ['m1_h'], to=TensorProto.FLOAT16),
        helper.make_node('Cast', ['m2_f'], ['m2_h'], to=TensorProto.FLOAT16),
        # corner indicator (0/1 in fp16); AND via Min, OR via Max (all values 0/1)
        helper.make_node('Conv', ['m1_h', 'k_se'], ['m1c_h'],
                         kernel_shape=[2, 2], pads=[0, 0, 1, 1]),
        helper.make_node('Min', ['m1_h', 'm1c_h'], ['seed1_h']),   # corner1
        helper.make_node('Conv', ['seed1_h', 'k_diag'], ['ray1_h'],
                         kernel_shape=[10, 10], pads=[0, 0, 9, 9]),
        helper.make_node('Max', ['m1_h', 'ray1_h'], ['out1_h']),   # square OR ray
        helper.make_node('Cast', ['out1_h'], ['out1_b'], to=TensorProto.BOOL),

        helper.make_node('Conv', ['m2_h', 'k_nw'], ['m2c_h'],
                         kernel_shape=[2, 2], pads=[1, 1, 0, 0]),
        helper.make_node('Min', ['m2_h', 'm2c_h'], ['seed2_h']),
        helper.make_node('Conv', ['seed2_h', 'k_diag'], ['ray2_h'],
                         kernel_shape=[10, 10], pads=[9, 9, 0, 0]),
        helper.make_node('Max', ['m2_h', 'ray2_h'], ['out2_h']),
        helper.make_node('Cast', ['out2_h'], ['out2_b'], to=TensorProto.BOOL),

        # M(uint8): out1 -> 1, out2 -> 2 (out1 priority), else 0
        helper.make_node('Where', ['out2_b', 'two8', 'zero8'], ['Mc2']),
        helper.make_node('Where', ['out1_b', 'one8', 'Mc2'], ['M']),
        helper.make_node('Pad', ['M', 'padM', 'sent'], ['Mp'], mode='constant'),
        helper.make_node('Equal', ['Mp', 'rng'], ['output']),
    ]

    graph = helper.make_graph(
        nodes, 'task136',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    import json
    d = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task136.json'))

    def shift(m, dr, dc):
        out = np.zeros_like(m)
        for r in range(10):
            for c in range(10):
                rr, cc = r + dr, c + dc
                if 0 <= rr < 10 and 0 <= cc < 10:
                    out[r, c] = m[rr, cc]
        return out

    def solve(g10):
        g = np.zeros((10, 10), int); g[:g10.shape[0], :g10.shape[1]] = g10
        m1 = (g == 1).astype(np.uint8); m2 = (g == 2).astype(np.uint8)
        up1 = shift(m1, -1, 0); left1 = shift(m1, 0, -1)
        corner1 = m1 * (1 - np.maximum(up1, left1))
        dn2 = shift(m2, 1, 0); rt2 = shift(m2, 0, 1)
        corner2 = m2 * (1 - np.maximum(dn2, rt2))
        r1 = corner1.copy()
        for dd in range(1, 10):
            r1 = np.maximum(r1, shift(corner1, dd, dd))
        out1 = (np.maximum(r1, m1) > 0)
        r2 = corner2.copy()
        for dd in range(1, 10):
            r2 = np.maximum(r2, shift(corner2, -dd, -dd))
        out2 = (np.maximum(r2, m2) > 0)
        assert not np.any(out1 & out2), 'overlap'
        M = np.where(out1, 1, np.where(out2, 2, 0))
        return M

    ok = tot = 0
    for k in ('train', 'test', 'arc-gen'):
        for ex in d[k]:
            i = np.array(ex['input']); o = np.array(ex['output'])
            tot += 1
            if np.array_equal(solve(i), o):
                ok += 1
    print(f'numpy: {ok}/{tot}')
    return ok == tot


def main():
    assert verify_numpy(), 'numpy rule failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = (mem + params) if mem is not None else None
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={cost} points={points}')


if __name__ == '__main__':
    main()
