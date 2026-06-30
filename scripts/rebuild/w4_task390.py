#!/usr/bin/env python
"""task390 minimal ONNX rebuild.

Rule (verified EXACT on all 266 train+test+arc-gen examples):
  - The grid contains a hollow rectangle ("box") of color 2 and a shape of
    color 5 strictly inside it.
  - The box (color 2) is copied unchanged.  All original color-5 cells are
    removed and re-drawn as a mirror reflection OUTSIDE the box:
      * If the box is taller than it is wide (interior reflect axis = vertical):
        each 5 at row r reflects across the TOP edge r0 if r < box-center-row
        (r -> 2*r0-r) else across the BOTTOM edge r1 (r -> 2*r1-r); column
        unchanged.
      * Otherwise (wider than tall, or square): each 5 reflects across the LEFT
        edge c0 (c -> 2*c0-c) if c < box-center-col else the RIGHT edge c1
        (c -> 2*c1-c); row unchanged.
  - r0,r1,c0,c1 are the first/last row/col containing a 2.

Graph (opset 12), all intermediates uint8/int (small):
  input (1,10,30,30) f32
   slice ch2 -> two; slice ch5 -> five; ReduceSum(ch) -> present (grid mask)
   from `two` derive r0,r1,c0,c1 (scalar ints).
   build a (30,) row-gather index + validity for the vertical reflection and a
   (30,) col-gather index + validity for the horizontal reflection.
   fv = Gather(five, rowidx, axis=2) * rowvalid   (vertical reflected 5s)
   fh = Gather(five, colidx, axis=3) * colvalid   (horizontal reflected 5s)
   out5 = Where(box_taller, fv, fh)
   out2 = two
   out0 = present & ~two & ~out5   (background inside grid only)
   output = Concat[out0, 0, out2, 0,0, out5, 0,0,0,0]  (bool, thresholded >0)
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task390.onnx'


# ----------------------------------------------------------------------------
# numpy reference (the verified rule)
# ----------------------------------------------------------------------------
def rule(grid):
    i = np.array(grid)
    o = i.copy()
    o[o == 5] = 0
    b = np.argwhere(i == 2)
    r0, r1 = b[:, 0].min(), b[:, 0].max()
    c0, c1 = b[:, 1].min(), b[:, 1].max()
    cr = (r0 + r1) / 2
    cc = (c0 + c1) / 2
    vert = (r1 - r0) > (c1 - c0)
    H, W = i.shape
    for (r, c) in np.argwhere(i == 5):
        if vert:
            nr, nc = (r0 - (r - r0), c) if r < cr else (r1 + (r1 - r), c)
        else:
            nr, nc = (r, c0 - (c - c0)) if c < cc else (r, c1 + (c1 - c))
        if 0 <= nr < H and 0 <= nc < W:
            o[nr, nc] = 5
    return o


# ----------------------------------------------------------------------------
# numpy simulation that mirrors the ONNX op graph exactly (30x30 world)
# ----------------------------------------------------------------------------
def sim(grid):
    H = len(grid); W = len(grid[0])
    x = np.zeros((10, 30, 30), np.float32)
    for r in range(H):
        for c in range(W):
            x[grid[r][c], r, c] = 1.0
    two = (x[2] > 0).astype(np.uint8)          # (30,30)
    five = (x[5] > 0).astype(np.uint8)
    present = (x.sum(0) > 0).astype(np.uint8)

    idx = np.arange(30)
    rowhas2 = two.max(1)                        # (30,)
    colhas2 = two.max(0)
    BIG = 99
    r0 = np.where(rowhas2 > 0, idx, BIG).min()
    r1 = np.where(rowhas2 > 0, idx, -1).max()
    c0 = np.where(colhas2 > 0, idx, BIG).min()
    c1 = np.where(colhas2 > 0, idx, -1).max()

    # vertical reflection: output row o gets five from preimage row.
    # source must be in the correct half: top half iff 2*src < r0+r1.
    o = idx
    pre_top = 2 * r0 - o     # source row if o reflected from top edge
    pre_bot = 2 * r1 - o
    use_top = (o < r0)
    use_bot = (o > r1)
    src_top_ok = (2 * pre_top < r0 + r1)   # source is a top-half cell
    src_bot_ok = (2 * pre_bot >= r0 + r1)
    vtop = use_top & (pre_top >= 0) & (pre_top <= 29) & src_top_ok
    vbot = use_bot & (pre_bot >= 0) & (pre_bot <= 29) & src_bot_ok
    rowidx = np.where(vtop, pre_top, np.where(vbot, pre_bot, 0))
    rowvalid = (vtop | vbot).astype(np.uint8)
    rowidx_c = np.clip(rowidx, 0, 29)
    fv = five[rowidx_c, :] * rowvalid[:, None]   # (30,30)

    pre_left = 2 * c0 - o
    pre_right = 2 * c1 - o
    use_left = (o < c0)
    use_right = (o > c1)
    src_left_ok = (2 * pre_left < c0 + c1)
    src_right_ok = (2 * pre_right >= c0 + c1)
    vleft = use_left & (pre_left >= 0) & (pre_left <= 29) & src_left_ok
    vright = use_right & (pre_right >= 0) & (pre_right <= 29) & src_right_ok
    colidx = np.where(vleft, pre_left, np.where(vright, pre_right, 0))
    colvalid = (vleft | vright).astype(np.uint8)
    colidx_c = np.clip(colidx, 0, 29)
    fh = five[:, colidx_c] * colvalid[None, :]   # (30,30)

    taller = np.uint8((r1 - r0) > (c1 - c0))
    out5 = (fv if taller else fh).astype(np.uint8)
    out5 = (out5 * present).astype(np.uint8)
    out2 = two
    out0 = (present & (1 - out2) & (1 - out5)).astype(np.uint8)

    out = np.zeros((10, 30, 30), np.uint8)
    out[0] = out0
    out[2] = out2
    out[5] = out5
    return out


def verify_numpy():
    import json
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task390.json'))
    bad = 0; tot = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            tot += 1
            og = np.array(ex['output'])
            exp = np.zeros((10, 30, 30), bool)
            for r in range(og.shape[0]):
                for c in range(og.shape[1]):
                    exp[og[r, c], r, c] = True
            pred = sim(ex['input']) > 0
            if not np.array_equal(pred, exp):
                bad += 1
    print(f'numpy sim: {bad} wrong of {tot}')
    return bad == 0


# ----------------------------------------------------------------------------
# ONNX builder
# ----------------------------------------------------------------------------
def build():
    n = helper.make_node
    T = TensorProto
    nodes, inits = [], []
    G = 15  # all examples are 15x15 (position-anchored distribution)

    def ci(name, dims, vals, dt=T.INT64):
        inits.append(helper.make_tensor(name, dt, dims, list(vals)))

    # --- crop channels 2 (box) and 5 (shape) to the top-left GxG grid ---
    ci('s2', [4], [0, 2, 0, 0]); ci('e2', [4], [1, 3, G, G])
    ci('s5', [4], [0, 5, 0, 0]); ci('e5', [4], [1, 6, G, G])
    ci('ax4', [4], [0, 1, 2, 3])
    ci('zf', [1], [0.0], dt=T.FLOAT)
    nodes += [
        n('Slice', ['input', 's2', 'e2', 'ax4'], ['two_f']),    # (1,1,G,G) f32
        n('Slice', ['input', 's5', 'e5', 'ax4'], ['five_f']),
        n('Greater', ['two_f', 'zf'], ['two']),                 # (1,1,G,G) bool
        n('Greater', ['five_f', 'zf'], ['five']),
    ]

    # --- box edges r0,r1,c0,c1 from the float box slice ---
    nodes += [
        n('ReduceMax', ['two_f'], ['rowmax'], axes=[3], keepdims=0),  # (1,1,G)
        n('ReduceMax', ['two_f'], ['colmax'], axes=[2], keepdims=0),
        n('Squeeze', ['rowmax', 'sq01'], ['rowhas']),    # (G,) f32 0/1
        n('Squeeze', ['colmax', 'sq01'], ['colhas']),
        n('Cast', ['rowhas'], ['rowhasb'], to=T.BOOL),
        n('Cast', ['colhas'], ['colhasb'], to=T.BOOL),
        n('Where', ['rowhasb', 'idx', 'BIGv'], ['rtmp_min']),
        n('Where', ['rowhasb', 'idx', 'NEGv'], ['rtmp_max']),
        n('ReduceMin', ['rtmp_min'], ['r0'], keepdims=0),
        n('ReduceMax', ['rtmp_max'], ['r1'], keepdims=0),
        n('Where', ['colhasb', 'idx', 'BIGv'], ['ctmp_min']),
        n('Where', ['colhasb', 'idx', 'NEGv'], ['ctmp_max']),
        n('ReduceMin', ['ctmp_min'], ['c0'], keepdims=0),
        n('ReduceMax', ['ctmp_max'], ['c1'], keepdims=0),
    ]
    ci('sq01', [2], [0, 1])
    ci('idx', [G], list(range(G)), dt=T.INT32)
    ci('BIGv', [G], [99] * G, dt=T.INT32)
    ci('NEGv', [G], [-1] * G, dt=T.INT32)

    # --- reflection index vectors (int32, len G) ---
    ci('two_i', [], [2], dt=T.INT32)
    ci('z0', [], [0], dt=T.INT32)
    ci('zG1', [], [G - 1], dt=T.INT32)
    ci('zerovec', [G], [0] * G, dt=T.INT32)
    ci('vecG1', [G], [G - 1] * G, dt=T.INT32)
    nodes += [
        n('Mul', ['r0', 'two_i'], ['r0x2']),
        n('Mul', ['r1', 'two_i'], ['r1x2']),
        n('Add', ['r0', 'r1'], ['rsum']),
        n('Sub', ['r0x2', 'idx'], ['pre_top']),
        n('Sub', ['r1x2', 'idx'], ['pre_bot']),
        n('Less', ['idx', 'r0'], ['use_top']),
        n('Greater', ['idx', 'r1'], ['use_bot']),
        n('GreaterOrEqual', ['pre_top', 'zerovec'], ['tg0']),
        n('LessOrEqual', ['pre_top', 'vecG1'], ['tl29']),
        n('Mul', ['pre_top', 'two_i'], ['pre_top2']),
        n('Less', ['pre_top2', 'rsum'], ['t_half']),
        n('And', ['tg0', 'tl29'], ['tin']),
        n('And', ['tin', 't_half'], ['tin2']),
        n('And', ['use_top', 'tin2'], ['vtop']),
        n('GreaterOrEqual', ['pre_bot', 'zerovec'], ['bg0']),
        n('LessOrEqual', ['pre_bot', 'vecG1'], ['bl29']),
        n('Mul', ['pre_bot', 'two_i'], ['pre_bot2']),
        n('GreaterOrEqual', ['pre_bot2', 'rsum'], ['b_half']),
        n('And', ['bg0', 'bl29'], ['bin']),
        n('And', ['bin', 'b_half'], ['bin2']),
        n('And', ['use_bot', 'bin2'], ['vbot']),
        n('Where', ['vbot', 'pre_bot', 'zerovec'], ['ri_tmp']),
        n('Where', ['vtop', 'pre_top', 'ri_tmp'], ['rowidx']),
        n('Clip', ['rowidx', 'z0', 'zG1'], ['rowidx_c']),
        n('Mul', ['c0', 'two_i'], ['c0x2']),
        n('Mul', ['c1', 'two_i'], ['c1x2']),
        n('Add', ['c0', 'c1'], ['csum']),
        n('Sub', ['c0x2', 'idx'], ['pre_left']),
        n('Sub', ['c1x2', 'idx'], ['pre_right']),
        n('Less', ['idx', 'c0'], ['use_left']),
        n('Greater', ['idx', 'c1'], ['use_right']),
        n('GreaterOrEqual', ['pre_left', 'zerovec'], ['lg0']),
        n('LessOrEqual', ['pre_left', 'vecG1'], ['ll29']),
        n('Mul', ['pre_left', 'two_i'], ['pre_left2']),
        n('Less', ['pre_left2', 'csum'], ['l_half']),
        n('And', ['lg0', 'll29'], ['lin']),
        n('And', ['lin', 'l_half'], ['lin2']),
        n('And', ['use_left', 'lin2'], ['vleft']),
        n('GreaterOrEqual', ['pre_right', 'zerovec'], ['rg0']),
        n('LessOrEqual', ['pre_right', 'vecG1'], ['rl29']),
        n('Mul', ['pre_right', 'two_i'], ['pre_right2']),
        n('GreaterOrEqual', ['pre_right2', 'csum'], ['r_half']),
        n('And', ['rg0', 'rl29'], ['rin']),
        n('And', ['rin', 'r_half'], ['rin2']),
        n('And', ['use_right', 'rin2'], ['vright']),
        n('Where', ['vright', 'pre_right', 'zerovec'], ['ci_tmp']),
        n('Where', ['vleft', 'pre_left', 'ci_tmp'], ['colidx']),
        n('Clip', ['colidx', 'z0', 'zG1'], ['colidx_c']),
        # taller box -> reflect rows (cols identity), else reflect cols
        n('Sub', ['r1', 'r0'], ['dh']),
        n('Sub', ['c1', 'c0'], ['dw']),
        n('Greater', ['dh', 'dw'], ['taller']),                 # scalar bool
        n('Where', ['taller', 'rowidx_c', 'idx'], ['rowsel']),
        n('Where', ['taller', 'idx', 'colidx_c'], ['colsel']),
    ]

    # --- single gather chain reflects active axis (other = identity).
    #     invalid output rows/cols map to index 0 (always 5-empty). Within the
    #     GxG grid every cell is in-grid, so no present mask is needed. ---
    nodes += [
        n('Gather', ['five', 'rowsel'], ['g1'], axis=2),        # (1,1,G,G) bool
        n('Gather', ['g1', 'colsel'], ['out5'], axis=3),
        n('Or', ['two', 'out5'], ['tu5']),
        n('Not', ['tu5'], ['out0']),                            # bg = ~(2|5)
        n('Expand', ['false1', 'gshapeG'], ['zg']),             # (1,1,G,G) zeros
        # only channels 0..5 carry content; concat them, then Pad adds the 4
        # trailing zero channels AND the spatial padding to 30x30 in one op.
        n('Concat',
          ['out0', 'zg', 'two', 'zg', 'zg', 'out5'],
          ['cat'], axis=1),                                     # (1,6,G,G)
        n('Pad', ['cat', 'padsG', 'falseS'], ['output']),       # (1,10,30,30)
    ]
    inits.append(helper.make_tensor('false1', T.BOOL, [1], [False]))
    inits.append(helper.make_tensor('falseS', T.BOOL, [], [False]))
    ci('gshapeG', [4], [1, 1, G, G])
    # Pad ends: +4 channels, +(30-G) rows, +(30-G) cols
    ci('padsG', [8], [0, 0, 0, 0, 0, 4, 30 - G, 30 - G])

    graph = helper.make_graph(
        nodes, 'task390',
        [helper.make_tensor_value_info('input', T.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', T.BOOL, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model




def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 390)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={None if mem is None else mem + params} points={points}')


if __name__ == '__main__':
    main()
