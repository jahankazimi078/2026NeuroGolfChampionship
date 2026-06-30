#!/usr/bin/env python
"""task250 minimal ONNX rebuild.

Rule (verified exact on all 265 train+test+arc-gen examples):
  10x10 grids, colors {0,2,5}.  There is one fixed 2x2 block of color 2 and
  several scattered color-5 pixels.  The 2-block is unchanged.  Each 5 pixel
  "snaps" to the 8-neighbourhood ring immediately around the block: its row is
  clamped to [r0-1, r1+1] and its column to [c0-1, c1+1] (r0..r1, c0..c1 = block
  bounds).  No two 5s ever collide.

  The row clamp and column clamp are independent (separable), so the 5 image
  M5 transforms as  out5 = A @ M5 @ B^T  where A (row map) and B (col map) are
  permutation/aggregation matrices for clamp(., lo, hi).

  A is built from the block "band" b = dilate(rowhas, r=1) (= rows lo..hi):
    below = (cumsum(b)==0)            # rows y < lo  -> map to lo
    above = (revcumsum(b)==0)         # rows y > hi  -> map to hi
    lo_oh = b * (cumsum(b)==1)        # one-hot of lo
    hi_oh = b * (revcumsum(b)==1)     # one-hot of hi
    A = diag(b) + outer(lo_oh, below) + outer(hi_oh, above)
  Same for B from colhas.

  Output one-hot: ch2 = m2, ch5 = out5, ch0 = 1 - max(m2, out5) (background),
  all other channels 0; grid is the 10x10 region, pad region all zero.
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task250.onnx'

N = 10
I_N = np.eye(N, dtype=np.float32)
# tridiagonal dilation matrix: (D @ v)>0 == binary dilate v by radius 1
D = ((np.abs(np.subtract.outer(np.arange(N), np.arange(N))) <= 1)).astype(np.float32)


def build():
    nodes = []
    inits = []

    def C(name, arr, dt=TensorProto.FLOAT):
        a = np.asarray(arr)
        if dt == TensorProto.FLOAT16:
            t = helper.make_tensor(name, dt, list(a.shape),
                                   a.astype(np.float16).tobytes(), raw=True)
        else:
            t = helper.make_tensor(name, dt, list(a.shape), a.flatten().tolist())
        inits.append(t)

    F16 = TensorProto.FLOAT16
    C('D', D.astype(np.float16), F16)
    C('I', I_N.astype(np.float16), F16)
    C('zero', np.array(0.0, np.float16), F16)
    C('one', np.array(1.0, np.float16), F16)
    C('zero32', np.array(0.0, np.float32))
    C('one32', np.array(1.0, np.float32))
    # slice constants
    C('s2_st', [2, 0, 0], TensorProto.INT64); C('s2_en', [3, 10, 10], TensorProto.INT64)
    C('s5_st', [5, 0, 0], TensorProto.INT64); C('s5_en', [6, 10, 10], TensorProto.INT64)
    C('s_ax', [1, 2, 3], TensorProto.INT64)
    C('sh_grid', [10, 10], TensorProto.INT64)
    C('sh_col', [10, 1], TensorProto.INT64)
    C('sh_row', [1, 10], TensorProto.INT64)

    # --- slice channels 2 and 5 of the input (1,10,30,30) -> (1,1,10,10) ---
    nodes.append(helper.make_node('Slice', ['input', 's2_st', 's2_en', 's_ax'], ['m2_4d']))
    nodes.append(helper.make_node('Slice', ['input', 's5_st', 's5_en', 's_ax'], ['m5_4d']))
    nodes.append(helper.make_node('Cast', ['m2_4d'], ['m2_h'], to=TensorProto.FLOAT16))
    nodes.append(helper.make_node('Cast', ['m5_4d'], ['m5_h'], to=TensorProto.FLOAT16))
    nodes.append(helper.make_node('Reshape', ['m2_h', 'sh_grid'], ['m2']))  # (10,10) fp16
    nodes.append(helper.make_node('Reshape', ['m5_h', 'sh_grid'], ['m5']))  # (10,10) fp16

    # --- rowhas / colhas (length-10 vectors as (10,1)/(1,10)) ---
    nodes.append(helper.make_node('ReduceMax', ['m2'], ['rh'], axes=[1], keepdims=1))  # (10,1)
    nodes.append(helper.make_node('ReduceMax', ['m2'], ['ch'], axes=[0], keepdims=1))  # (1,10)

    def band_to_A(prefix, hasvec_colvec, transpose=False):
        # hasvec_colvec: (10,1) column vector of presence -> returns name of A (10,10)
        # band = (D @ has) > 0  as float
        nodes.append(helper.make_node('MatMul', ['D', hasvec_colvec], [f'{prefix}_dil']))  # (10,1) fp16
        nodes.append(helper.make_node('Greater', [f'{prefix}_dil', 'zero'], [f'{prefix}_bb']))  # bool
        # fp16 band (for diag) and fp32 band (for cumsum, which lacks fp16 support)
        nodes.append(helper.make_node('Cast', [f'{prefix}_bb'], [f'{prefix}_bcol'], to=TensorProto.FLOAT16))
        nodes.append(helper.make_node('Reshape', [f'{prefix}_bcol', 'sh_col'], [f'{prefix}_b']))  # (10,1) fp16
        nodes.append(helper.make_node('Cast', [f'{prefix}_bb'], [f'{prefix}_b32c'], to=TensorProto.FLOAT))
        nodes.append(helper.make_node('Reshape', [f'{prefix}_b32c', 'sh_col'], [f'{prefix}_b32']))  # (10,1) fp32
        # cumsum along axis0 (fp32)
        nodes.append(helper.make_node('CumSum', [f'{prefix}_b32', f'ax0'], [f'{prefix}_cb']))
        nodes.append(helper.make_node('CumSum', [f'{prefix}_b32', f'ax0'], [f'{prefix}_cr'], reverse=1))
        # below = cb==0 ; above = cr==0
        nodes.append(helper.make_node('Equal', [f'{prefix}_cb', 'zero32'], [f'{prefix}_below_b']))
        nodes.append(helper.make_node('Cast', [f'{prefix}_below_b'], [f'{prefix}_below'], to=TensorProto.FLOAT16))
        nodes.append(helper.make_node('Equal', [f'{prefix}_cr', 'zero32'], [f'{prefix}_above_b']))
        nodes.append(helper.make_node('Cast', [f'{prefix}_above_b'], [f'{prefix}_above'], to=TensorProto.FLOAT16))
        # lo_oh = b * (cb==1) ; hi_oh = b * (cr==1)
        nodes.append(helper.make_node('Equal', [f'{prefix}_cb', 'one32'], [f'{prefix}_lo1_b']))
        nodes.append(helper.make_node('Cast', [f'{prefix}_lo1_b'], [f'{prefix}_lo1'], to=TensorProto.FLOAT16))
        nodes.append(helper.make_node('Mul', [f'{prefix}_b', f'{prefix}_lo1'], [f'{prefix}_lo']))
        nodes.append(helper.make_node('Equal', [f'{prefix}_cr', 'one32'], [f'{prefix}_hi1_b']))
        nodes.append(helper.make_node('Cast', [f'{prefix}_hi1_b'], [f'{prefix}_hi1'], to=TensorProto.FLOAT16))
        nodes.append(helper.make_node('Mul', [f'{prefix}_b', f'{prefix}_hi1'], [f'{prefix}_hi']))
        # diag(b): I * b^T (b as (1,10) row) -> need b as row. b is (10,1); reshape to (1,10)
        nodes.append(helper.make_node('Reshape', [f'{prefix}_b', 'sh_row'], [f'{prefix}_brow']))  # (1,10)
        nodes.append(helper.make_node('Mul', ['I', f'{prefix}_brow'], [f'{prefix}_diag']))  # (10,10)
        # outer products. For A (row map): outer(lo, below)+outer(hi, above).
        # For B^T (transpose): outer(below, lo)+outer(above, hi).
        # below/above are (10,1) col vectors; lo/hi are (10,1) col vectors.
        nodes.append(helper.make_node('Reshape', [f'{prefix}_below', 'sh_row'], [f'{prefix}_belowr']))  # (1,10)
        nodes.append(helper.make_node('Reshape', [f'{prefix}_above', 'sh_row'], [f'{prefix}_abover']))  # (1,10)
        nodes.append(helper.make_node('Reshape', [f'{prefix}_lo', 'sh_row'], [f'{prefix}_lor']))  # (1,10)
        nodes.append(helper.make_node('Reshape', [f'{prefix}_hi', 'sh_row'], [f'{prefix}_hir']))  # (1,10)
        if not transpose:
            nodes.append(helper.make_node('MatMul', [f'{prefix}_lo', f'{prefix}_belowr'], [f'{prefix}_olo']))
            nodes.append(helper.make_node('MatMul', [f'{prefix}_hi', f'{prefix}_abover'], [f'{prefix}_ohi']))
        else:
            nodes.append(helper.make_node('MatMul', [f'{prefix}_below', f'{prefix}_lor'], [f'{prefix}_olo']))
            nodes.append(helper.make_node('MatMul', [f'{prefix}_above', f'{prefix}_hir'], [f'{prefix}_ohi']))
        nodes.append(helper.make_node('Add', [f'{prefix}_diag', f'{prefix}_olo'], [f'{prefix}_t1']))
        nodes.append(helper.make_node('Add', [f'{prefix}_t1', f'{prefix}_ohi'], [f'{prefix}_A']))  # (10,10)
        return f'{prefix}_A'

    C('ax0', [0], TensorProto.INT64)
    # ch is (1,10); reshape to (10,1) for band_to_A
    nodes.append(helper.make_node('Reshape', ['ch', 'sh_col'], ['ch_col']))
    A = band_to_A('R', 'rh')   # row map (10,10)
    Bm = band_to_A('C', 'ch_col', transpose=True)  # col map transposed (B^T)

    # out5 = A @ m5 @ B^T ; build BT = B^T directly to skip a Transpose.
    nodes.append(helper.make_node('MatMul', [A, 'm5'], ['Am5']))         # (10,10)
    nodes.append(helper.make_node('MatMul', ['Am5', Bm], ['out5f']))     # Bm is already B^T

    # background ch0 = 1 - max(m2, out5)
    nodes.append(helper.make_node('Max', ['m2', 'out5f'], ['fg']))       # (10,10)
    nodes.append(helper.make_node('Sub', ['one', 'fg'], ['ch0']))        # (10,10)
    nodes.append(helper.make_node('Sub', ['m2', 'm2'], ['zplane_f']))    # (10,10) all zero float

    # assemble channels as UINT8 early to keep big intermediates 1 byte/elem.
    C('sh_plane', [1, 1, 10, 10], TensorProto.INT64)
    # uint8 masks (1 where >0)
    nodes.append(helper.make_node('Greater', ['ch0', 'zero'], ['ch0_b']))
    nodes.append(helper.make_node('Cast', ['ch0_b'], ['ch0_u'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Greater', ['m2', 'zero'], ['m2_b']))
    nodes.append(helper.make_node('Cast', ['m2_b'], ['m2_u'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Greater', ['out5f', 'zero'], ['o5_b']))
    nodes.append(helper.make_node('Cast', ['o5_b'], ['o5_u'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Greater', ['zplane_f', 'one'], ['zf_b']))  # always false
    nodes.append(helper.make_node('Cast', ['zf_b'], ['zf_u'], to=TensorProto.UINT8))
    plane_names = []
    for ci in range(10):
        if ci == 0: src = 'ch0_u'
        elif ci == 2: src = 'm2_u'
        elif ci == 5: src = 'o5_u'
        else: src = 'zf_u'
        pn = f'p{ci}'
        nodes.append(helper.make_node('Reshape', [src, 'sh_plane'], [pn]))
        plane_names.append(pn)
    nodes.append(helper.make_node('Concat', plane_names, ['stack_u'], axis=1))  # (1,10,10,10) uint8
    # pad spatial dims to 30x30 with constant 0 -> output directly (free output tensor)
    C('pads', [0, 0, 0, 0, 0, 0, 20, 20], TensorProto.INT64)  # axes N,C,H,W begin/end
    C('czero_u', np.array(0, np.uint8), TensorProto.UINT8)
    nodes.append(helper.make_node('Pad', ['stack_u', 'pads', 'czero_u'], ['output']))  # (1,10,30,30)

    graph = helper.make_graph(
        nodes, 'task250',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.UINT8, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


def main():
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 250)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={None if mem is None else mem + params} '
          f'points={None if points is None else round(points,4)}')


if __name__ == '__main__':
    main()
