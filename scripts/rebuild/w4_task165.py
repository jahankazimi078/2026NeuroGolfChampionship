#!/usr/bin/env python
"""task165 minimal ONNX rebuild.

Rule (verified exact on all 265 examples = train+test+arc-gen):
  The grid contains exactly two foreground colors. One color forms a fixed
  10-cell connected "funnel" template (a 4x7 down-arrow with a hole);
  the other color appears as scattered single "dots".
  For each column spanned by the funnel, let s be the cell directly BELOW the
  bottom-most funnel cell of that column. If a dot exists in that column at row
  >= s, paint that whole column with the dot color from row s down to the bottom
  edge of the grid. Everything else is unchanged.

Funnel vs dot are told apart by a depthwise correlation with the funnel kernel:
  the funnel channel scores 10 at its apex; the dot channel never exceeds 5.

Graph (opset 12), operating on one-hot X (1,10,30,30):
  cnt    = ReduceSum(X,[2,3])                  # per-channel pixel count
  R      = Conv_depthwise(X, K)                # K = funnel template (10 ones)
  rmax   = ReduceMax(R,[2,3])                  # 10 on funnel channel, <=5 else
  fun_sel= chmask * (rmax > 5.5)               # (1,10,1,1) selects funnel chan
  dot_sel= chmask * (cnt > 0) * (rmax < 5.5)   # selects dot channel
  fun    = ReduceSum(X*fun_sel,[1])            # (1,1,30,30) funnel mask
  dot    = ReduceSum(X*dot_sel,[1])            # dot mask
  present= ReduceSum(X,[1])                     # in-grid mask (clips pad)
  csd    = CumSum(fun, axis=2)                  # funnel sum at/above row
  csu    = CumSum(fun, axis=2, reverse=1)       # funnel sum at/below row
  A      = (csd - fun) > 0                      # funnel strictly above cell
  B      = csu > 0                              # funnel at-or-below cell
  region = A * (1 - B)                          # candidate stream cell
  colhit = ReduceSum(dot*region, axis=2) > 0    # column has a triggering dot
  stream = region * colhit * present
  out    = X*(1-stream) + dot_sel*stream
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task165.onnx'

KTEMPLATE = np.array([[0, 0, 0, 1, 0, 0, 0],
                      [0, 0, 1, 1, 1, 0, 0],
                      [0, 1, 1, 0, 1, 1, 0],
                      [1, 0, 0, 0, 0, 0, 1]], np.float32)


def build():
    # depthwise conv weight: (10,1,4,7) each channel uses the funnel kernel
    W = np.zeros((10, 1, 4, 7), np.float32)
    for ch in range(10):
        W[ch, 0] = KTEMPLATE
    chmask = np.zeros((1, 10, 1, 1), np.float32)
    chmask[0, 1:] = 1.0

    def C(name, arr, dt=TensorProto.FLOAT):
        return helper.make_node('Constant', [], [name],
                                value=helper.make_tensor(name + '_v', dt,
                                    list(np.shape(arr)), np.array(arr).flatten().tolist()))

    Wf16 = W.astype(np.float16)
    chmask16 = chmask.astype(np.float16)
    e0 = np.zeros((1, 10, 1, 1), np.float16)
    e0[0, 0] = 1.0  # one-hot at background channel

    def f16init(name, arr):
        return helper.make_tensor(name, TensorProto.FLOAT16, list(arr.shape),
                                  arr.astype(np.float16).flatten().tolist())

    inits = [
        f16init('W', Wf16),
        f16init('chmask', chmask16),
        # exclusive (strictly-above) column kernel: current row tap = 0
        f16init('Kabove', np.concatenate([np.ones(29, np.float16),
                                          np.zeros(1, np.float16)]).reshape(1, 1, 30, 1)),
        helper.make_tensor('thr', TensorProto.FLOAT16, [1],
                           np.array([5.5], np.float16).tolist()),
        helper.make_tensor('zeroh', TensorProto.FLOAT16, [1],
                           np.array([0.0], np.float16).tolist()),
    ]

    H16 = TensorProto.FLOAT16
    nodes = [
        helper.make_node('Cast', ['input'], ['xh'], to=H16),     # fp16 input copy (1,10,30,30)
        # ---- channel selectors (all (1,10,1,1)) ----
        helper.make_node('ReduceSum', ['xh'], ['cnt'], axes=[2, 3], keepdims=1),
        helper.make_node('Conv', ['xh', 'W'], ['R'], group=10, kernel_shape=[4, 7]),  # fp16 (1,10,27,24)
        helper.make_node('ReduceMax', ['R'], ['rmax'], axes=[2, 3], keepdims=1),
        helper.make_node('Greater', ['rmax', 'thr'], ['rmax_hi']),
        helper.make_node('Cast', ['rmax_hi'], ['rmax_hi_h'], to=H16),
        helper.make_node('Mul', ['rmax_hi_h', 'chmask'], ['fun_sel']),   # selects funnel chan
        helper.make_node('Less', ['rmax', 'thr'], ['rmax_lo']),
        helper.make_node('Cast', ['rmax_lo'], ['rmax_lo_h'], to=H16),
        helper.make_node('Greater', ['cnt', 'zeroh'], ['cnt_pos']),
        helper.make_node('Cast', ['cnt_pos'], ['cnt_pos_h'], to=H16),
        helper.make_node('Mul', ['rmax_lo_h', 'cnt_pos_h'], ['dlo']),
        helper.make_node('Mul', ['dlo', 'chmask'], ['dot_sel']),         # selects dot chan
        # ---- single-channel masks via dynamic-weight 1x1 Conv (no big product) ----
        helper.make_node('Conv', ['xh', 'fun_sel'], ['fun']),            # fp16 (1,1,30,30)
        helper.make_node('Conv', ['xh', 'dot_sel'], ['dot']),            # fp16 (1,1,30,30)
        helper.make_node('ReduceSum', ['xh'], ['present'], axes=[1], keepdims=1),  # in-grid mask
        # ---- funnel cumulative (strictly above) via triangular (30x1) conv (fp16) ----
        helper.make_node('Conv', ['fun', 'Kabove'], ['csd'], pads=[29, 0, 0, 0],
                         kernel_shape=[30, 1]),                 # sum rows strictly above r
        helper.make_node('ReduceSum', ['fun'], ['coltot'], axes=[2], keepdims=1),  # (1,1,1,30)
        # region = (csd==coltot) AND (coltot>0): all funnel strictly above this cell
        helper.make_node('Equal', ['csd', 'coltot'], ['Beq']),
        helper.make_node('Greater', ['coltot', 'zeroh'], ['cpos']),     # (1,1,1,30) bool tiny
        helper.make_node('And', ['Beq', 'cpos'], ['regionb']),
        helper.make_node('Cast', ['regionb'], ['region'], to=H16),       # fp16 (1,1,30,30)
        # colhit: column contains a dot inside region   (1,1,1,30 bool)
        helper.make_node('Mul', ['dot', 'region'], ['dr']),
        helper.make_node('ReduceSum', ['dr'], ['colsum'], axes=[2], keepdims=1),
        helper.make_node('Greater', ['colsum', 'zeroh'], ['colhitb']),
        # present>0 (in-grid) bool
        helper.make_node('Greater', ['present', 'zeroh'], ['pres_b']),
        # stream = region AND colhit AND present  (bool (1,1,30,30), broadcasts over channels)
        helper.make_node('And', ['regionb', 'colhitb'], ['rcb']),
        helper.make_node('And', ['rcb', 'pres_b'], ['stream']),
        # output = Where(stream, dot_sel, xh): set ONLY dot channel at stream cells
        helper.make_node('Where', ['stream', 'dot_sel', 'xh'], ['output']),
    ]

    graph = helper.make_graph(
        nodes, 'task165',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT16, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


def main():
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 165)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={None if mem is None else mem + params} '
          f'points={None if points is None else round(points,4)}')


if __name__ == '__main__':
    main()
