#!/usr/bin/env python
"""task263 minimal ONNX rebuild.

Rule (verified exact on all 267 train+test+arc-gen examples):
The input is N (3..5) monochrome 3x3 subgrids stacked along the long axis
(vertically Nx3 or horizontally 3xN).  Exactly one subgrid has a nonzero-cell
PATTERN different from all the others (the rest share one common pattern).
The output (always 3x3) is that unique subgrid, color preserved, at top-left.

Memory-golfed graph.  No full-resolution tensor: we slice (channels 1..9 only)
the two thin strips that can contain blocks -- the top block-row (rows 0:3,
cols 0:15) and the left block-column below it (rows 3:15, cols 0:3) -- giving 9
distinct candidate 3x3 blocks (one orientation's strip holds the real blocks,
the other holds block 0 + empties).  Selection logic runs in bool/float.

  top_in  = input[:,1:10,0:3,0:15]    left_in = input[:,1:10,3:15,0:3]
  occ = ReduceSum(strip,ch) ; colorsum = Conv(strip, weight = colour index 1..9)
  reshape both to per-block (5,9)/(4,9) ; concat -> ob (9,9), cs (9,9)
  obb = ob>0 ; cnt = sum_9(obb) ; real = cnt>0 ; ones = sum_blocks(obb)
  common = 2*ones > nreal ; diff = sum_9(obb XOR common) ; uniq = real AND diff>0
  uniqpat = uniq(1,9) MatMul obb(9,9)        (1,9) unique block pattern
  m = sum(uniq*colorsum_block)/sum(uniq*cnt) (its single colour index)
  colour one-hot = relu(1-(ch-m)^2) (10,1) ; out = onehot x uniqpat ; row0 = 1-uniqpat
  reshape (1,10,3,3) ; Pad to (1,10,30,30).
Each subgrid is monochrome so exactly one channel >0 per output cell; pad <=0.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task263.onnx'

I64 = TensorProto.INT64
F = TensorProto.FLOAT
B = TensorProto.BOOL
I32 = TensorProto.INT32


def build():
    nodes, inits, vis = [], [], []

    def c(name, dtype, dims, vals):
        inits.append(helper.make_tensor(name, dtype, dims, vals))

    def vi(name, dims, dt=F):
        vis.append(helper.make_tensor_value_info(name, dt, dims))

    # occupancy 1x1 conv weight; colour-sum 3x3-stride3 conv weight (per-block colour sum)
    occw = np.ones((1, 9, 1, 1), np.float32)
    csw3 = np.zeros((1, 9, 3, 3), np.float32)
    for ch in range(9):
        csw3[0, ch, :, :] = ch + 1
    c('occw', F, [1, 9, 1, 1], occw.flatten().tolist())
    c('csw3', F, [1, 9, 3, 3], csw3.flatten().tolist())

    # ---- top strip (channels 1:10, rows 0:3, cols 0:15) ----
    c('t_st', I64, [4], [0, 1, 0, 0]); c('t_en', I64, [4], [1, 10, 3, 15]); c('t_ax', I64, [4], [0, 1, 2, 3])
    nodes.append(helper.make_node('Slice', ['input', 't_st', 't_en', 't_ax'], ['top_in'])); vi('top_in', [1, 9, 3, 15])
    nodes.append(helper.make_node('Conv', ['top_in', 'occw'], ['occt'], kernel_shape=[1, 1])); vi('occt', [1, 1, 3, 15])
    nodes.append(helper.make_node('Conv', ['top_in', 'csw3'], ['cst'],
                                  kernel_shape=[3, 3], strides=[3, 3])); vi('cst', [1, 1, 1, 5])
    c('sh_t1', I64, [3], [3, 5, 3])
    nodes.append(helper.make_node('Reshape', ['occt', 'sh_t1'], ['occt3'])); vi('occt3', [3, 5, 3])
    nodes.append(helper.make_node('Transpose', ['occt3'], ['occtT'], perm=[1, 0, 2])); vi('occtT', [5, 3, 3])
    c('sh_t2', I64, [2], [5, 9])
    nodes.append(helper.make_node('Reshape', ['occtT', 'sh_t2'], ['obt'])); vi('obt', [5, 9])
    c('sh_t3', I64, [2], [5, 1])
    nodes.append(helper.make_node('Reshape', ['cst', 'sh_t3'], ['cstb'])); vi('cstb', [5, 1])

    # ---- left strip (channels 1:10, rows 3:15, cols 0:3) ----
    c('l_st', I64, [4], [0, 1, 3, 0]); c('l_en', I64, [4], [1, 10, 15, 3]); c('l_ax', I64, [4], [0, 1, 2, 3])
    nodes.append(helper.make_node('Slice', ['input', 'l_st', 'l_en', 'l_ax'], ['left_in'])); vi('left_in', [1, 9, 12, 3])
    nodes.append(helper.make_node('Conv', ['left_in', 'occw'], ['occl'], kernel_shape=[1, 1])); vi('occl', [1, 1, 12, 3])
    nodes.append(helper.make_node('Conv', ['left_in', 'csw3'], ['csl'],
                                  kernel_shape=[3, 3], strides=[3, 3])); vi('csl', [1, 1, 4, 1])
    c('sh_l', I64, [2], [4, 9])
    nodes.append(helper.make_node('Reshape', ['occl', 'sh_l'], ['obl'])); vi('obl', [4, 9])
    c('sh_l1', I64, [2], [4, 1])
    nodes.append(helper.make_node('Reshape', ['csl', 'sh_l1'], ['cslb'])); vi('cslb', [4, 1])

    # ---- concat ----
    nodes.append(helper.make_node('Concat', ['obt', 'obl'], ['oc'], axis=0)); vi('oc', [9, 9])
    nodes.append(helper.make_node('Concat', ['cstb', 'cslb'], ['csblk'], axis=0)); vi('csblk', [9, 1])
    c('zf', F, [1], [0.0])
    # oc is already 0/1 (each colored cell is one-hot over channels 1..9), so use it directly.
    nodes.append(helper.make_node('Greater', ['oc', 'zf'], ['obb'])); vi('obb', [9, 9], B)

    # ---- selection ----
    c('ax1', I64, [1], [1]); c('ax0', I64, [1], [0])
    nodes.append(helper.make_node('ReduceSum', ['oc', 'ax1'], ['cnt'], keepdims=1)); vi('cnt', [9, 1])
    nodes.append(helper.make_node('Greater', ['cnt', 'zf'], ['real'])); vi('real', [9, 1], B)
    nodes.append(helper.make_node('Cast', ['real'], ['realf'], to=F)); vi('realf', [9, 1])
    nodes.append(helper.make_node('ReduceSum', ['oc', 'ax0'], ['ones'], keepdims=1)); vi('ones', [1, 9])
    nodes.append(helper.make_node('ReduceSum', ['realf', 'ax0'], ['nreal'], keepdims=1)); vi('nreal', [1, 1])
    c('two', F, [1], [2.0])
    nodes.append(helper.make_node('Mul', ['ones', 'two'], ['ones2'])); vi('ones2', [1, 9])
    nodes.append(helper.make_node('Greater', ['ones2', 'nreal'], ['common'])); vi('common', [1, 9], B)
    nodes.append(helper.make_node('Xor', ['obb', 'common'], ['xorb'])); vi('xorb', [9, 9], B)
    nodes.append(helper.make_node('Cast', ['xorb'], ['xorf'], to=F)); vi('xorf', [9, 9])
    nodes.append(helper.make_node('ReduceSum', ['xorf', 'ax1'], ['diff'], keepdims=1)); vi('diff', [9, 1])
    nodes.append(helper.make_node('Greater', ['diff', 'zf'], ['dp'])); vi('dp', [9, 1], B)
    nodes.append(helper.make_node('And', ['real', 'dp'], ['uniq_b'])); vi('uniq_b', [9, 1], B)
    nodes.append(helper.make_node('Cast', ['uniq_b'], ['uniqf'], to=F)); vi('uniqf', [9, 1])

    # ---- uniqpat via MatMul (1,9)x(9,9) ----
    nodes.append(helper.make_node('Transpose', ['uniqf'], ['uniqrow'], perm=[1, 0])); vi('uniqrow', [1, 9])
    nodes.append(helper.make_node('MatMul', ['uniqrow', 'oc'], ['uniqpat'])); vi('uniqpat', [1, 9])

    # ---- colour index ----
    nodes.append(helper.make_node('Mul', ['uniqf', 'csblk'], ['ucsv'])); vi('ucsv', [9, 1])
    nodes.append(helper.make_node('Mul', ['uniqf', 'cnt'], ['ucntv'])); vi('ucntv', [9, 1])
    nodes.append(helper.make_node('ReduceSum', ['ucsv', 'ax0'], ['ucs'], keepdims=1)); vi('ucs', [1, 1])
    nodes.append(helper.make_node('ReduceSum', ['ucntv', 'ax0'], ['ucnt'], keepdims=1)); vi('ucnt', [1, 1])
    nodes.append(helper.make_node('Div', ['ucs', 'ucnt'], ['m'])); vi('m', [1, 1])

    # ---- colour one-hot over channels 1..9 (channel 0 entry is 0 since colour>=1) ----
    chv = np.arange(10, dtype=np.float32).reshape(10, 1)
    c('chv', F, [10, 1], chv.flatten().tolist())
    nodes.append(helper.make_node('Sub', ['chv', 'm'], ['cm'])); vi('cm', [10, 1])
    nodes.append(helper.make_node('Mul', ['cm', 'cm'], ['cm2'])); vi('cm2', [10, 1])
    c('onef', F, [1], [1.0])
    nodes.append(helper.make_node('Sub', ['onef', 'cm2'], ['oh0'])); vi('oh0', [10, 1])
    nodes.append(helper.make_node('Relu', ['oh0'], ['onehot'])); vi('onehot', [10, 1])

    # ---- assemble in one MatMul: allch(10,9) = [onehot, e0](10,2) @ [uniqpat, 1-uniqpat](2,9)
    #      colored channels get onehot*uniqpat; channel 0 gets 1*(1-uniqpat) (bg). ----
    e0 = np.zeros((10, 1), np.float32); e0[0, 0] = 1.0
    c('e0', F, [10, 1], e0.flatten().tolist())
    nodes.append(helper.make_node('Concat', ['onehot', 'e0'], ['leftcat'], axis=1)); vi('leftcat', [10, 2])
    nodes.append(helper.make_node('Sub', ['onef', 'uniqpat'], ['invpat'])); vi('invpat', [1, 9])
    nodes.append(helper.make_node('Concat', ['uniqpat', 'invpat'], ['rightcat'], axis=0)); vi('rightcat', [2, 9])
    nodes.append(helper.make_node('MatMul', ['leftcat', 'rightcat'], ['allch'])); vi('allch', [10, 9])
    c('sh_f4', I64, [4], [1, 10, 3, 3])
    nodes.append(helper.make_node('Reshape', ['allch', 'sh_f4'], ['fold4'])); vi('fold4', [1, 10, 3, 3])
    c('pads', I64, [8], [0, 0, 0, 0, 0, 0, 27, 27])
    nodes.append(helper.make_node('Pad', ['fold4', 'pads'], ['output']))

    graph = helper.make_graph(
        nodes, 'task263',
        [helper.make_tensor_value_info('input', F, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', F, [1, 10, 30, 30])],
        inits, value_info=vis)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


def main():
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 263)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={mem + params} points={points:.4f}')


if __name__ == '__main__':
    main()
