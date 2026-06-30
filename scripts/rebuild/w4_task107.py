#!/usr/bin/env python
"""Task 107 minimal ONNX rebuild.

Rule (verified exact on all 266 train+test+arc-gen examples):
  Input is 5x5.  S = number of distinct nonzero colors (2..6).
  Output is (5S x 5S): the 5x5 input upscaled S-fold (each cell -> SxS block,
  i.e. kron(input, ones(S,S))).  Then 4 diagonal rays of color 2 are drawn
  from the 4 corners of the upscaled 2x2 inner block outward (one diagonal
  step per cell) until they leave the 4S x 4S inner region.  The block is the
  unique 2x2 nonzero region inside the inner 4x4 (top-left corner (r0,c0),
  r0,c0 in {0,1}); rays are clipped to [0,4S).  The 2s overwrite background.

Construction (all static shapes; mem=29870 params=140 cost=30010, beats 72651):
  * S = #present color channels (ReduceSum>0 over channels 1..9).
  * upscale by S as a pure nearest/kron resampling: threshold the 5x5 one-hot to
    bool, pad a zero 6th row+col, then two index-Gathers with idx=min(floor(c/S),5)
    (out-of-grid coords land on the all-False padding row/col) -> base_bool.
  * r0,c0 = ArgMax of the inner-4x4 nonzero row/col sums.
  * the 4 diagonal rays lie on exactly two lines Y-X==(r0-c0)S and Y+X==(r0+c0+2)S-1;
    Mb = (those lines) AND in-region AND NOT in-block, all in bool/fp16 (1,1,30,30).
  * a color-2 cell is a background cell with ch0->ch2 flipped, so
    output = base_bool XOR (Mb & {ch0,ch2}); bool output tensor is free.
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task107.onnx'
TASK = 107

def build():
    Yg = np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1)
    Xg = np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30)

    inits = [
        numpy_helper.from_array(np.array(4.0, np.float16), 'four'),
        numpy_helper.from_array(np.array(2.0, np.float16), 'twof'),
        numpy_helper.from_array(np.array(1.0, np.float16), 'onef'),
        numpy_helper.from_array(np.array(0.0, np.float32), 'zerof'),
        numpy_helper.from_array(Yg, 'Yg'),
        numpy_helper.from_array(Xg, 'Xg'),
        # slice consts for in5 (channels 0..9, rows 0..4, cols 0..4)
        numpy_helper.from_array(np.array([0, 0], np.int64), 'st0'),
        numpy_helper.from_array(np.array([5, 5], np.int64), 'en5'),
        numpy_helper.from_array(np.array([2, 3], np.int64), 'ax23'),
        # inner 4x4 slice
        numpy_helper.from_array(np.array([0, 0], np.int64), 'st0b'),
        numpy_helper.from_array(np.array([4, 4], np.int64), 'en4'),
    ]

    nodes = []

    # ---- S = number of distinct nonzero colors ----
    # chan_present[c] = (sum over H,W of input[:,c]) > 0
    nodes.append(helper.make_node('ReduceSum', ['input'], ['chsum'],
                                  axes=[2, 3], keepdims=0))   # (1,10)
    nodes.append(helper.make_node('Greater', ['chsum', 'zerof'], ['chpos']))  # (1,10) bool
    nodes.append(helper.make_node('Cast', ['chpos'], ['chposf'], to=TensorProto.FLOAT16))
    # drop channel 0, sum channels 1..9
    nodes.append(helper.make_node('Slice', ['chposf', 'one_i', 'ten_i', 'ax1_i'], ['chpos19']))
    nodes.append(helper.make_node('ReduceSum', ['chpos19'], ['Sf'], axes=[1], keepdims=0))  # (1,)
    nodes.append(helper.make_node('Cast', ['Sf'], ['Si'], to=TensorProto.INT64))  # (1,) S as int
    inits += [
        numpy_helper.from_array(np.array([1], np.int64), 'one_i'),
        numpy_helper.from_array(np.array([10], np.int64), 'ten_i'),
        numpy_helper.from_array(np.array([1], np.int64), 'ax1_i'),
    ]

    # ---- upscale by S via two index-gathers (pure nearest, kron) ----
    # in5 = input[:, :, :5, :5]; pad a zero 6th row AND col, threshold to bool.
    nodes.append(helper.make_node('Slice', ['input', 'st0', 'en5', 'ax23'], ['in5f']))  # (1,10,5,5)
    nodes.append(helper.make_node('Cast', ['in5f'], ['in5h'], to=TensorProto.FLOAT16))
    nodes.append(helper.make_node('Pad', ['in5h', 'pad66', 'zh'], ['in6']))  # (1,10,6,6) fp16
    nodes.append(helper.make_node('Greater', ['in6', 'zh'], ['pin']))         # (1,10,6,6) bool
    # idx[c]=min(floor(c/S),5): valid coord(<5S)->0..4, invalid(>=5S)->5 (zero row/col).
    nodes.append(helper.make_node('Div', ['Xrow', 'Si'], ['idxc0']))     # (30,) int64 = floor(c/S)
    nodes.append(helper.make_node('Min', ['idxc0', 'five_i'], ['gidx']))  # clamp to <=5
    nodes.append(helper.make_node('Gather', ['pin', 'gidx'], ['grow'], axis=2))   # (1,10,30,6) bool
    nodes.append(helper.make_node('Gather', ['grow', 'gidx'], ['base_bool'], axis=3))  # (1,10,30,30)
    inits += [
        numpy_helper.from_array(np.arange(30, dtype=np.int64), 'Xrow'),
        numpy_helper.from_array(np.array([5], np.int64), 'five_i'),
        # pad: begins=[0,0,0,0], ends=[0,0,1,1] -> one extra zero row and col
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 1, 1], np.int64), 'pad66'),
    ]

    # ---- r0, c0 from inner 4x4 nonzero mask ----
    # ch0inner = input[:, 0:1, :4, :4] ; inner_nz = 1 - ch0inner  (1,1,4,4)
    nodes.append(helper.make_node('Slice', ['input', 'st_chi', 'en_chi', 'ax_chi'], ['ch0inner']))
    nodes.append(helper.make_node('Cast', ['ch0inner'], ['ch0inh'], to=TensorProto.FLOAT16))
    nodes.append(helper.make_node('Sub', ['onef', 'ch0inh'], ['inner']))  # (1,1,4,4) fp16
    inits += [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), 'st_chi'),
        numpy_helper.from_array(np.array([1, 4, 4], np.int64), 'en_chi'),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), 'ax_chi'),
    ]
    # rowsum over cols (axis3), colsum over rows (axis2)
    nodes.append(helper.make_node('ReduceSum', ['inner'], ['rowsum'], axes=[3], keepdims=0))  # (1,1,4)
    nodes.append(helper.make_node('ReduceSum', ['inner'], ['colsum'], axes=[2], keepdims=0))  # (1,1,4)
    # r0 = argmax(rowsum>0) == first index where rowsum>0. Since rowsum is 0,0,..,2,2,..,0
    # argmax of rowsum gives the first max (ties -> first). rowsum has two 2's; argmax->first 2 = r0.
    nodes.append(helper.make_node('ArgMax', ['rowsum'], ['r0i'], axis=2, keepdims=0))  # (1,1)
    nodes.append(helper.make_node('ArgMax', ['colsum'], ['c0i'], axis=2, keepdims=0))  # (1,1)
    nodes.append(helper.make_node('Cast', ['r0i'], ['r0f'], to=TensorProto.FLOAT16))
    nodes.append(helper.make_node('Cast', ['c0i'], ['c0f'], to=TensorProto.FLOAT16))
    # reshape r0f,c0f to scalars usable in broadcast (1,1,1,1)
    nodes.append(helper.make_node('Reshape', ['r0f', 'sh1111'], ['r0s']))
    nodes.append(helper.make_node('Reshape', ['c0f', 'sh1111'], ['c0s']))
    inits.append(numpy_helper.from_array(np.array([1, 1, 1, 1], np.int64), 'sh1111'))

    # ---- corners + two diagonal lines ----
    # The four rays lie on just two lines (verified): Y-X==d1 and Y+X==d2, where
    # d1=(r0-c0)S, d2=(r0+c0+2)S-1.  Mask = (those lines) AND inregion AND NOT inblock.
    nodes.append(helper.make_node('Reshape', ['Sf', 'sh1111'], ['Sb']))  # (1,1,1,1) fp16
    nodes.append(helper.make_node('Mul', ['r0s', 'Sb'], ['br0']))        # r0*S
    nodes.append(helper.make_node('Mul', ['c0s', 'Sb'], ['bc0']))        # c0*S
    nodes.append(helper.make_node('Add', ['r0s', 'twof'], ['r0p2']))
    nodes.append(helper.make_node('Mul', ['r0p2', 'Sb'], ['r0p2S']))
    nodes.append(helper.make_node('Sub', ['r0p2S', 'onef'], ['br1']))    # (r0+2)*S-1
    nodes.append(helper.make_node('Add', ['c0s', 'twof'], ['c0p2']))
    nodes.append(helper.make_node('Mul', ['c0p2', 'Sb'], ['c0p2S']))
    nodes.append(helper.make_node('Sub', ['c0p2S', 'onef'], ['bc1']))    # (c0+2)*S-1
    nodes.append(helper.make_node('Mul', ['four', 'Sb'], ['N']))
    # d1 = br0-bc0 = (r0-c0)S ; d2 = br0+bc1 = (r0+c0+2)S-1
    nodes.append(helper.make_node('Sub', ['br0', 'bc0'], ['d1']))
    nodes.append(helper.make_node('Add', ['br0', 'bc1'], ['d2']))

    # the two diagonal lines, computed without a full float grid:
    #   eqA: Yg == Xg + d1  ;  eqB: Yg == d2 - Xg   (Xg-side terms stay (1,1,1,30))
    nodes.append(helper.make_node('Add', ['Xg', 'd1'], ['Xpd1']))   # (1,1,1,30) fp16
    nodes.append(helper.make_node('Sub', ['d2', 'Xg'], ['d2mX']))   # (1,1,1,30) fp16
    nodes.append(helper.make_node('Equal', ['Yg', 'Xpd1'], ['eqA']))  # (1,1,30,30) bool
    nodes.append(helper.make_node('Equal', ['Yg', 'd2mX'], ['eqB']))
    nodes.append(helper.make_node('Or', ['eqA', 'eqB'], ['diag']))    # (1,1,30,30)

    # outblock = NOT(br0<=Y<=br1 AND bc0<=X<=bc1)  (kept small until the Or)
    nodes.append(helper.make_node('GreaterOrEqual', ['Yg', 'br0'], ['Yge0']))
    nodes.append(helper.make_node('LessOrEqual', ['Yg', 'br1'], ['Yle1']))
    nodes.append(helper.make_node('GreaterOrEqual', ['Xg', 'bc0'], ['Xge0']))
    nodes.append(helper.make_node('LessOrEqual', ['Xg', 'bc1'], ['Xle1']))
    nodes.append(helper.make_node('And', ['Yge0', 'Yle1'], ['Yinb']))   # (1,1,30,1)
    nodes.append(helper.make_node('And', ['Xge0', 'Xle1'], ['Xinb']))   # (1,1,1,30)
    nodes.append(helper.make_node('Not', ['Yinb'], ['Ynb']))            # (1,1,30,1)
    nodes.append(helper.make_node('Not', ['Xinb'], ['Xnb']))            # (1,1,1,30)
    nodes.append(helper.make_node('Or', ['Ynb', 'Xnb'], ['outblock']))  # (1,1,30,30)

    # inregion: Yg<N and Xg<N (Yin/Xin stay small until ANDed with the full grids)
    nodes.append(helper.make_node('Less', ['Yg', 'N'], ['Yin']))   # (1,1,30,1)
    nodes.append(helper.make_node('Less', ['Xg', 'N'], ['Xin']))   # (1,1,1,30)
    nodes.append(helper.make_node('And', ['diag', 'outblock'], ['do']))  # (1,1,30,30)
    nodes.append(helper.make_node('And', ['do', 'Yin'], ['doy']))        # (1,1,30,30)
    nodes.append(helper.make_node('And', ['doy', 'Xin'], ['Mb']))        # (1,1,30,30) bool

    # ---- combine ----
    # At a mask cell base_bool is (ch0=True, all others False).  Flipping ch0 and
    # ch2 there gives (ch2=True, ch0=False) -> a color-2 cell.
    # output = base_bool XOR (Mb & {ch0,ch2}).
    nodes.append(helper.make_node('And', ['Mb', 'oh02b'], ['flip']))     # (1,10,30,30) bool
    nodes.append(helper.make_node('Xor', ['base_bool', 'flip'], ['output']))
    oh02b = np.zeros((1, 10, 1, 1), bool); oh02b[0, 0] = True; oh02b[0, 2] = True
    inits += [
        numpy_helper.from_array(oh02b, 'oh02b'),
        numpy_helper.from_array(np.array(0.0, np.float16), 'zh'),
    ]

    graph = helper.make_graph(
        nodes, 'task107',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(build(), OUT)
    print('saved', OUT)
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}')
    assert wrong == 0, 'model not exact!'


if __name__ == '__main__':
    main()
