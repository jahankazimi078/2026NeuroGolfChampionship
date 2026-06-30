#!/usr/bin/env python
"""task218 minimal ONNX rebuild.

Rule (verified on all 266 examples train+test+arc-gen):
The non-zero bounding box is partitioned into solid-colour rectangular blocks
forming a (2 or 3) x (2 or 3) grid of bands.  Output = collapse runs of
identical adjacent rows and identical adjacent columns -> one cell per block
carrying that block's colour.

Static formulation (no dynamic indexing):
  sig_r[r]  = sum_{c,w} c*(w+1)^2 * X[c,r,w]   injective row signature
              (squared positional weights -> no collisions; verified across 266).
  pres_r[r] = sum_{c>=1,w} X[c,r,w] > 0.
  lead_r[r] = pres_r[r] * (sig_r[r] != sig_r[r-1]).
  Sr[i,r]   = lead_r[r] * (cumsum(lead_r)[r] == i+1) for i in 0..2  -> (3,30).
  (cols symmetric -> Sc (3,30).)
  core = Sr @ X @ Sc^T  -> (10,3,3), padded to (10,30,30).
sig_r/pres_r (and sig_c/pres_c) are produced directly by single Conv layers, so
no full 30x30 intermediate is materialised.  The harness crops to the expected
size, so a fixed 3x3 core is safe for 2x2 / 2x3 / 3x2 outputs.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task218.onnx'


def build():
    nodes = []
    inits = []

    def C(name, arr, dt=TensorProto.INT64):
        inits.append(helper.make_tensor(name, dt, list(np.shape(arr)),
                                        np.array(arr).flatten().tolist()))

    ww = ((np.arange(30) + 1.0) ** 2).astype(np.float32)
    # fused conv kernels
    Krsig = np.zeros((1, 10, 1, 30), np.float32)
    Kcsig = np.zeros((1, 10, 30, 1), np.float32)
    for c in range(10):
        Krsig[0, c, 0, :] = c * ww
        Kcsig[0, c, :, 0] = c * ww
    C('Krsig', Krsig, TensorProto.FLOAT)
    C('Kcsig', Kcsig, TensorProto.FLOAT)

    C('zero', [0.0], TensorProto.FLOAT)
    C('one', [1.0], TensorProto.FLOAT)
    C('idx', [[1.], [2.], [3.]], TensorProto.FLOAT)
    C('axis1', [1])
    C('shp30', [1, 30])
    C('pad2', [0, 1, 0, 0])    # pad (1,30): axis1 begin 1
    C('st0', [0]); C('e30', [30]); C('a1', [1]); C('p1', [1])

    def axis_path(sigK, prefix):
        # sig (1,1,30,1)|(1,1,1,30); reshape to (1,30). pres = sig > 0.
        nodes.append(helper.make_node('Conv', ['input', sigK], [prefix + 'sigC']))
        nodes.append(helper.make_node('Reshape', [prefix + 'sigC', 'shp30'], [prefix + 'sig']))
        nodes.append(helper.make_node('Greater', [prefix + 'sig', 'zero'], [prefix + 'pb']))
        nodes.append(helper.make_node('Cast', [prefix + 'pb'], [prefix + 'presf'], to=TensorProto.FLOAT))
        nodes.append(helper.make_node('Pad', [prefix + 'sig', 'pad2'], [prefix + 'sigP']))
        nodes.append(helper.make_node('Slice', [prefix + 'sigP', 'st0', 'e30', 'a1', 'p1'], [prefix + 'sigS']))
        nodes.append(helper.make_node('Equal', [prefix + 'sig', prefix + 'sigS'], [prefix + 'same']))
        nodes.append(helper.make_node('Cast', [prefix + 'same'], [prefix + 'samef'], to=TensorProto.FLOAT))
        nodes.append(helper.make_node('Sub', ['one', prefix + 'samef'], [prefix + 'dif']))
        nodes.append(helper.make_node('Mul', [prefix + 'presf', prefix + 'dif'], [prefix + 'lead']))
        nodes.append(helper.make_node('CumSum', [prefix + 'lead', 'axis1'], [prefix + 'cs']))
        nodes.append(helper.make_node('Equal', [prefix + 'cs', 'idx'], [prefix + 'eq']))
        nodes.append(helper.make_node('Cast', [prefix + 'eq'], [prefix + 'eqf'], to=TensorProto.FLOAT))
        nodes.append(helper.make_node('Mul', [prefix + 'eqf', prefix + 'lead'], [prefix + 'S']))  # (3,30)

    axis_path('Krsig', 'r')
    axis_path('Kcsig', 'c')

    # combine: A = X @ Sc^T (over W), core = Sr @ A (over H)
    nodes.append(helper.make_node('Transpose', ['cS'], ['ScT'], perm=[1, 0]))   # (30,3)
    nodes.append(helper.make_node('MatMul', ['input', 'ScT'], ['A']))           # (1,10,30,3)
    nodes.append(helper.make_node('Reshape', ['rS', 'shpSr'], ['Sr4']))         # (1,1,3,30)
    C('shpSr', [1, 1, 3, 30])
    nodes.append(helper.make_node('MatMul', ['Sr4', 'A'], ['core']))            # (1,10,3,3)
    nodes.append(helper.make_node('Pad', ['core', 'padO'], ['output']))
    C('padO', [0, 0, 0, 0, 0, 0, 27, 27])

    graph = helper.make_graph(
        nodes, 'task218',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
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
    wrong, mem, params, points = score_model(OUT, 218)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={mem + params} points={points:.4f}')


if __name__ == '__main__':
    main()
