#!/usr/bin/env python
"""Task 108 minimal ONNX rebuild.

Rule (verified on all 266 examples): input 10x10, output 20x20.
Every nonzero input cell sits at odd (r,c) (verified), so
output = kron(input[1::2,1::2], ones(4,4)) including background -- each
odd-grid cell expands to a 4x4 block; this also makes channel 0 correct
automatically (pure spatial resampling, like the reference GridSample).

Construction (2 nodes, cost 1452 = 1440 mem + 12 params):
  1. Resize 30x30 -> 6x6 (nearest/floor, tf_crop_and_resize):
       x1(j) = roi_s*29 + j*(roi_e-roi_s)*29/5 = 2j + 1.5 -> floor = 2j+1
     picks rows/cols {1,3,5,7,9,11}; row/col 11 is an all-zero guard for any
     <=10-wide grid.  t = (1,10,6,6) fp32 = 1440 B (the only intermediate).
  2. Resize 6x6 -> 30x30 (nearest/floor, tf_crop_and_resize):
       x2(R) = 0.1 + 0.25*R -> floor(R/4) for R<=19; R>=20 gives x2 > 5
     which is outside [0,5] -> extrapolation_value 0.  Final node = free.
  Margins (0.1..0.5) dwarf fp32 rounding error in the roi coefficients.

Beats current best (single GridSample, 1800 params): 1452 < 1800.
Known OOD divergence vs reference: on grids wider than 10 columns (never in
data) the reference paints rows/cols >=20 with the sample of cell (0,10);
this model outputs zeros there. Identical on all <=10x10 inputs.
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w1/task108.onnx'
TASK = 108


def build():
    s1 = 1.5 / 29.0
    e1 = s1 + 10.0 / 29.0   # slope (e1-s1)*29/5 = 2
    s2 = 0.02               # intercept s2*5 = 0.1
    e2 = 1.47               # slope (e2-s2)*5/29 = 0.25
    init = [
        numpy_helper.from_array(np.array([s1, s1, e1, e1], np.float32), 'roi1'),
        numpy_helper.from_array(np.array([6, 6], np.int64), 'sz1'),
        numpy_helper.from_array(np.array([s2, s2, e2, e2], np.float32), 'roi2'),
        numpy_helper.from_array(np.array([30, 30], np.int64), 'sz2'),
    ]
    kw = dict(mode='nearest', nearest_mode='floor',
              coordinate_transformation_mode='tf_crop_and_resize',
              extrapolation_value=0.0, axes=[2, 3])
    nodes = [
        helper.make_node('Resize', ['input', 'roi1', '', 'sz1'], ['t'], **kw),
        helper.make_node('Resize', ['t', 'roi2', '', 'sz2'], ['output'], **kw),
    ]
    graph = helper.make_graph(
        nodes, 'g108',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
        initializer=init,
        value_info=[helper.make_tensor_value_info('t', TensorProto.FLOAT, [1, 10, 6, 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(build(), OUT)
    print('saved', OUT)

    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}')
    assert wrong == 0, 'model not exact!'

    ref = f'{ROOT}/best_solution/runs/53581199/models/task108.onnx'
    ok, agree, total = equivalent(OUT, ref, TASK, n=800)
    print(f'equiv vs current ok={ok} agree={agree}/{total} '
          '(known: divergence only on >10-wide OOD grids, outside band only)')


if __name__ == '__main__':
    main()
