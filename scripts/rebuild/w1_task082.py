"""Rebuild task082 as a single-Conv minimal ONNX model.

Rule (verified 265/265 examples): input is a 6-row grid whose content lives
entirely in row 0 (colored dots spaced >= 3 apart, rest background). Output has
the same shape; even rows repeat row 0, odd rows are the left+right-neighbor
dilation of row 0 (cell x takes the color of a dot at x-1 or x+1, else bg).

Construction: one Conv node, weight (10,10,6,3), pads [5,1,0,1] (top,left,
bottom,right), bias -2. Output row y reads input rows y-5..y, so kernel row
ky = 5-y is the unique tap that sees input row 0 (the only row with colors):
  - ky in {5,3,1} center taps (kx=1) -> even output rows copy row-0 colors;
  - ky in {4,2,0} side taps (kx=0,2) -> odd output rows get the dilation.
The current-row tap (ky=5,kx=1) on channel 0 supplies an in-grid indicator
(input rows 1-5 are pure background inside the grid, all-zero outside), and
bias -2 pushes every out-of-grid cell to <= 0.

Cost: params 1810 (1800 weight + 10 bias), memory 0 (single node: graph output
is free). Beats current model cost 9716.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

OUT_PATH = (str(__import__('pathlib').Path(__file__).resolve().parents[2]) + '/data/processed/rebuild_w1/task082.onnx')
REF_PATH = (str(__import__('pathlib').Path(__file__).resolve().parents[2]) + '/best_solution/runs/53581199/models/task082.onnx')
TASK_ID = 82


def build():
    W = np.zeros((10, 10, 6, 3), dtype=np.float32)  # (Cout, Cin, kH, kW)
    B = np.full(10, -2.0, dtype=np.float32)

    for c in range(1, 10):  # color channels: identity copy / dilation
        W[c, c, 5, 1] = 4.0          # y=0 center tap (also current-row tap; 4-2>0 over dot)
        W[c, c, 3, 1] = 2.0          # y=2 center tap
        W[c, c, 1, 1] = 2.0          # y=4 center tap
        for ky in (0, 2, 4):         # y=5,3,1 side taps (dilation)
            W[c, c, ky, 0] = 2.0
            W[c, c, ky, 2] = 2.0
        W[c, 0, 5, 1] = 2.0          # current-row bg => in-grid indicator (rows 1-5)

    W[0, 0, 5, 1] = 4.0              # bg channel: in-grid indicator (4-2>0)
    for d in range(1, 10):
        W[0, d, 3, 1] = -2.0         # kill bg over a dot at even rows y=2
        W[0, d, 1, 1] = -2.0         # ... and y=4   (y=0 dot: bg tap reads color d -> 0-2<=0)
        for ky in (0, 2, 4):         # kill bg next to a dot at odd rows
            W[0, d, ky, 0] = -2.0
            W[0, d, ky, 2] = -2.0

    node = helper.make_node(
        'Conv', ['input', 'w', 'b'], ['output'],
        kernel_shape=[6, 3], pads=[5, 1, 0, 1], strides=[1, 1], dilations=[1, 1],
    )
    graph = helper.make_graph(
        [node], 'task082',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
        initializer=[
            helper.make_tensor('w', TensorProto.FLOAT, W.shape, W.flatten().tolist()),
            helper.make_tensor('b', TensorProto.FLOAT, B.shape, B.tolist()),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    import os
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    onnx.save(build(), OUT_PATH)
    print('saved', OUT_PATH)

    sys.path.insert(0, (str(__import__('pathlib').Path(__file__).resolve().parents[2]) + '/scripts'))
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT_PATH, TASK_ID)
    print(f'wrong={wrong} mem={mem} params={params} cost={mem + params} points={points}')
    assert wrong == 0, 'model is not exact on all examples'
    ok, agree, total = equivalent(OUT_PATH, REF_PATH, TASK_ID, n=800)
    print(f'equivalent ok={ok} agree={agree}/{total}')


if __name__ == '__main__':
    main()
