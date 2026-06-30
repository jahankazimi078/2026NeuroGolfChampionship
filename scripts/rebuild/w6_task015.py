#!/usr/bin/env python3
"""Task 015 minimal rebuild: neighbor decoration of marker cells.

Rule (verified 265/265 in numpy on train+test+arc-gen):
  Output = input grid, plus decorations painted only on EMPTY cells:
    - every color-1 cell paints its 4 ORTHOGONAL empty neighbors with 7,
    - every color-2 cell paints its 4 DIAGONAL  empty neighbors with 4.
  All other colors are preserved unchanged; cells outside the grid stay empty.

Single-Conv graph (opset 12). The harness applies (output > 0.0), so each output
channel is just a linear function of the one-hot input thresholded at 0 -> one
3x3 Conv (weight 10x10x3x3, bias 10) IS the output. NO intermediate tensors
(input and output tensors are free) => cost == params only.

Per output channel k, with ch0 = "empty real cell" indicator (1 iff input color 0;
0 for colored cells AND padding), diag2 = count of color-2 diagonal neighbors,
orth1 = count of color-1 orthogonal neighbors:
  k=0 (bg):   5*ch0 - 5*diag2 - 5*orth1 - 4   > 0  iff empty & no paint
  k=4:        diag2 + 5*ch0 - 5               > 0  iff empty & a diagonal 2
  k=7:        orth1 + 5*ch0 - 5               > 0  iff empty & an orthogonal 1
  else k:     1*input_k(center) - 0.5         > 0  iff cell has color k (preserve)
ch0 is exactly 1 only for empty in-grid cells, so the +5*ch0 term realises the
"paint only on empty" AND without any extra node.

params = nonzero conv weights/bias element COUNT is irrelevant to scoring? No:
params = total element count of initializers = weight(900) + bias(10) = 910...
but they are stored as a single Conv weight initializer of shape (10,10,3,3)=900
plus bias (10) => 910 params, 0 intermediate memory => cost 910? We instead keep
the weight dense (it must be a full tensor) => params dominated by 900. Still far
below the 900-byte+params baseline once memory (the old 900) is removed... see
verify() for the measured cost.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task015.onnx"
TASK = 15

DIAG = [(0, 0), (0, 2), (2, 0), (2, 2)]
ORTH = [(0, 1), (1, 0), (1, 2), (2, 1)]
CENTER = (1, 1)


def make_weights():
    W = np.zeros((10, 10, 3, 3), np.float32)
    B = np.zeros((10,), np.float32)
    for c in range(10):
        if c == 0:
            W[0, 0, CENTER[0], CENTER[1]] = 5
            for r, cc in DIAG:
                W[0, 2, r, cc] += -5
            for r, cc in ORTH:
                W[0, 1, r, cc] += -5
            B[0] = -4
        elif c == 4:
            for r, cc in DIAG:
                W[4, 2, r, cc] += 1
            W[4, 0, CENTER[0], CENTER[1]] = 5
            B[4] = -5
        elif c == 7:
            for r, cc in ORTH:
                W[7, 1, r, cc] += 1
            W[7, 0, CENTER[0], CENTER[1]] = 5
            B[7] = -5
        else:
            W[c, c, CENTER[0], CENTER[1]] = 1
            B[c] = -0.5
    return W, B


def build():
    W, B = make_weights()
    init = [
        numpy_helper.from_array(W, "w"),
        numpy_helper.from_array(B, "b"),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["input", "w", "b"], ["output"],
            kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "t015_neighbor_decorate",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
