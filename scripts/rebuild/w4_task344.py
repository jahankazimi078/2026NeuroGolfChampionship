#!/usr/bin/env python3
"""Task 344 minimal rebuild: 3-vs-2 orthogonal adjacency recolor.

Rule (verified 266/266 in numpy across train+test+arc-gen):
A cell of color 3 that is orthogonally (4-connected) adjacent to a cell of
color 2 becomes 8; a cell of color 2 that is orthogonally adjacent to a cell of
color 3 becomes 0. All other cells are unchanged. Input colors are only
{0,2,3,5}; the output adds 8 and clears the touching 2s.

The whole transformation is a single 3x3 Conv whose pre-threshold sign pattern
selects the correct output channel per cell (harness thresholds output > 0):
  ch8 fires iff h3 & (>=1 neighbor is 2):  4*h3 + n2 - 4.5
  ch3 fires iff h3 & (no 2-neighbor):      2*h3 - 4*n2 - 1
  ch2 fires iff h2 & (no 3-neighbor):      2*h2 - 4*n3 - 1
  ch5 fires iff h5:                        2*h5 - 1
  ch0 fires iff h0  OR (h2 & >=1 3-nbr):   4*h0 + 2*h2 + n3 - 4*h3 - 4*h5 - 2.5
  ch1,4,6,7,9 never fire (bias -1, no weight)
(h_k = center tap of input channel k; n_k = orthogonal-neighbor sum of channel k.)

Golf: the dense (10,10,3,3) weight has only 24 nonzeros, stored as a SPARSE
initializer so calculate_params counts only the 24 nonzero values (+10 bias =34).
Single Conv node straight to output -> no intermediate tensors -> 0 memory.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task344.onnx"
TASK = 344


def make_weights():
    plus = np.zeros((3, 3), np.float32)
    plus[0, 1] = plus[2, 1] = plus[1, 0] = plus[1, 2] = 1
    center = np.zeros((3, 3), np.float32)
    center[1, 1] = 1
    W = np.zeros((10, 10, 3, 3), np.float32)
    B = np.full(10, -1.0, np.float32)
    W[8, 3] = 4 * center
    W[8, 2] = plus
    B[8] = -4.5
    W[3, 3] = 2 * center
    W[3, 2] = -4 * plus
    B[3] = -1
    W[2, 2] = 2 * center
    W[2, 3] = -4 * plus
    B[2] = -1
    W[5, 5] = 2 * center
    B[5] = -1
    W[0, 0] = 4 * center
    W[0, 2] = 2 * center
    W[0, 3] = plus - 4 * center
    W[0, 5] = -4 * center
    B[0] = -2.5
    return W, B


def build():
    W, B = make_weights()
    flat = W.flatten()
    idx = np.nonzero(flat)[0].astype(np.int64)
    vals = flat[idx].astype(np.float32)
    sp = helper.make_sparse_tensor(
        numpy_helper.from_array(vals, "W"),
        numpy_helper.from_array(idx, "W_idx"),
        list(W.shape))
    node = helper.make_node(
        "Conv", ["input", "W", "B"], ["output"],
        kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    graph = helper.make_graph(
        [node], "t344_adj_recolor",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        initializer=[numpy_helper.from_array(B.astype(np.float32), "B")],
        sparse_initializer=[sp])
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
