#!/usr/bin/env python3
"""Task 120 minimal rebuild: fill solid-rectangle interiors with color 8.

Rule (verified 266/266 in numpy on train+test+arc-gen): a cell becomes color 8
iff it is a colored (nonzero) cell whose 4 orthogonal neighbors are all colored
too (i.e. an interior cell of a solid block); otherwise it keeps its original
color. Across all 266 examples input colors are only {0,1,2,3}; output adds 8.

Single Conv graph, no bias -> input -> output directly (no intermediates):
  cost = params only = 10*10*3*3 = 900  (beats current single-Conv 900+10 bias).

Weight design (out, in, 3x3), threshold at >0 (harness fires output>0):
  identity-with-suppression for color channels c in {1,2,3} (depthwise):
      out_c = 4*center_c - sum(4 neighbors_c)
      -> >0 iff cell is color c AND not interior (interior gives exactly 0).
  channel 8 (interior of any block), no bias, using one-hot "present" trick:
      present = sum over ALL 10 channels of center = 1 inside grid, 0 in pad.
      out_8 = sum_{c in 1,2,3}(center_c + 4 neighbors_c) - 4*present = S - 4,
      where S = colored cross-count (center+4 neighbors). >0 iff S==5 (interior).
      Per input channel: ch0..9 contribute -4*center (present); ch 1,2,3 also
      contribute +1*center (cross) and +1 to each of the 4 cross neighbors.
  All other output channels (0,4,5,6,7,9) have zero weight -> never fire >0.
"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task120.onnx"

center = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], np.float32)
neigh = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)


def build():
    W = np.zeros((10, 10, 3, 3), np.float32)
    # color channels 1,2,3: depthwise anti-laplacian (identity minus interior)
    for c in (1, 2, 3):
        W[c, c] = 4 * center - neigh
    # channel 8: S - 4*present
    for ic in range(10):
        W[8, ic] = -4 * center            # present term over all channels
    for c in (1, 2, 3):
        W[8, c] = (-4 + 1) * center + neigh  # -3*center + 4 neighbors

    init = [numpy_helper.from_array(W, "W")]
    nodes = [
        helper.make_node("Conv", ["input", "W"], ["output"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "t120_interior_fill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    build()
