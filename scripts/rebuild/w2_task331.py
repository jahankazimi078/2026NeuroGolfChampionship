#!/usr/bin/env python3
"""Task 331 minimal rebuild: plus-glyph stamp (cost 909, beats 910).

Rule (verified 265/265 in numpy): inputs are 10x10 grids of {0,1}; at every 1
("marker") stamp a plus glyph -- center stays 1, the cell above becomes 2, below
8, left 7, right 6 -- clipped at the grid boundary. Glyphs never collide, so the
output equals a single 3x3 convolution of the one-hot input.

Graph (opset 12, ir_version 8) -- a SINGLE Conv, input -> output (output tensor is
FREE, so zero intermediate memory):
  output = Conv(input, W(10,10,3,3), B(9,)), pads=1, kernel 3x3

W taps (only input channels 0=background, 1=marker are ever nonzero):
  ch1 center  : W[1,1,1,1]=1                      fires at every marker
  ch2 (up)    : W[2,1,2,1]=2, W[2,0,1,1]=1, B[2]=-2.5   marker below + this cell in-grid
  ch8 (down)  : W[8,1,0,1]=2, W[8,0,1,1]=1, B[8]=-2.5   marker above + in-grid
  ch7 (left)  : W[7,1,1,2]=2, W[7,0,1,1]=1, B[7]=-2.5   marker right + in-grid
  ch6 (right) : W[6,1,1,0]=2, W[6,0,1,1]=1, B[6]=-2.5   marker left  + in-grid
  ch0 (bg)    : W[0,0,1,1]=1 minus the four arm sources -> 1 at in-grid background
                cells not covered by a glyph; 0 in the pad region (input ch0=0 there).

Boundary clip: an arm channel needs the threshold bias -2.5 so that an edge marker
whose arm would fall OUTSIDE the 10x10 grid (where all input channels are 0, x0=0)
does not fire (2 - 2.5 < 0), while an in-grid arm cell (x0=1) fires (2 + 1 - 2.5 > 0).
The bias is the only value present outside the grid, so it is unavoidable.

Param-golf: a Conv bias of length k applies to the first k OUTPUT channels (the rest
get 0). The channels needing a bias are the arm colors {2,6,7,8}; the highest is 8,
so a length-9 bias (indices 0..8) suffices -- color channel 9 is never used. That
trims one param vs the full length-10 bias: params = 900 (W) + 9 (B) = 909 < 910.
The 900-element dense weight is irreducible: input channel 1 must route to six output
channels {0,1,2,6,7,8}, which forces a dense (group=1) Conv, and any graph producing
a 30x30 value map as a non-output tensor costs >= 900 bytes of intermediate memory.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task331.onnx"
TASK = 331


def build():
    W = np.zeros((10, 10, 3, 3), np.float32)
    # center marker -> color 1
    W[1, 1, 1, 1] = 1.0
    # arm channels: 2*marker(source) + 1*in-grid-bg(this cell), thresholded by B=-2.5
    def arm(oc, i, j):
        W[oc, 1, i, j] = 2.0   # marker source tap
        W[oc, 0, 1, 1] = 1.0   # this cell is in-grid background
    arm(2, 2, 1)  # up cell    -> 2 (marker below)
    arm(8, 0, 1)  # down cell  -> 8 (marker above)
    arm(7, 1, 2)  # left cell  -> 7 (marker to the right)
    arm(6, 1, 0)  # right cell -> 6 (marker to the left)
    # background: fire at in-grid bg, suppress the four arm cells
    W[0, 0, 1, 1] = 1.0
    W[0, 1, 2, 1] = -1.0
    W[0, 1, 0, 1] = -1.0
    W[0, 1, 1, 2] = -1.0
    W[0, 1, 1, 0] = -1.0

    # bias of length 9 (indices 0..8); -2.5 only on arm channels 2,6,7,8
    B = np.zeros(9, np.float32)
    B[2] = B[6] = B[7] = B[8] = -2.5

    nodes = [
        helper.make_node("Conv", ["input", "W", "B"], ["output"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    init = [
        helper.make_tensor("W", TensorProto.FLOAT, [10, 10, 3, 3],
                           W.flatten().tolist()),
        helper.make_tensor("B", TensorProto.FLOAT, [9], B.tolist()),
    ]
    graph = helper.make_graph(
        nodes, "t331_plusglyph",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
