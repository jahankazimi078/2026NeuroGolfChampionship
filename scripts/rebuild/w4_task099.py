#!/usr/bin/env python3
"""Task 099 minimal rebuild: leaky-box fill, single Conv.

Rule (verified 265/265 in numpy across train+test+arc-gen): the input contains
1..2 boxes, each a 5-wide rectangular frame of color 1 (heights 3/4/5) with a
single gap in the centre of its top border and one interior "seed" pixel of a
color in 2..9 (always at the centre column). In the output the seed color floods
the box interior, fills the gap cell, and fills the single row directly above the
top border across the full box width; walls (1) and untouched background (0) stay.

Equivalently every output cell is a per-pixel one-vs-rest linear classifier over a
fixed local window of the one-hot input: a fill cell takes the seed color, all
other cells keep the input color. The fill geometry only ever references the seed
at row-offsets [-1..+3] and column-offsets [-2..+2] relative to an output cell, so
a single Conv with a 5x5 kernel (asymmetric pad: top 1, bottom 3, left/right 2)
has exactly the receptive field required. Integer weights were found by a
one-vs-rest perceptron with margin 1 so that, after the harness threshold
output>0.0, exactly one channel is positive inside the grid and every channel is
<=0 in the 30x30 pad region (bias is strongly negative there).

Graph (opset 12): a single Conv  input(1,10,30,30) -> output(1,10,30,30).
Cost = params only (no intermediates): 10*10*5*5 + 10 = 2510, beating the prior
single 7x5 Conv (10*10*7*5 + 10 = 3510).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task099.onnx"
TASK = 99


def build():
    W = np.load("/tmp/Wconv.npy").astype(np.float32)  # (10,10,5,5)
    B = np.load("/tmp/Bconv.npy").astype(np.float32)  # (10,)
    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "B"),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["input", "W", "B"], ["output"],
            kernel_shape=[5, 5],
            pads=[1, 2, 3, 2],  # top, left, bottom, right
        ),
    ]
    graph = helper.make_graph(
        nodes, "t099_leakybox_fill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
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
