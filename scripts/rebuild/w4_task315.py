#!/usr/bin/env python3
"""Task 315 minimal rebuild: fractal self-tiling gated by color 2.

Rule (verified 266/266 in numpy): input is 3x3, colors in {0,1,2}; output is
9x9.  Block (r,c) of the 9x9 (3x3 sub-block) equals a copy of the whole 3x3
input iff input[r,c]==2, otherwise it is all zeros.  Equivalently the output
color grid is the Kronecker product Kron(B, X) where B=(input==2) (3x3 0/1) and
X=input (3x3): out[3r+ri, 3c+ci] = (input[r,c]==2) * input[ri,ci].

Graph (opset 12).  Compute the 3x3 color grid g from the one-hot input
(slice top-left 3x3, weight channels by [0..9], ReduceSum over channel), then
B=(g==2), broadcast-multiply against g to form the 9x9 Kron grid, pad to 30x30
with sentinel 99, and Equal against the channel range [0..9] to emit the
one-hot output (bool output tensor is FREE).  Pad region holds 99 -> matches no
channel -> all-false outside the 9x9 grid.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task315.onnx"
TASK = 315


def build():
    init = [
        # 1x1 conv weight: weight channel c by c -> color index grid
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "cw"),
        numpy_helper.from_array(np.array(2, np.uint8), "two"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(np.array([3, 1, 3, 1], np.int64), "shpB"),
        numpy_helper.from_array(np.array([1, 3, 1, 3], np.int64), "shpX"),
        numpy_helper.from_array(np.array([1, 1, 9, 9], np.int64), "shp9"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "pads"),
        numpy_helper.from_array(np.array(99, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        # Slice indices for top-left 3x3 over H,W (axes 2,3)
        numpy_helper.from_array(np.array([0, 0], np.int64), "sl_start"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "sl_end"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "sl_axes"),
    ]
    nodes = [
        # top-left 3x3 of the one-hot input -> (1,10,3,3)
        helper.make_node("Slice",
                         ["input", "sl_start", "sl_end", "sl_axes"], ["sub"]),
        # color index grid via 1x1 conv (weight channel c by c) -> (1,1,3,3)
        helper.make_node("Conv", ["sub", "cw"], ["gf"]),
        helper.make_node("Cast", ["gf"], ["g"], to=TensorProto.UINT8),
        # B = (g == 2) bool, reshaped (3,1,3,1)
        helper.make_node("Equal", ["g", "two"], ["Bb"]),
        helper.make_node("Reshape", ["Bb", "shpB"], ["Br"]),
        # X = g reshaped (1,3,1,3)
        helper.make_node("Reshape", ["g", "shpX"], ["Xr"]),
        # Kron via Where: keep X where B, else 0 -> (3,3,3,3) uint8
        helper.make_node("Where", ["Br", "Xr", "zero"], ["K"]),
        helper.make_node("Reshape", ["K", "shp9"], ["M"]),
        # pad 9x9 color grid to 30x30 with sentinel 99 (uint8)
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        # one-hot output: Equal vs channel range (bool output, FREE)
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t315_fractal2",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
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
