#!/usr/bin/env python3
"""Task 187 minimal rebuild: flood-fill enclosed regions.

Rule (verified 266/266 in numpy): the grid contains a single non-zero "line"
color C drawn as walls. Background (0) cells reachable from the frame border
through free (non-line) cells are "outside" -> recolored 3; background cells
that cannot reach the border (enclosed) -> recolored 2; line cells keep color
C; padding stays empty.

Reachability is a geodesic dilation from the 30x30 frame border, constrained to
free cells. 8-connectivity (MaxPool 3x3) equals 4-connectivity on every example
(walls are thick/connected -> no diagonal leak; verified identical on all 266),
and 23 dilation steps reach the deepest free cell. Loop tensors are uint8.

Label map per cell:  M = cval + 2*interior + outside   (uint8)
  line cell  -> cval = C            (interior=outside=0)
  outside bg -> 0 + 2 + 1 = 3
  enclosed bg-> 0 + 2 + 0 = 2
  padding    -> 0                   (interior=outside=0, cval=0)
output channel c fires iff M == rng[c], with rng = [100,1,2,...,9]; channel 0's
sentinel 100 is a value M never takes, so padding (M=0) fires no channel.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task187.onnx"
TASK = 187
N_ITER = 23  # max geodesic distance from frame border to deepest free cell


def build():
    border = np.zeros((1, 1, 30, 30), np.uint8)
    border[0, 0, 0, :] = 1
    border[0, 0, -1, :] = 1
    border[0, 0, :, 0] = 1
    border[0, 0, :, -1] = 1

    # Conv weights (out_ch, in_ch=10, 1, 1).
    w_cval = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    w_line = np.array([[0] + [1] * 9], np.float32).reshape(1, 10, 1, 1)
    w_c0 = np.array([[1] + [0] * 9], np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(w_cval, "w_cval"),
        numpy_helper.from_array(w_line, "w_line"),
        numpy_helper.from_array(w_c0, "w_c0"),
        numpy_helper.from_array(np.array(1, np.uint8), "oneu"),
        numpy_helper.from_array(np.array(2, np.uint8), "two"),
        numpy_helper.from_array(border, "border"),
        numpy_helper.from_array(
            np.array([100, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                     np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # Per-cell color, line indicator, interior-bg (color-0) maps.
        helper.make_node("Conv", ["input", "w_cval"], ["cval_f"]),
        helper.make_node("Conv", ["input", "w_line"], ["line_f"]),
        helper.make_node("Conv", ["input", "w_c0"], ["c0_f"]),
        helper.make_node("Cast", ["cval_f"], ["cval_u"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["line_f"], ["line_u"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["c0_f"], ["c0_u"], to=TensorProto.UINT8),
        # free = non-line (includes padding & interior bg).
        helper.make_node("Sub", ["oneu", "line_u"], ["fc"]),
        # border seed.
        helper.make_node("Mul", ["border", "fc"], ["R0"]),
    ]

    # Geodesic dilation loop (8-conn MaxPool, clamp to free cells).
    prev = "R0"
    for i in range(N_ITER):
        d = f"d{i}"
        r = f"R{i + 1}"
        nodes.append(helper.make_node("MaxPool", [prev], [d],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Min", [d, "fc"], [r]))
        prev = r
    R = prev

    nodes += [
        # outside = R AND interior; M = cval + 2*interior + outside.
        helper.make_node("Min", [R, "c0_u"], ["outside"]),
        helper.make_node("Mul", ["c0_u", "two"], ["p1"]),
        helper.make_node("Add", ["p1", "outside"], ["p2"]),
        helper.make_node("Add", ["p2", "cval_u"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t187_floodfill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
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
