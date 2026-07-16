#!/usr/bin/env python3
"""Prototype task349 size-packed rectangle-halo circuit.

Replace the five parallel exact-width detector planes with one top-left plane
whose value is the rectangle area (4,16,36,64,100).  A nested threshold kernel
then expands that marker into the same 2w-by-2w halo.  The builder is isolated
and never stages or submits.
"""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "best_solution/runs/54662682/models/task349.onnx"
OUTPUT = ROOT / "data/processed/swarm_semantic_assets_20260713/task349_packed_size.onnx"


def replace_initializer(graph, name: str, value: np.ndarray) -> None:
    for index, initializer in enumerate(graph.initializer):
        if initializer.name == name:
            del graph.initializer[index]
            break
    graph.initializer.append(numpy_helper.from_array(value, name=name))


def main() -> int:
    model = onnx.load(SOURCE)
    graph = model.graph
    qconvs = [node for node in graph.node if node.op_type == "QLinearConv"]
    if len(qconvs) != 2:
        raise RuntimeError(f"expected two QLinearConv nodes, found {len(qconvs)}")
    detector, painter = qconvs

    # First encode each horizontal run length at its left edge.  A second
    # vertical pass leaves one top-left response equal to w*w.
    detect_weight = np.ones((1, 1, 1, 11), dtype=np.int8)
    detect_weight[:, :, :, 0] = -100
    replace_initializer(graph, "h_kernel_combined_i8", detect_weight)
    replace_initializer(graph, "h_bias_combined_i32", np.array([0], dtype=np.int32))
    del detector.attribute[:]
    detector.attribute.extend(
        [
            helper.make_attribute("kernel_shape", [1, 11]),
            helper.make_attribute("pads", [0, 1, 0, 9]),
            helper.make_attribute("strides", [1, 1]),
        ]
    )
    detector.output[0] = "packed_width_u8"
    vertical_weight = np.ones((1, 1, 11, 1), dtype=np.int8)
    vertical_weight[:, :, 0, :] = -100
    replace_initializer(graph, "packed_vertical_i8", vertical_weight)
    vertical = helper.make_node(
        "QLinearConv",
        [
            "packed_width_u8",
            "q349_scale",
            "q349_x_zero_u8",
            "packed_vertical_i8",
            "q349_scale",
            "q349_w_zero_i8",
            "q349_scale",
            "q349_x_zero_u8",
            "h_bias_combined_i32",
        ],
        ["h_pos_u8"],
        kernel_shape=[11, 1],
        pads=[1, 0, 9, 0],
        strides=[1, 1],
        name="packed_top_left_area",
    )
    detector_index = list(graph.node).index(detector)
    graph.node.insert(detector_index + 1, vertical)

    # With bias -96, area thresholds 4/16/36/64/100 are separated by integer
    # weights 25/7/3/2/1.  Supports are nested 4/8/12/16/20 squares.
    thresholds = [(20, 1), (16, 2), (12, 3), (8, 7), (4, 25)]
    paint_weight = np.zeros((1, 1, 20, 20), dtype=np.int8)
    for size, weight in thresholds:
        start = (20 - size) // 2
        paint_weight[:, :, start : start + size, start : start + size] = weight
    replace_initializer(graph, "halo_weight_i8", paint_weight)
    replace_initializer(graph, "packed_halo_bias_i32", np.array([-96], dtype=np.int32))
    # Add the optional bias input to the second QLinearConv.
    if len(painter.input) == 8:
        painter.input.append("packed_halo_bias_i32")
    else:
        painter.input[-1] = "packed_halo_bias_i32"
    del painter.attribute[:]
    painter.attribute.extend(
        [
            helper.make_attribute("kernel_shape", [20, 20]),
            helper.make_attribute("pads", [14, 14, 5, 5]),
            helper.make_attribute("strides", [1, 1]),
        ]
    )

    # Drop stale inferred shapes and infer the packed single-channel plane.
    del graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
