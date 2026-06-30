#!/usr/bin/env python3
"""Task 338 minimal rebuild: fill enclosed interior of closed shapes with color 3.

Rule (verified 267/267 in numpy): input grids contain axis-aligned closed shapes
drawn in color 2 over a color-0 background. Every background (color-0) cell that
is ENCLOSED by a shape (cannot reach the grid border through non-wall cells)
becomes color 3 in the output; every other in-grid cell stays color 0. This is a
flood fill of the "outside" region, seeded from the 30x30 border and propagated
through all non-wall cells (color 2 = wall), 8-connected (3x3 MaxPool dilation +
wall reset each step). Because the shapes are solid axis-aligned borders,
8-connected flood == 4-connected flood here (verified 267/267).

Min steps for correctness over all examples (largest 25x25) is 14; we use 14.

Cost optimization vs the previous model (cost 43200+1816): keep every flooded
intermediate as uint8 (1 byte; MaxPool + Where both support uint8 in opset 17)
and minimise the number of fp32 tensors. Each step is
  reach_k     = Where(wall_b, 0u8, pool_{k-1})       reset walls to outside=0
  pool_k      = MaxPool3x3(reach_k)                  8-conn dilate
Outside = reach_14; interior = in_grid AND NOT wall AND NOT outside.
Output one-hot: channel 0 = in_grid AND NOT interior, channel 3 = interior.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task338.onnx"
TASK = 338
STEPS = 14
U8 = TensorProto.UINT8
B = TensorProto.BOOL


def build():
    edge = np.zeros((1, 1, 30, 30), np.uint8)
    edge[0, 0, 0, :] = 1
    edge[0, 0, -1, :] = 1
    edge[0, 0, :, 0] = 1
    edge[0, 0, :, -1] = 1

    init = [
        numpy_helper.from_array(np.array([1], np.int64), "axch"),
        numpy_helper.from_array(np.array([1], np.int64), "rdax"),
        numpy_helper.from_array(np.array([2], np.int64), "ch_s"),
        numpy_helper.from_array(np.array([3], np.int64), "ch_e"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zf"),
        numpy_helper.from_array(edge, "edge_u8"),
        numpy_helper.from_array(np.array(1, np.uint8), "one_u8"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_u8"),
        numpy_helper.from_array(np.array(3, np.uint8), "three_u8"),
        numpy_helper.from_array(np.array(255, np.uint8), "c255_u8"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # in_grid_b: bool (1,1,30,30), True where the cell is a real grid cell
        helper.make_node("ReduceSum", ["input", "rdax"], ["in_grid_f"],
                         keepdims=1),
        helper.make_node("Greater", ["in_grid_f", "zf"], ["in_grid_b"]),
        # wall_b: bool, True where color 2
        helper.make_node("Slice", ["input", "ch_s", "ch_e", "axch"],
                         ["wall_f"]),
        helper.make_node("Greater", ["wall_f", "zf"], ["wall_b"]),
        # seed: border cells that are in-grid (else 1 so non-grid border doesn't
        # matter), then knock out walls -> reach_0 = outside seed (uint8)
        helper.make_node("Where", ["in_grid_b", "edge_u8", "one_u8"],
                         ["seed_u8"]),
        helper.make_node("Where", ["wall_b", "zero_u8", "seed_u8"], ["reach_0"]),
    ]
    prev = "reach_0"
    for k in range(STEPS):
        pool = f"pool_{k}"
        nxt = f"reach_{k + 1}"
        nodes.append(helper.make_node(
            "MaxPool", [prev], [pool],
            kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        nodes.append(helper.make_node(
            "Where", ["wall_b", "zero_u8", pool], [nxt]))
        prev = nxt

    nodes += [
        # outside (bool); interior = in_grid AND NOT wall AND NOT outside
        helper.make_node("Cast", [prev], ["reached_b"], to=B),
        helper.make_node("Or", ["reached_b", "wall_b"], ["out_or_wall"]),
        helper.make_node("Not", ["out_or_wall"], ["not_or"]),
        helper.make_node("And", ["not_or", "in_grid_b"], ["holes_b"]),
        # color-index map M: 3 = interior, 0 = other in-grid, 255 = padding
        helper.make_node("Where", ["in_grid_b", "zero_u8", "c255_u8"],
                         ["base_u8"]),
        helper.make_node("Where", ["holes_b", "three_u8", "base_u8"], ["M"]),
        # output one-hot: channel c fires iff M == c (255 matches nothing)
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t338_floodfill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", B, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={points if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
