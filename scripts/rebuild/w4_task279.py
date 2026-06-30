#!/usr/bin/env python3
"""Task 279 minimal rebuild: recolor closed-loop shapes 1->8.

Rule (verified 266/266 in numpy): background=9, foreground=1. A connected
foreground component is recolored from 1 to 8 iff it ENCLOSES a hole, i.e. it
fully surrounds one or more background cells that cannot escape to the grid
border even via diagonal moves. Concretely:
  - flood the non-foreground region (bg + pad) from the 16x16 border using
    8-connected dilation (square 3x3 MaxPool, masked back onto non-fg each step).
  - holes = bg cells the flood never reaches.
  - seed = fg cells 4-adjacent to a hole; grow that seed across the fg component
    using 4-connected dilation (union of a 3x1 and 1x3 MaxPool, masked to fg).
  - those grown cells output color 8; remaining fg outputs 1; bg outputs 9.
All work is done on a 16x16 crop (max example dim is 16) in uint8/bool, then
padded once to 30x30 (the output tensor is free).

8-connected flood (not 4) and 4-connected grow (not 8) are both required:
8-conn flood lets a hole "escape" through diagonal gaps in the wall; 4-conn grow
prevents two diagonally-touching distinct shapes from merging colors.

Graph (opset 12). Flood: 11 iters (min needed 10). Grow: 4 iters (min needed 3).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task279.onnx"
TASK = 279
N = 16          # crop size (max example dim is 16)
FLOOD = 11      # 8-conn flood iterations (min 10 to be exact on arc-gen)
GROW = 4        # 4-conn grow iterations (loop runs GROW+1=5; min 4 total)


def build():
    border = np.zeros((1, 1, N, N), np.uint8)
    border[0, 0, 0, :] = 1
    border[0, 0, -1, :] = 1
    border[0, 0, :, 0] = 1
    border[0, 0, :, -1] = 1

    init = [
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "s_ch1"),
        numpy_helper.from_array(np.array([2, N, N], np.int64), "e_ch1"),
        numpy_helper.from_array(np.array([9, 0, 0], np.int64), "s_ch9"),
        numpy_helper.from_array(np.array([10, N, N], np.int64), "e_ch9"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes_chw"),
        numpy_helper.from_array(border, "border"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_u"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero_f"),
        numpy_helper.from_array(np.array(9, np.uint8), "c9"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(1, np.uint8), "c1"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N],
                                        np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = []
    # --- slice channels and crop to NxN ---
    nodes.append(helper.make_node("Slice", ["input", "s_ch1", "e_ch1",
                                            "axes_chw"], ["ch1_f"]))
    nodes.append(helper.make_node("Slice", ["input", "s_ch9", "e_ch9",
                                            "axes_chw"], ["ch9_f"]))
    # bool masks (16x16)
    nodes.append(helper.make_node("Greater", ["ch1_f", "zero_f"], ["fg_b"]))
    nodes.append(helper.make_node("LessOrEqual", ["ch1_f", "zero_f"],
                                  ["nonfg_b"]))
    nodes.append(helper.make_node("Greater", ["ch9_f", "zero_f"], ["bg_b"]))

    # --- 8-connected flood of non-fg from border (uint8 MaxPool) ---
    nodes.append(helper.make_node("Where", ["nonfg_b", "border", "zero_u"],
                                  ["fl0"]))
    cur = "fl0"
    for i in range(FLOOD):
        p = f"flp{i}"
        nodes.append(helper.make_node("MaxPool", [cur], [p],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nxt = f"fl{i + 1}"
        nodes.append(helper.make_node("Where", ["nonfg_b", p, "zero_u"],
                                      [nxt]))
        cur = nxt
    reach = cur  # uint8, >0 where reachable non-fg

    # holes = bg AND NOT reached
    nodes.append(helper.make_node("Cast", [reach], ["reach_b"],
                                  to=TensorProto.BOOL))
    nodes.append(helper.make_node("Not", ["reach_b"], ["unreach_b"]))
    nodes.append(helper.make_node("And", ["bg_b", "unreach_b"], ["hole_b"]))
    nodes.append(helper.make_node("Cast", ["hole_b"], ["hole_u"],
                                  to=TensorProto.UINT8))

    # --- 4-connected grow of hole-adjacent fg across fg component ---
    # initial seed: dilate holes (4-conn) AND fg
    cur = "hole_u"
    for i in range(GROW + 1):
        v = f"gv{i}"
        h = f"gh{i}"
        nodes.append(helper.make_node("MaxPool", [cur], [v],
                                      kernel_shape=[3, 1], pads=[1, 0, 1, 0]))
        nodes.append(helper.make_node("MaxPool", [cur], [h],
                                      kernel_shape=[1, 3], pads=[0, 1, 0, 1]))
        cross = f"gx{i}"
        nodes.append(helper.make_node("Max", [v, h], [cross]))
        nxt = f"gseed{i}"
        nodes.append(helper.make_node("Where", ["fg_b", cross, "zero_u"],
                                      [nxt]))
        cur = nxt
    nodes.append(helper.make_node("Cast", [cur], ["grow_b"],
                                  to=TensorProto.BOOL))

    # --- assemble color map M (16x16 uint8) and output ---
    nodes.append(helper.make_node("Where", ["bg_b", "c9", "sent"], ["M0"]))
    nodes.append(helper.make_node("Where", ["fg_b", "c1", "M0"], ["M1"]))
    nodes.append(helper.make_node("Where", ["grow_b", "c8", "M1"], ["M"]))
    nodes.append(helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]))
    nodes.append(helper.make_node("Equal", ["Mp", "rng"], ["output"]))

    graph = helper.make_graph(
        nodes, "t279_closed_loop",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
