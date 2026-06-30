#!/usr/bin/env python3
"""Task 47 minimal rebuild (family=connect). Beat current cost 3024.

Rule (verified 265/265 in numpy on train+test+arc-gen): the input is a 9x9 grid
containing exactly one 8-pixel and one 7-pixel.  The output draws the 8's full
row and column in color 8, the 7's full row and column in color 7, and the two
cross-intersections (8-row x 7-col, and 7-row x 8-col) in color 2.

Priority per cell (disjoint): 2 > 8 > 7 > 0.
  A = (row == r8), B = (col == c8), D = (row == r7), E = (col == c7)
  two   = (A & E) | (D & B)
  eight = (A | B) & ~two
  seven = (D | E) & ~two & ~eight
  M     = 2*two + 8*eight + 7*seven          (single color map, uint8)
Channel c of the output fires iff M == value[c]; the pad region carries a
sentinel (255) so no channel matches there.

Graph (opset 12) keeps every intermediate tiny.  The 8/7 marker planes are
sliced to the 9x9 region, reduced to 1-D row/col masks (9 bytes each), combined
into a 9x9 color map (81 bytes), padded to 30x30 with sentinel 255 (900 bytes),
and the final free output is Equal(Mpad, rng).
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task047.onnx"
TASK = 47


def build():
    # rng[c] = the color value that channel c should match.
    # color 0,2,7,8 -> their value; unused channels -> 100 (never matched).
    rng = np.array([0, 100, 2, 100, 100, 100, 100, 7, 8, 100],
                   np.uint8).reshape(1, 10, 1, 1)

    init = [
        # Slice channel 7..9 (steps default 1) over the 9x9 top-left region.
        numpy_helper.from_array(np.array([7, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([9, 9, 9], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        # scalar color weights
        numpy_helper.from_array(np.array(2, np.uint8), "two_c"),
        numpy_helper.from_array(np.array(8, np.uint8), "eight_c"),
        numpy_helper.from_array(np.array(7, np.uint8), "seven_c"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_c"),
        # pad 9x9 uint8 map -> 30x30 with sentinel 255 (only H,W padded)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "pads"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(rng, "rng"),
    ]

    nodes = [
        # m87 = input[:, 7:9, 0:9, 0:9]  -> (1,2,9,9) f32  (162*4 = 648 B)
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["m87"]),
        # row mask: ReduceMax over W (axis 3) -> (1,2,9,1) f32 = 72 B
        helper.make_node("ReduceMax", ["m87"], ["rowf"], axes=[3],
                         keepdims=1),
        # col mask: ReduceMax over H (axis 2) -> (1,2,1,9) f32 = 72 B
        helper.make_node("ReduceMax", ["m87"], ["colf"], axes=[2],
                         keepdims=1),
        helper.make_node("Cast", ["rowf"], ["rowm"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["colf"], ["colm"], to=TensorProto.BOOL),
        # split channel: ch0 = color7, ch1 = color8
        # rowm[:,0]=r7 rowm[:,1]=r8 ; colm[:,0]=c7 colm[:,1]=c8
        helper.make_node("Slice", ["rowm", "i0", "i1", "ax1"], ["r7"]),
        helper.make_node("Slice", ["rowm", "i1", "i2", "ax1"], ["r8"]),
        helper.make_node("Slice", ["colm", "i0", "i1", "ax1"], ["c7"]),
        helper.make_node("Slice", ["colm", "i1", "i2", "ax1"], ["c8"]),
        # eight_all = r8 | c8, seven_all = r7 | c7  (broadcast to (1,1,9,9) bool 81B)
        helper.make_node("Or", ["r8", "c8"], ["eight_all"]),
        helper.make_node("Or", ["r7", "c7"], ["seven_all"]),
        # 8 and 7 never share a row or column, so the ONLY cells where an 8-line
        # and a 7-line overlap are the two cross points -> color 2.
        helper.make_node("And", ["eight_all", "seven_all"], ["two"]),
        # eight = eight_all & ~two  -> Where(two, false, eight_all)
        # build M via nested Where on uint8 (1,1,9,9)
        # base = seven? 7 : 0
        helper.make_node("Where", ["seven_all", "seven_c", "zero_c"], ["mA"]),
        # then eight overrides: Where(eight_all, 8, mA)
        helper.make_node("Where", ["eight_all", "eight_c", "mA"], ["mB"]),
        # then two overrides: Where(two, 2, mB)
        helper.make_node("Where", ["two", "two_c", "mB"], ["M"]),
        # pad 9x9 uint8 map -> 30x30 with sentinel 255 (no channel matches)
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        # free output: Equal(Mp, rng) -> (1,10,30,30) bool
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]

    # channel-axis slice indices
    init += [
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
    ]

    graph = helper.make_graph(
        nodes, "t047_connect",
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
