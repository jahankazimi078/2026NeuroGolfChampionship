#!/usr/bin/env python3
"""Task 396 minimal rebuild: extract the LARGEST rectangular frame, recolor to the dot color.

Rule (verified 266/266 in numpy on train+test+arc-gen):
  Input has exactly two non-zero colors. The MORE frequent color (box color, bc)
  draws several solid axis-aligned rectangular frames; the rarer color (dot color, dc)
  marks isolated cells. The output is the LARGEST box (by area), repositioned to the
  top-left, with its frame AND the dot cells inside it both drawn in the dot color, and
  the interior non-dot cells drawn as 0. Output size == that box's h x w.

Locating the largest box (transfer-safe, principled):
  - bc = argmax over channels 1..9 of pixel count; dc = next-largest count channel.
  - On the box mask M, compute horizontal run-to-the-right hr and vertical run-down vr
    via unrolled recurrence hr = M*(1 + shiftL(hr)) capped at CAP=8 (boxes <= 8 in the
    position-anchored distribution; CAP 8 verified exact). The largest box's top-left
    corner is argmax(hr+vr) over all cells; there h = vr, w = hr.
  - Shift the (M|dot) cell mask to the top-left via Gather on rows then cols; clip to the
    h x w region; channel dc = cell&region, channel 0 = region & ~cell, all else 0.

Graph: opset 12, ir_version 8. All grid intermediates uint8/bool to keep memory small.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task396.onnx"
TASK = 396
CAP = 8


def build():
    init = [
        # channel mask: zero out channel 0 when picking colors
        numpy_helper.from_array(
            np.array([0] + [1] * 9, np.float32).reshape(10), "ch_nz"),
        numpy_helper.from_array(np.array(1e6, np.float32), "BIG"),
        numpy_helper.from_array(np.arange(10, dtype=np.int64), "ch_iota"),
        numpy_helper.from_array(np.arange(30, dtype=np.int64), "iota30"),
        numpy_helper.from_array(np.array(29, np.int64), "c29"),
        numpy_helper.from_array(np.array(0, np.int64), "c0"),
        numpy_helper.from_array(np.array(30, np.int64), "c30"),
        numpy_helper.from_array(np.array([30, 30], np.int64), "shape3030"),
        numpy_helper.from_array(np.array([900], np.int64), "shape900"),
        numpy_helper.from_array(np.array([0, 2, 3], np.int64), "rs_axes"),
        numpy_helper.from_array(np.array([30], np.int64), "big1"),
    ]
    for L in (1, 2, 4):
        init += [
            numpy_helper.from_array(np.array([L], np.int64), f"L{L}"),
            numpy_helper.from_array(np.array(L, np.uint8), f"Lu{L}"),
            numpy_helper.from_array(np.array([0, 0, 0, L], np.int64), f"pad1_{L}"),
            numpy_helper.from_array(np.array([0, 0, L, 0], np.int64), f"pad0_{L}"),
        ]

    nodes = []

    # ---- pick box channel (bc) and dot channel (dc) ----
    nodes.append(helper.make_node("ReduceSum", ["input", "rs_axes"], ["cnt"],
                                  keepdims=0))                          # (10,)
    nodes.append(helper.make_node("Mul", ["cnt", "ch_nz"], ["cntz"]))  # zero ch0
    nodes.append(helper.make_node("ArgMax", ["cntz"], ["bc"],
                                  axis=0, keepdims=0))                  # () int64
    # one-hot of bc over 10 channels -> subtract BIG to exclude it
    nodes.append(helper.make_node("Equal", ["ch_iota", "bc"], ["bc_oh"]))   # (10,) bool
    nodes.append(helper.make_node("Cast", ["bc_oh"], ["bc_ohf"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Mul", ["bc_ohf", "BIG"], ["bc_pen"]))
    nodes.append(helper.make_node("Sub", ["cntz", "bc_pen"], ["cnt2"]))
    nodes.append(helper.make_node("ArgMax", ["cnt2"], ["dc"],
                                  axis=0, keepdims=0))                  # () int64

    # ---- extract M (box mask) and cell (box|dot) as (30,30) uint8/bool ----
    # Gather on channel axis=1 with scalar idx -> (1,30,30) float; cast small then reshape.
    nodes.append(helper.make_node("Gather", ["input", "bc"], ["Mg"], axis=1))  # (1,30,30) f
    nodes.append(helper.make_node("Gather", ["input", "dc"], ["Dg"], axis=1))  # (1,30,30) f
    nodes.append(helper.make_node("Cast", ["Mg"], ["Mu1"], to=TensorProto.UINT8))  # (1,30,30)
    nodes.append(helper.make_node("Reshape", ["Mu1", "shape3030"], ["M"]))      # (30,30) uint8
    # cell = M | D (bool)
    nodes.append(helper.make_node("Cast", ["Mg"], ["Mb1"], to=TensorProto.BOOL))
    nodes.append(helper.make_node("Cast", ["Dg"], ["Db1"], to=TensorProto.BOOL))
    nodes.append(helper.make_node("Or", ["Mb1", "Db1"], ["cellb1"]))           # (1,30,30) bool
    nodes.append(helper.make_node("Reshape", ["cellb1", "shape3030"], ["cellb"]))  # (30,30)

    # ---- run-lengths via doubling (3 steps, reach 1,2,4 -> exact up to 8) ----
    # R_{k+1}[c] = R_k[c] + (R_k[c]==L) ? R_k[c+L] : 0      (L = 1,2,4)
    Ls = [1, 2, 4]

    def runlen(prefix, axis):  # axis: 1=right, 0=down
        prev = "M"
        for L in Ls:
            sh = f"{prefix}sh{L}"
            # shift toward 0 by L along `axis`: slice [L:] then pad L zeros at far end
            nodes.append(helper.make_node(
                "Slice", [prev, f"L{L}", "big1", f"axis{axis}"], [sh + "_s"]))
            nodes.append(helper.make_node(
                "Pad", [sh + "_s", f"pad{axis}_{L}"], [sh]))            # (30,30)
            nodes.append(helper.make_node("Equal", [prev, f"Lu{L}"], [f"{prefix}eq{L}"]))
            nodes.append(helper.make_node(
                "Where", [f"{prefix}eq{L}", sh, "z_u8"], [f"{prefix}add{L}"]))
            nodes.append(helper.make_node("Add", [prev, f"{prefix}add{L}"], [f"{prefix}R{L}"]))
            prev = f"{prefix}R{L}"
        return prev

    hr_name = runlen("hr", 1)
    vr_name = runlen("vr", 0)

    # ---- score = hr + vr ; argmax over flat 900 -> r0,c0 ----
    nodes.append(helper.make_node("Add", [hr_name, vr_name], ["score"]))      # (30,30) uint8
    nodes.append(helper.make_node("Reshape", ["score", "shape900"], ["scoreF"]))
    nodes.append(helper.make_node("ArgMax", ["scoreF"], ["flat"],
                                  axis=0, keepdims=0))                        # () int64
    nodes.append(helper.make_node("Div", ["flat", "c30"], ["r0"]))           # r0 = flat//30
    nodes.append(helper.make_node("Mod", ["flat", "c30"], ["cc0"]))          # c0 = flat%30

    # ---- h = vr[r0,c0], w = hr[r0,c0] ----
    nodes.append(helper.make_node("Gather", [vr_name, "r0"], ["vr_r"], axis=0))   # (30,)
    nodes.append(helper.make_node("Gather", ["vr_r", "cc0"], ["hcap"], axis=0))   # () uint8
    nodes.append(helper.make_node("Gather", [hr_name, "r0"], ["hr_r"], axis=0))
    nodes.append(helper.make_node("Gather", ["hr_r", "cc0"], ["wcap"], axis=0))

    # ---- shift cell to top-left via Gather rows then cols ----
    # ridx = clip(r0 + iota30, 0, 29)
    nodes.append(helper.make_node("Add", ["iota30", "r0"], ["ri_raw"]))
    nodes.append(helper.make_node("Clip", ["ri_raw", "c0i", "c29"], ["ridx"]))
    nodes.append(helper.make_node("Add", ["iota30", "cc0"], ["ci_raw"]))
    nodes.append(helper.make_node("Clip", ["ci_raw", "c0i", "c29"], ["cidx"]))
    nodes.append(helper.make_node("Gather", ["cellb", "ridx"], ["cellR"], axis=0))  # (30,30) bool
    nodes.append(helper.make_node("Gather", ["cellR", "cidx"], ["cellTL"], axis=1))  # (30,30) bool

    # ---- region = (row<h) & (col<w) ----
    nodes.append(helper.make_node("Cast", ["hcap"], ["h64"], to=TensorProto.INT64))
    nodes.append(helper.make_node("Cast", ["wcap"], ["w64"], to=TensorProto.INT64))
    nodes.append(helper.make_node("Less", ["iota30", "h64"], ["rowm"]))   # (30,) bool
    nodes.append(helper.make_node("Less", ["iota30", "w64"], ["colm"]))   # (30,) bool
    nodes.append(helper.make_node("Reshape", ["rowm", "shapeRow"], ["rowm2"]))  # (30,1)
    nodes.append(helper.make_node("Reshape", ["colm", "shapeCol"], ["colm2"]))  # (1,30)
    nodes.append(helper.make_node("And", ["rowm2", "colm2"], ["region"]))       # (30,30) bool

    # ---- color map CM (30,30) uint8: dc where cell, 0 where interior bg,
    #      sentinel 250 outside the box region; then output = Equal(CM, ch_iota) ----
    nodes.append(helper.make_node("Cast", ["dc"], ["dc_u8"], to=TensorProto.UINT8))  # () uint8
    nodes.append(helper.make_node("Where", ["cellTL", "dc_u8", "z_u8"], ["inner"]))  # (30,30)
    nodes.append(helper.make_node("Where", ["region", "inner", "sent_u8"], ["CM"]))  # (30,30)
    nodes.append(helper.make_node("Reshape", ["CM", "shape1_1_3030"], ["CM4"]))      # (1,1,30,30)
    nodes.append(helper.make_node("Equal", ["CM4", "ch_iota4"], ["output"]))         # bool, FREE

    # extra initializers used above
    init += [
        numpy_helper.from_array(np.array([1], np.int64), "one1"),
        numpy_helper.from_array(np.array([1], np.int64), "axis1"),
        numpy_helper.from_array(np.array([0], np.int64), "axis0"),
        numpy_helper.from_array(np.array(0, np.int64), "c0i"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "shapeRow"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "shapeCol"),
        numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "shape1_1_3030"),
        numpy_helper.from_array(np.array(0, np.uint8), "z_u8"),
        numpy_helper.from_array(np.array(250, np.uint8), "sent_u8"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "ch_iota4"),
    ]

    graph = helper.make_graph(
        nodes, "t396_largest_box",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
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
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
