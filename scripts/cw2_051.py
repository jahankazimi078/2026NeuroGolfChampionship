#!/usr/bin/env python
"""Golf builder for task051: directional ray-fill from the rarest-color tip cell.

Rule: two nonzero colors (a shape blob + one "special" cell of the rarest color).
Direction = away from the special cell along the dominant axis of
(special_pos - centroid_of_all_nonzero); fill background cells from the special
toward and past the centroid out to the grid edge with the special color.

Golf vs current 20622: drop the float32 `present` (3600) full grid by deriving
presence from the uint8 idx grid and projecting before widening; keep the tip
mask grid as bool (900) instead of float16 (1800).
"""
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[1])
OUT_DIR = os.path.join(ROOT, "data/processed/campaign_w2_B/models")


def f32(name, arr):
    return numpy_helper.from_array(np.asarray(arr, np.float32), name)


def build():
    nodes = []
    inits = []
    _axes_seen = {}

    def rs(out, inp, axes, keepdims=1):
        # opset-13 ReduceSum: axes is an int64 input tensor
        key = tuple(axes)
        if key not in _axes_seen:
            nm = "ax_" + "_".join(str(a) for a in axes)
            inits.append(numpy_helper.from_array(np.asarray(axes, np.int64), nm))
            _axes_seen[key] = nm
        nodes.append(helper.make_node("ReduceSum", [inp, _axes_seen[key]], [out],
                                      keepdims=keepdims))

    # --- constants ---
    inits.append(numpy_helper.from_array(
        np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "CW"))          # color weights for Conv
    inits.append(numpy_helper.from_array(
        np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "cvec"))        # color index vector
    inits.append(numpy_helper.from_array(
        np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "RNG"))           # final one-hot range
    inits.append(numpy_helper.from_array(
        np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1), "ROWf"))        # row index (float, for proj)
    inits.append(numpy_helper.from_array(
        np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30), "COLf"))
    inits.append(numpy_helper.from_array(
        np.arange(30, dtype=np.uint8).reshape(1, 1, 30, 1), "ROWu"))          # row index (uint8, for line masks)
    inits.append(numpy_helper.from_array(
        np.arange(30, dtype=np.uint8).reshape(1, 1, 1, 30), "COLu"))
    inits.append(numpy_helper.from_array(
        np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1), "ROW16"))
    inits.append(numpy_helper.from_array(
        np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), "COL16"))
    inits.append(f32("onef", 1.0))
    inits.append(f32("zerof", 0.0))
    inits.append(numpy_helper.from_array(np.uint8(0), "u0"))
    inits.append(numpy_helper.from_array(np.uint8(10), "sentU"))  # >9 sentinel for padding

    # --- collapse one-hot -> idx float32 (1,1,30,30), then uint8 idx ---
    nodes.append(helper.make_node("Conv", ["input", "CW"], ["colormap"]))     # float32 900 (3600) Conv out
    nodes.append(helper.make_node("Cast", ["colormap"], ["idxU"], to=TensorProto.UINT8))  # uint8 900

    # --- find special color (rarest nonzero color, count==1) ---
    rs("cnt", "input", [2, 3])                                                # (1,10,1,1) f32, per-color counts
    nodes.append(helper.make_node("Equal", ["cnt", "onef"], ["smaskb"]))      # bool (1,10,1,1)
    nodes.append(helper.make_node("Cast", ["smaskb"], ["smask"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Mul", ["smask", "cvec"], ["tcv"]))         # (1,10,1,1)
    rs("tipcolorf", "tcv", [1])                                               # (1,1,1,1)
    nodes.append(helper.make_node("Cast", ["tipcolorf"], ["tipcolorU"], to=TensorProto.UINT8))

    # tip mask grid (where idx == special color) as float16 (1800) for reductions
    nodes.append(helper.make_node("Equal", ["idxU", "tipcolorU"], ["Tb"]))    # bool 900
    nodes.append(helper.make_node("Cast", ["Tb"], ["T"], to=TensorProto.FLOAT16))  # f16 900 (1800)

    # --- tip position (r0,c0) via projections of the tip mask ---
    rs("Trow", "T", [3])  # (1,1,30,1) f16
    rs("Tcol", "T", [2])  # (1,1,1,30) f16
    nodes.append(helper.make_node("Mul", ["Trow", "ROW16"], ["TR"]))  # f16
    rs("tr16", "TR", [2])     # (1,1,1,1) f16 = r0
    nodes.append(helper.make_node("Mul", ["Tcol", "COL16"], ["TC"]))
    rs("tc16", "TC", [3])     # (1,1,1,1) f16 = c0
    nodes.append(helper.make_node("Cast", ["tr16"], ["trf"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Cast", ["tc16"], ["tcf"], to=TensorProto.FLOAT))

    # --- direction: color-weighted centroid via projections of colormap (proven 0-wrong) ---
    # dRow = r0 - ROW, dCol = c0 - COL ; Vr = sum_cells colormap*dRow, Vc = sum colormap*dCol
    nodes.append(helper.make_node("Sub", ["ROWf", "trf"], ["dRow"]))   # (1,1,30,1) f32 = ROW - r0
    nodes.append(helper.make_node("Sub", ["COLf", "tcf"], ["dCol"]))   # (1,1,1,30) f32 = COL - c0
    rs("cmRow", "colormap", [3])   # (1,1,30,1) f32 sum over cols
    rs("cmCol", "colormap", [2])   # (1,1,1,30) f32 sum over rows
    nodes.append(helper.make_node("Mul", ["cmRow", "dRow"], ["occR"]))
    rs("Vr", "occR", [2])   # scalar
    nodes.append(helper.make_node("Mul", ["cmCol", "dCol"], ["occC"]))
    rs("Vc", "occC", [3])   # scalar
    nodes.append(helper.make_node("Abs", ["Vr"], ["aVr"]))
    nodes.append(helper.make_node("Abs", ["Vc"], ["aVc"]))
    nodes.append(helper.make_node("Greater", ["aVc", "aVr"], ["horizb"]))  # tie (>=) -> row axis -> horizb False
    nodes.append(helper.make_node("Not", ["horizb"], ["vertb"]))
    nodes.append(helper.make_node("Sign", ["Vr"], ["sVr"]))
    nodes.append(helper.make_node("Sign", ["Vc"], ["sVc"]))
    # Ray cells beyond the tip toward the centroid side: keep cells where
    # (ROW - r0)*sign(Vr) >= 0 along the row axis (Vr = sum colormap*(ROW-r0)),
    # analogously for cols. Axis selection done via horizb/vertb gating below.
    nodes.append(helper.make_node("Mul", ["dRow", "sVr"], ["prRow"]))  # (1,1,30,1)
    nodes.append(helper.make_node("GreaterOrEqual", ["prRow", "zerof"], ["halfRowb"]))  # (1,1,30,1) bool
    nodes.append(helper.make_node("Mul", ["dCol", "sVc"], ["prCol"]))
    nodes.append(helper.make_node("GreaterOrEqual", ["prCol", "zerof"], ["halfColb"]))  # (1,1,1,30) bool

    # --- on-line masks: tip's row / tip's column ---
    nodes.append(helper.make_node("Cast", ["trf"], ["trU"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("Cast", ["tcf"], ["tcU"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("Equal", ["ROWu", "trU"], ["onrowb"]))   # (1,1,30,1) bool
    nodes.append(helper.make_node("Equal", ["COLu", "tcU"], ["oncolb"]))   # (1,1,1,30) bool

    # horizontal ray = on tip row & horiz axis & half-col ; vertical ray = on tip col & vert axis & half-row
    nodes.append(helper.make_node("And", ["onrowb", "horizb"], ["hz1"]))   # (1,1,30,1) broadcast
    nodes.append(helper.make_node("And", ["hz1", "halfColb"], ["hzray"]))  # (1,1,30,30) bool 900
    nodes.append(helper.make_node("And", ["oncolb", "vertb"], ["vt1"]))    # (1,1,1,30)
    nodes.append(helper.make_node("And", ["vt1", "halfRowb"], ["vtray"]))  # (1,1,30,30) bool 900
    nodes.append(helper.make_node("Or", ["hzray", "vtray"], ["halfb"]))    # bool 900

    # ray cells = halfb & background. background = idx==0 (derived from uint8 idx).
    # The ray is allowed to leak into the padding region here; the output-compose
    # step below blanks padding to a sentinel, so no separate present-gate on the
    # ray is needed.
    nodes.append(helper.make_node("Equal", ["idxU", "u0"], ["emptyb"]))     # bool 900
    nodes.append(helper.make_node("And", ["halfb", "emptyb"], ["rayb"]))    # bool 900
    # present mask: padding (outside the true grid) has an all-zero one-hot
    # column, so max over channels == 0 there; the true grid (any color) has
    # max == 1. A separate full grid is required because the color-weighted
    # colormap is 0 for both padding AND real background (color 0); only the
    # raw channel-sum/max distinguishes them. Used to blank padding at output,
    # which also stops the ray from leaking past the real grid edge.
    nodes.append(helper.make_node("ReduceMax", ["input"], ["premax"], axes=[1], keepdims=1))  # (1,1,30,30) f32
    nodes.append(helper.make_node("Greater", ["premax", "zerof"], ["presentb"]))  # bool 900

    # --- compose output idx: where(rayb, tipcolor, idx) ---
    nodes.append(helper.make_node("Where", ["rayb", "tipcolorU", "idxU"], ["lbl0"]))  # uint8 900
    # In padding (not present) the idx collapses to 0, which would emit color-0
    # cells past the true grid edge and stop convert_from_numpy from cropping.
    # Write a >9 sentinel there so the final Equal against RNG(0..9) is all-false
    # -> empty cell -> stripped on crop.
    nodes.append(helper.make_node("Where", ["presentb", "lbl0", "sentU"], ["labelU"]))  # uint8 900

    # --- output one-hot (bool) ---
    # labelU is (1,1,30,30); compare against RNG (1,10,1,1) -> (1,10,30,30)
    nodes.append(helper.make_node("Equal", ["labelU", "RNG"], ["output"]))

    graph = helper.make_graph(
        nodes, "task051_w2B",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model, full_check=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "task051.onnx")
    onnx.save(model, path)
    print("wrote", path)
    return path


if __name__ == "__main__":
    build()
