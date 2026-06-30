#!/usr/bin/env python3
"""Task 290 minimal rebuild: swap border/inner colors of a rectangle, crop to origin.

Rule (verified 266/266 in numpy): the input contains a single filled rectangle made
of two colors -- an outer border color B (strictly more cells) and an inner fill
color I (fewer cells). The output is the rectangle's bounding box with B and I
swapped, moved to the top-left corner (output size handled by the harness crop).

Single-channel uint8 pipeline (static shapes, opset 12) -- never materializes a
10-channel grid, so all spatial intermediates are 900-byte (1,1,30,30) uint8:
  G    = Cast(Conv(input, [0..9] fp16))     (1,1,30,30) uint8 color-index grid
  rows = ReduceMax(G,W) , cols=ReduceMax(G,H)  per-row/col "has color" flags
  top  = ArgMax(flag * arange_rev)          first nonzero row / col index
  left = ...
  Gs   = Gather_W(Gather_H(G, clip(ar+top)), clip(ar+left))   translate to origin
  B    = Gs[0,0] (Slice)                    border color at the corner
  I    = ReduceMax(Where(Gs==B,0,Gs))       the other (inner) color
  swap = Where(Gs==B, I, Where(Gs==I, B, Gs))
  output = Equal(swap, [255,1..9])          (1,10,30,30) bool (FREE output)
Color 0 maps to sentinel 255 so empty/background cells fire no channel -> trimmed.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task290.onnx"
TASK = 290


def build():
    wconv = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    ar = np.arange(30, dtype=np.int32)
    arrev = np.array([30] + list(range(29, 0, -1)), dtype=np.uint8)
    colors = np.array([255, 1, 2, 3, 4, 5, 6, 7, 8, 9], np.uint8).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(wconv, "wconv"),
        numpy_helper.from_array(ar, "ar"),
        numpy_helper.from_array(arrev, "arrev"),
        numpy_helper.from_array(np.uint8(0), "z8"),
        numpy_helper.from_array(np.uint8(255), "c255"),
        numpy_helper.from_array(np.array([29], np.int32), "cmax"),
        numpy_helper.from_array(np.array([0], np.int32), "cmin"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3v"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2v"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "sh130"),
        numpy_helper.from_array(colors, "colors"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "wconv"], ["gf16"]),
        helper.make_node("Cast", ["gf16"], ["G"], to=TensorProto.UINT8),
        # find top row / left col
        helper.make_node("ReduceMax", ["G", "ax3v"], ["rows4"], keepdims=0),
        helper.make_node("Reshape", ["rows4", "sh130"], ["rowsv"]),
        helper.make_node("ReduceMax", ["G", "ax2v"], ["cols4"], keepdims=0),
        helper.make_node("Reshape", ["cols4", "sh130"], ["colsv"]),
        helper.make_node("Greater", ["rowsv", "z8"], ["rb"]),
        helper.make_node("Greater", ["colsv", "z8"], ["cb"]),
        helper.make_node("Cast", ["rb"], ["ru"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["cb"], ["cu"], to=TensorProto.UINT8),
        helper.make_node("Mul", ["ru", "arrev"], ["rsc"]),
        helper.make_node("Mul", ["cu", "arrev"], ["csc"]),
        helper.make_node("ArgMax", ["rsc"], ["top2"], axis=1, keepdims=0),
        helper.make_node("ArgMax", ["csc"], ["left2"], axis=1, keepdims=0),
        helper.make_node("Cast", ["top2"], ["topi"], to=TensorProto.INT32),
        helper.make_node("Cast", ["left2"], ["lefti"], to=TensorProto.INT32),
        helper.make_node("Add", ["ar", "topi"], ["rsr"]),
        helper.make_node("Add", ["ar", "lefti"], ["csr"]),
        helper.make_node("Clip", ["rsr", "cmin", "cmax"], ["rsh"]),
        helper.make_node("Clip", ["csr", "cmin", "cmax"], ["csh"]),
        # translate to origin via Gather (axis 2 then 3)
        helper.make_node("Gather", ["G", "rsh"], ["Grow"], axis=2),
        helper.make_node("Gather", ["Grow", "csh"], ["Gs"], axis=3),
        # swap the two colors via (max+minNonzero) - value, masking empties.
        # the two colors are max(Gs) and min(nonzero Gs); swapping = sum - value.
        helper.make_node("Greater", ["Gs", "z8"], ["pres"]),
        helper.make_node("ReduceMax", ["Gs", "ax23"], ["maxC"], keepdims=1),
        helper.make_node("Where", ["pres", "Gs", "c255"], ["masked"]),
        helper.make_node("ReduceMin", ["masked", "ax23"], ["minC"], keepdims=1),
        helper.make_node("Add", ["maxC", "minC"], ["ssum"]),
        helper.make_node("Sub", ["ssum", "Gs"], ["diff"]),
        helper.make_node("Where", ["pres", "diff", "z8"], ["swap"]),
        helper.make_node("Equal", ["swap", "colors"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t290_swap_crop_u8",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    onnx.checker.check_model(model)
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
