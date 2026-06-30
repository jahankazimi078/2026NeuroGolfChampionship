#!/usr/bin/env python3
"""Task 341 minimal rebuild: fill the inset gap between two rectangles with 8.

Rule (verified 266/266 numpy): input has two solid rectangles of distinct
colors. Output preserves the input and paints color 8 in the rectangular gap
*between* the two shapes, inset by one cell on each side of the cross axis.

Morphological formulation (all planes bool, AND = &):
  nz   = present mask (any channel set)            (1,1,30,30)
  up   = exclusive cum-any of nz going DOWN  (nonzero above)
  dn   = exclusive cum-any of nz going UP    (nonzero below)
  lf   = exclusive cum-any of nz going RIGHT (nonzero to the left)
  rt   = exclusive cum-any of nz going LEFT  (nonzero to the right)
  vert = (~nz) & up & dn        # empty cell vertically between two shapes
  horz = (~nz) & lf & rt        # empty cell horizontally between two shapes
  ve   = vert & shiftR(vert) & shiftL(vert)   # erode 1 horizontally
  he   = horz & shiftD(horz) & shiftU(horz)   # erode 1 vertically
  out8 = ve | he
Output channel 8 = out8 (input never contains color 8); other channels = input.
Output one-hot built with Where: where(out8) channel-8 fires, else copy input.

Shifts: Slice (drop one edge) + Concat with a (1,1,1,30)/(1,1,30,1) bool-zero
column/row, so all morphology stays in 1-byte bool tensors.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task341.onnx"
TASK = 341


def shift_nodes(src, axis, direction, prefix, zero_name):
    """Nodes producing bool `prefix_out` = src shifted by 1 along axis (2 row,
    3 col). dir +1 toward higher index, -1 toward lower. Slice off one edge then
    Concat a zero strip on the opposite edge."""
    nodes = []
    starts = f"{prefix}_st"; ends = f"{prefix}_en"; axc = f"{prefix}_ax"
    if direction > 0:
        st, en = 0, 9            # keep 0..8 (N-1), then prepend a zero
        order = [zero_name, f"{prefix}_sl"]
    else:
        st, en = 1, 10           # keep 1..9, then append a zero
        order = [f"{prefix}_sl", zero_name]
    inits = [
        numpy_helper.from_array(np.array([st], np.int64), starts),
        numpy_helper.from_array(np.array([en], np.int64), ends),
        numpy_helper.from_array(np.array([axis], np.int64), axc),
    ]
    nodes.append(helper.make_node("Slice", [src, starts, ends, axc], [f"{prefix}_sl"]))
    nodes.append(helper.make_node("Concat", order, [f"{prefix}_out"], axis=axis))
    return nodes, inits, f"{prefix}_out"


def build():
    N = 10  # all task-341 grids are 10x10; crop the active region to shrink mem
    init = [
        numpy_helper.from_array(np.array(2, np.int64), "axR"),
        numpy_helper.from_array(np.array(3, np.int64), "axC"),
        # zero strips for shifts (N-sized, on the cropped grid)
        numpy_helper.from_array(np.zeros((1, 1, 1, N), bool), "zrow"),  # axis2 pad
        numpy_helper.from_array(np.zeros((1, 1, N, 1), bool), "zcol"),  # axis3 pad
        # crop input (1,10,30,30) -> (1,9,N,N): channels 1..9, top-left NxN.
        # channel 0 (background) contributes 0 to the colormap, so drop it.
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "cst"),
        numpy_helper.from_array(np.array([10, N, N], np.int64), "cen"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "cax"),
        # final pad (1,10,N,N) -> (1,10,30,30): pad bottom/right of axes 2,3
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "opad"),
    ]
    nodes = []

    init += [
        # Conv kernel (1,9,1,1) = colors 1..9 -> colormap; output (1,1,N,N)
        numpy_helper.from_array(
            np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1), "wcm"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(np.array(8, np.uint8), "eight"),
    ]
    nodes += [
        # crop to active N x N region
        helper.make_node("Slice", ["input", "cst", "cen", "cax"], ["input10"]),
        # colormap = sum_c c*input[:,c] via 1x1 Conv -> (1,1,N,N) float
        helper.make_node("Conv", ["input10", "wcm"], ["cmf"]),
        helper.make_node("Cast", ["cmf"], ["nz"], to=TensorProto.INT32),
        helper.make_node("CumSum", ["nz", "axR"], ["cs_down"], exclusive=1, reverse=0),
        helper.make_node("CumSum", ["nz", "axR"], ["cs_up"], exclusive=1, reverse=1),
        helper.make_node("CumSum", ["nz", "axC"], ["cs_left"], exclusive=1, reverse=0),
        helper.make_node("CumSum", ["nz", "axC"], ["cs_right"], exclusive=1, reverse=1),
        helper.make_node("Cast", ["cs_down"], ["up"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["cs_up"], ["dn"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["cs_left"], ["lf"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["cs_right"], ["rt"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["nz"], ["nzb"], to=TensorProto.BOOL),
        helper.make_node("Not", ["nzb"], ["empty"]),
        helper.make_node("And", ["empty", "up"], ["v1"]),
        helper.make_node("And", ["v1", "dn"], ["vert"]),
        helper.make_node("And", ["empty", "lf"], ["h1"]),
        helper.make_node("And", ["h1", "rt"], ["horz"]),
    ]

    n, i, vR = shift_nodes("vert", 3, +1, "vR", "zcol"); nodes += n; init += i
    n, i, vL = shift_nodes("vert", 3, -1, "vL", "zcol"); nodes += n; init += i
    nodes += [
        helper.make_node("And", ["vert", vR], ["ve1"]),
        helper.make_node("And", ["ve1", vL], ["ve"]),
    ]
    n, i, hD = shift_nodes("horz", 2, +1, "hD", "zrow"); nodes += n; init += i
    n, i, hU = shift_nodes("horz", 2, -1, "hU", "zrow"); nodes += n; init += i
    nodes += [
        helper.make_node("And", ["horz", hD], ["he1"]),
        helper.make_node("And", ["he1", hU], ["he"]),
        helper.make_node("Or", ["ve", "he"], ["out8"]),   # (1,1,N,N) bool
        # Every cell in the NxN crop is real (grids are exactly NxN), so no
        # pad/sentinel logic is needed: M = colormap, overridden to 8 at gaps.
        helper.make_node("Cast", ["nz"], ["nzu"], to=TensorProto.UINT8),
        helper.make_node("Where", ["out8", "eight", "nzu"], ["M"]),  # uint8 (1,1,N,N)
        # pad M to (1,1,30,30); pad value 255 matches no color in the pad region
        helper.make_node("Pad", ["M", "opad", "padf"], ["Mp"], mode="constant"),
        # one-hot output = Equal(Mp, rng) -> (1,10,30,30) bool (FREE output)
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    init += [numpy_helper.from_array(np.array(255, np.uint8), "padf")]

    graph = helper.make_graph(
        nodes, "t341_gapfill",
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
