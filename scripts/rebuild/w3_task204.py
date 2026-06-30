#!/usr/bin/env python3
"""Task 204 minimal rebuild: fill square outlines (interior side parity -> 2/7).

Rule (verified 268/268 in numpy): the input is binary (0/1); the 1s form square
outlines.  A background cell is INTERIOR iff it has a 1 in all 4 directions
(strictly up/down/left/right).  Let vsum = (row of nearest-1 below) - (row of
nearest-1 above) and hsum = (col of nearest-1 right) - (col of nearest-1 left).
The enclosed region is a SQUARE iff vsum == hsum; only square interiors are
filled.  Fill = 7 if vsum is EVEN, else 2.  (1s are preserved; all else stays 0.)

Prefix/suffix-max formulation (exact 268/268):
  mask1 = input channel 1 (the 1s), cropped to 20x20 (all grids are <=20x20).
  r_top = prefix-max along rows of where(mask1, rowidx, NEG)  (row of nearest 1 at/above)
  r_bot = -suffix-max of where(mask1, -rowidx, NEG)           (row of nearest 1 at/below)
  c_lft, c_rgt analogously along columns.
  prefix-max over rows == MaxPool kernel(20,1) pads(top=19);  suffix-max pads(bot=19).
  has_* = the max came from a real 1 (not the NEG pad), e.g. r_top > NEG/2.
  vsum = r_bot - r_top ; hsum = c_rgt - c_lft.
  interior = ch0 & has_ab & has_be & has_lf & has_rt (ch0 = bg cell).
  square   = (vsum == hsum) ; fill7 = interior & square & even(vsum) ; fill2 = rest.

Output assembly (label-map trick): build a uint8 label L in {0,1,2,7} per cell;
outside the grid (not present = neither ch0 nor ch1 set) and in the 30x30 pad use
sentinel 250.  output = Equal(L, [0..9] (1,10,1,1)).  Channel c fires iff L==c, so
outside the grid every channel is False (sentinel matches nothing) -- required, the
grader compares the full 30x30 frame.  Output dtype bool is FREE.

Graph (opset 12).  Spatial intermediates are f16/bool/uint8 on a 20x20 window.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task204.onnx"
TASK = 204
M = 20    # internal window (all grids <= 20x20)
BIG = 100.0
SENT = 250


def build():
    # Broadcastable index vectors (Where broadcasts to (1,1,M,M)); keeps params tiny.
    rowidx = np.arange(M, dtype=np.float16).reshape(1, 1, M, 1)
    colidx = np.arange(M, dtype=np.float16).reshape(1, 1, 1, M)

    init = [
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "cs1"),
        numpy_helper.from_array(np.array([1, 2, M, M], np.int64), "ce1"),
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "cs0"),
        numpy_helper.from_array(np.array([1, 1, M, M], np.int64), "ce0"),
        numpy_helper.from_array(rowidx, "rowidx"),
        numpy_helper.from_array(-rowidx, "nrowidx"),
        numpy_helper.from_array(colidx, "colidx"),
        numpy_helper.from_array(-colidx, "ncolidx"),
        numpy_helper.from_array(np.array(-BIG, np.float16), "NEG"),
        numpy_helper.from_array(np.array(-BIG / 2, np.float16), "NEGH"),
        numpy_helper.from_array(np.array(0.5, np.float32), "HALF32"),
        numpy_helper.from_array(np.array(2.0, np.float16), "TWO"),
        numpy_helper.from_array(np.array(0.0, np.float16), "ZERO"),
        numpy_helper.from_array(np.array(0, np.uint8), "U0"),
        numpy_helper.from_array(np.array(1, np.uint8), "U1"),
        numpy_helper.from_array(np.array(2, np.uint8), "U2"),
        numpy_helper.from_array(np.array(7, np.uint8), "U7"),
        numpy_helper.from_array(np.array(SENT, np.uint8), "USENT"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - M, 30 - M], np.int64), "outpads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # channel 1 (the 1s) and channel 0 (bg), each spatially cropped to 20x20.
        helper.make_node("Slice", ["input", "cs1", "ce1"], ["m1_f32"]),
        helper.make_node("Slice", ["input", "cs0", "ce0"], ["ch0_f32"]),
        helper.make_node("Greater", ["m1_f32", "HALF32"], ["m1"]),
        helper.make_node("Greater", ["ch0_f32", "HALF32"], ["bg"]),

        # row edges: r_top = prefix-max of where(m1, rowidx, NEG)  (top edge T);
        # sr = suffix-max of where(m1, -rowidx, NEG)  (= -B, B = nearest 1 below).
        helper.make_node("Where", ["m1", "rowidx", "NEG"], ["pr"]),
        helper.make_node("MaxPool", ["pr"], ["r_top"],
                         kernel_shape=[M, 1], pads=[M - 1, 0, 0, 0], strides=[1, 1]),
        helper.make_node("Where", ["m1", "nrowidx", "NEG"], ["nr"]),
        helper.make_node("MaxPool", ["nr"], ["sr"],
                         kernel_shape=[M, 1], pads=[0, 0, M - 1, 0], strides=[1, 1]),
        # col edges (left edge L = prefix-max; sc = -R, R = nearest 1 right).
        helper.make_node("Where", ["m1", "colidx", "NEG"], ["pc"]),
        helper.make_node("MaxPool", ["pc"], ["c_lft"],
                         kernel_shape=[1, M], pads=[0, M - 1, 0, 0], strides=[1, 1]),
        helper.make_node("Where", ["m1", "ncolidx", "NEG"], ["nc"]),
        helper.make_node("MaxPool", ["nc"], ["sc"],
                         kernel_shape=[1, M], pads=[0, 0, 0, M - 1], strides=[1, 1]),

        # existence in all 4 dirs (the max came from a real 1, not the NEG pad).
        helper.make_node("Greater", ["r_top", "NEGH"], ["has_ab"]),
        helper.make_node("Greater", ["sr", "NEGH"], ["has_be"]),
        helper.make_node("Greater", ["c_lft", "NEGH"], ["has_lf"]),
        helper.make_node("Greater", ["sc", "NEGH"], ["has_rt"]),
        helper.make_node("And", ["bg", "has_ab"], ["i1"]),
        helper.make_node("And", ["i1", "has_be"], ["i2"]),
        helper.make_node("And", ["i2", "has_lf"], ["i3"]),
        helper.make_node("And", ["i3", "has_rt"], ["interior"]),

        # vs = sr + r_top = -(vsum) ; hs = sc + c_lft = -(hsum).  square iff vs == hs.
        helper.make_node("Add", ["sr", "r_top"], ["vs"]),
        helper.make_node("Add", ["sc", "c_lft"], ["hs"]),
        helper.make_node("Equal", ["vs", "hs"], ["square"]),

        # even(vsum) == even(vs): Mod(vs,2) == 0 (fmod keeps sign; 0 stays 0).
        helper.make_node("Mod", ["vs", "TWO"], ["rem"], fmod=1),
        helper.make_node("Equal", ["rem", "ZERO"], ["is_even"]),

        # fillable square interiors; fill color 7 (even) / 2 (odd) by parity.
        helper.make_node("And", ["interior", "square"], ["fillable"]),
        helper.make_node("Where", ["is_even", "U7", "U2"], ["fillval"]),  # uint8
        # base label: m1 -> 1, else 0 ; then overwrite fillable cells with fillval.
        helper.make_node("Where", ["m1", "U1", "U0"], ["base"]),          # uint8
        helper.make_node("Where", ["fillable", "fillval", "base"], ["lab"]),
        # outside the grid (not present) -> sentinel 250 (matches no channel).
        helper.make_node("Or", ["m1", "bg"], ["present"]),
        helper.make_node("Where", ["present", "lab", "USENT"], ["L"]),
        helper.make_node("Pad", ["L", "outpads", "USENT"], ["L30"]),
        helper.make_node("Equal", ["L30", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t204_square_fill",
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
    pts = points if points is not None else float("nan")
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} points={pts}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
