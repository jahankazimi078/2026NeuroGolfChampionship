#!/usr/bin/env python3
"""Task 139 minimal rebuild: per-shape bounding-box interior fill with color 7.

Rule (verified 265/265 in numpy): inputs are color 4 on background 0 (always 9x9).
Each 8-connected component's bounding-box interior is solid-filled; original 4
cells stay 4, added interior 0-cells become 7. Components are spaced so their
boxes stay disjoint, so the box-fill is exactly: a 0-cell becomes 7 iff a 4 lies
within +-2 columns (same row) AND within +-2 rows (same column). This local
reach-2 form matches all 265 arc-gen examples and is what the prior, larger model
encoded via shifted Or-chains.

Memory trick: crop to the 9x9 grid up front (input is always 9x9) so every
intermediate is tiny (9x9). Encode the result as a single uint8 channel-map M,
Equal it against [0..9] -> (1,10,9,9), then Pad to (1,10,30,30); Pad value 0
leaves all channels <=0 in the pad region (required: out-of-grid cells must be
all-zero), and the in-grid background (M=0) fires channel 0.

Graph (opset 12):
  m4   = Slice(input, ch 4:5, H 0:9, W 0:9)        (1,1,9,9) f32  the 4-mask
  rsum = Conv(m4, ones 1x1x1x5, pads col +-2)      (1,1,9,9) f32  4 within +-2 cols
  csum = Conv(m4, ones 1x1x5x1, pads row +-2)      (1,1,9,9) f32  4 within +-2 rows
  is4  = m4>0.5 ; rcov = rsum>0.5 ; ccov = csum>0.5
  inbox= rcov AND ccov ; mark7 = inbox AND NOT is4 (= inbox XOR (inbox AND is4))
  M    = is4?4 : (mark7?7 : 0)                       (1,1,9,9) u8
  oh   = Equal(M, [0..9] (1,10,1,1))                 (1,10,9,9) bool
  out  = Pad(oh, [..., 21,21])                        (1,10,30,30) bool (FREE)
"""
import os
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task139.onnx"
TASK = 139


def build():
    init = [
        # Slice channel 4 and crop spatial to 9x9 (axes 1,2,3).
        numpy_helper.from_array(np.array([4, 0, 0], np.int64), "sl_s"),
        numpy_helper.from_array(np.array([5, 9, 9], np.int64), "sl_e"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_ax"),
        numpy_helper.from_array(np.ones((1, 1, 1, 5), np.float32), "wrow"),
        numpy_helper.from_array(np.ones((1, 1, 5, 1), np.float32), "wcol"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half_f"),
        numpy_helper.from_array(np.array(4, np.uint8), "four_u8"),
        numpy_helper.from_array(np.array(7, np.uint8), "seven_u8"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_u8"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "pads30"),
        numpy_helper.from_array(np.array(False), "pfalse"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sl_s", "sl_e", "sl_ax"], ["m4"]),
        helper.make_node("Conv", ["m4", "wrow"], ["rsum"], pads=[0, 2, 0, 2]),
        helper.make_node("Conv", ["m4", "wcol"], ["csum"], pads=[2, 0, 2, 0]),
        helper.make_node("Greater", ["m4", "half_f"], ["is4"]),
        helper.make_node("Less", ["m4", "half_f"], ["not4"]),
        helper.make_node("Greater", ["rsum", "half_f"], ["rcov"]),
        helper.make_node("Greater", ["csum", "half_f"], ["ccov"]),
        helper.make_node("And", ["rcov", "ccov"], ["inbox"]),
        helper.make_node("And", ["inbox", "not4"], ["mark7"]),
        helper.make_node("Where", ["mark7", "seven_u8", "zero_u8"], ["m_bg7"]),
        helper.make_node("Where", ["is4", "four_u8", "m_bg7"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["oh"]),
        helper.make_node("Pad", ["oh", "pads30", "pfalse"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t139_bboxfill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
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
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
