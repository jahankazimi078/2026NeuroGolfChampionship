#!/usr/bin/env python3
"""Task 360 minimal rebuild: vertical mirror-overlay about a col-4 line of 5s.

Rule (verified 266/266 in numpy): input is 10x9 with a vertical line of color 5
at column 4.  Output is 10x4 = the left half (cols 0..3) overlaid with the
mirror of the right half (cols 5..8 reversed -> 8,7,6,5).  At every mirrored
position at most one half is nonzero, OR both halves carry the SAME color
(zero conflicts across all 266 examples), so out = max(left, rightRev) per cell.

In one-hot space (input (1,10,30,30)):
  left     = Slice(input, rows 0:10, cols 0:4)            (1,10,10,4)
  rightRev = Slice(input, rows 0:10, cols 8:4:-1)         (1,10,10,4)  = 8,7,6,5
  mx       = Max(left, rightRev)                          union of channels
  prod     = Mul(left, rightRev)                          AND (only ch0 needs it)
  out      = Where(ch0mask, prod, mx)                     (1,10,10,4)
  output   = Pad(out, rows+20 cols+26)                    (1,10,30,30)
mx is correct for color channels 1..9 (a cell fires iff either half has that
color).  Channel 0 (background) must fire ONLY where BOTH halves are background
(else a cell with one colored half would wrongly also fire ch0 -> two channels
>0); prod = left*rightRev gives exactly that.  ch0mask (1,10,1,1) picks prod for
channel 0 and mx for the rest, broadcasting.  Output is bool (FREE), Pad fills
the out-of-grid region with 0 (all channels <=0 there).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task360.onnx"
TASK = 360


def build():
    ch0mask = np.zeros((1, 10, 1, 1), bool)
    ch0mask[0, 0, 0, 0] = True
    init = [
        # left slice: rows 0:10, cols 0:4 on axes 2,3
        numpy_helper.from_array(np.array([0, 0], np.int64), "lst"),
        numpy_helper.from_array(np.array([10, 4], np.int64), "len"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array([1, 1], np.int64), "lsp"),
        # rightRev slice: rows 0:10, cols 8 -> 5 (step -1) on axes 2,3
        numpy_helper.from_array(np.array([0, 8], np.int64), "rst"),
        numpy_helper.from_array(np.array([10, 4], np.int64), "ren"),
        numpy_helper.from_array(np.array([1, -1], np.int64), "rsp"),
        numpy_helper.from_array(ch0mask, "ch0"),
        # pad: rows bottom +20, cols right +26
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 26], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "lst", "len", "ax", "lsp"],
                         ["left"]),
        helper.make_node("Slice", ["input", "rst", "ren", "ax", "rsp"],
                         ["rrev"]),
        # cast halves to uint8 so the rest of the pipeline stays 1 byte/elem.
        helper.make_node("Cast", ["left"], ["lu"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["rrev"], ["ru"], to=TensorProto.UINT8),
        # color channels: union (either half has the color). ch0: AND (both bg).
        # values are 0/1, so Min == AND == product; Min supports uint8 (Mul does not).
        helper.make_node("Max", ["lu", "ru"], ["mx"]),
        helper.make_node("Min", ["lu", "ru"], ["prod"]),
        # pick prod for ch0, mx otherwise, then pad with 0 -> output (FREE).
        helper.make_node("Where", ["ch0", "prod", "mx"], ["out"]),
        helper.make_node("Pad", ["out", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t360_mirror_overlay",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
          f"cost={(mem or 0) + (params or 0)} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
