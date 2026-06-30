#!/usr/bin/env python3
"""Task 32 minimal rebuild: column gravity (non-bg cells fall to the bottom).

Rule (verified 266/266 in numpy): within every column the non-background cells
fall straight down, keeping their top-to-bottom order, and pack against the
bottom of the grid; background (color 0) fills the freed top cells. Columns are
independent. This family is <=6x6 (square); we work in the top-left CxC window
(C=6, the observed max) and pad back to 30x30.

Gravity per column == a STABLE SORT of the rows by the key
  key[r,c] = 9999      if (r,c) is outside the grid (padding)  -> below the grid
           = 1000 + r  if cell is non-background  (kept in original order, bottom)
           = r         if cell is background      (above the colours)
Ascending sort -> background on top, non-bg (original order) at bottom, padding
below the grid: exactly gravity. We obtain the ascending per-column order with
TopK(largest=0, k=C) on the key, then GatherElements pulls the colour label and
present mask into sorted order. The colour label is read directly with ArgMax
over the channel axis (channel index == colour). One-hot via Equal -> bool, then
Pad to (1,10,30,30) (output tensor FREE). No cube tensors, no
Loop/Scan/Compress/Einsum; all shapes static.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task032.onnx"
TASK = 32
C = 6  # work window == observed max grid (6x6)
F16 = TensorProto.FLOAT16


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([C, C], np.int64), "en"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array([C], np.int64), "kC"),
        numpy_helper.from_array(
            np.arange(C, dtype=np.uint8).reshape(C, 1), "bgrow"),  # row index -> bg key
        numpy_helper.from_array(
            (100 + np.arange(C, dtype=np.uint8)).reshape(C, 1), "nzrow"),  # 100+row -> nz key
        numpy_helper.from_array(np.array(200, np.uint8), "kpad"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - C, 30 - C], np.int64), "pads2"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng10"),
    ]
    nodes = [
        # work window (1,10,C,C) fp32
        helper.make_node("Slice", ["input", "st", "en", "ax23"], ["ohf"]),
        # colour label = argmax over channels (channel index == colour)  (1,1,C,C) int64
        helper.make_node("ArgMax", ["ohf"], ["lab4"], axis=1, keepdims=1),
        helper.make_node("Cast", ["lab4"], ["lab4u"], to=TensorProto.UINT8),
        # present (in-grid) = any channel set                            (1,1,C,C) fp32
        helper.make_node("ReduceMax", ["ohf"], ["pre4"], axes=[1], keepdims=1),
        helper.make_node("Greater", ["pre4", "zero"], ["presb4"]),      # (1,1,C,C) bool
        helper.make_node("Squeeze", ["lab4u", "sqax"], ["lab"]),   # (C,C) uint8 colour
        helper.make_node("Squeeze", ["presb4", "sqax"], ["presb"]),  # (C,C) bool
        # non-bg flag (colour > 0)
        helper.make_node("Greater", ["lab", "u0"], ["nzb"]),           # (C,C) bool
        # sort key (uint8): bg -> row, non-bg -> 100+row, padding -> 200
        helper.make_node("Where", ["nzb", "nzrow", "bgrow"], ["keyin"]),
        helper.make_node("Where", ["presb", "keyin", "kpad"], ["key"]),  # (C,C) uint8
        # ascending sort along rows -> permutation indices
        helper.make_node("TopK", ["key", "kC"], ["ksv", "idx"], axis=0, largest=0, sorted=1),
        # gather colour label + present into sorted order
        helper.make_node("GatherElements", ["lab", "idx"], ["labS"], axis=0),   # (C,C) uint8
        helper.make_node("GatherElements", ["presb", "idx"], ["preS"], axis=0),  # (C,C) bool
        # sentinel outside grid
        helper.make_node("Where", ["preS", "labS", "sent"], ["OLm"]),    # (C,C) uint8
        # one-hot at CxC then pad each channel out to 30x30 (output FREE)
        helper.make_node("Reshape", ["OLm", "shp_11cc"], ["OLr"]),       # (1,1,C,C)
        helper.make_node("Equal", ["OLr", "rng10"], ["ohcc"]),           # (1,10,C,C) bool
        helper.make_node("Pad", ["ohcc", "pads2", "pfalse"], ["output"]),  # (1,10,30,30) bool
    ]
    init += [
        numpy_helper.from_array(np.array([1, 1, C, C], np.int64), "shp_11cc"),
        numpy_helper.from_array(np.array(False, bool), "pfalse"),
        numpy_helper.from_array(np.array([0, 1], np.int64), "sqax"),
    ]
    graph = helper.make_graph(
        nodes, "t032_gravity",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
