#!/usr/bin/env python3
"""Task 257 minimal rebuild: four-quadrant overlay with color priority.

Rule (verified 269/269 in numpy): the 9x9 input is split by a row/col of 1s
(index 4) into four 4x4 quadrants TL/TR/BL/BR. Each quadrant uses one color:
TL=7, TR=4, BL=8, BR=6. For each of the 16 output cells, overlay the four
quadrant "non-background" masks (cell color != 0) with priority
TL(7) > TR(4) > BL(8) > BR(6); empty if no quadrant fires. Output is 4x4.

Graph (opset 12): operate on channel 0 (color-0 = background) of the one-hot
input. A quadrant cell "fires" iff its color != 0 iff one-hot channel0 == 0.
Slice the four 4x4 channel-0 blocks, build a 4x4 uint8 color map by Where-overlay
in reverse priority (BR->BL->TR->TL), Pad to 30x30 with sentinel, then Equal vs
a (1,10,1,1) color range to emit the bool one-hot output (output tensor FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task257.onnx"
TASK = 257


def build():
    init = [
        # quadrant slices directly from input over axes [1,2,3] (channel0 + h + w)
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "tl_s"),
        numpy_helper.from_array(np.array([1, 4, 4], np.int64), "tl_e"),
        numpy_helper.from_array(np.array([0, 0, 5], np.int64), "tr_s"),
        numpy_helper.from_array(np.array([1, 4, 9], np.int64), "tr_e"),
        numpy_helper.from_array(np.array([0, 5, 0], np.int64), "bl_s"),
        numpy_helper.from_array(np.array([1, 9, 4], np.int64), "bl_e"),
        numpy_helper.from_array(np.array([0, 5, 5], np.int64), "br_s"),
        numpy_helper.from_array(np.array([1, 9, 9], np.int64), "br_e"),
        numpy_helper.from_array(np.array(0, np.float32), "zero"),
        # colors as uint8 scalars
        numpy_helper.from_array(np.array(7, np.uint8), "c7"),
        numpy_helper.from_array(np.array(4, np.uint8), "c4"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(6, np.uint8), "c6"),
        numpy_helper.from_array(np.array(0, np.uint8), "empty"),    # in-grid bg -> channel 0
        # pad the one-hot (1,10,4,4) uint8 to (1,10,30,30) with 0 (free output)
        numpy_helper.from_array(np.array(0, np.uint8), "pf"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 26, 26], np.int64), "pads"),
        # color range (1,10,1,1) uint8: channel c matches value -> output one-hot
        numpy_helper.from_array(
            np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], np.uint8).reshape(1, 10, 1, 1),
            "rng"),
    ]
    nodes = [
        # quadrant channel-0 blocks (1,1,4,4) float; cell fires where value == 0
        helper.make_node("Slice", ["input", "tl_s", "tl_e", "ax"], ["tl"]),
        helper.make_node("Slice", ["input", "tr_s", "tr_e", "ax"], ["tr"]),
        helper.make_node("Slice", ["input", "bl_s", "bl_e", "ax"], ["bl"]),
        helper.make_node("Slice", ["input", "br_s", "br_e", "ax"], ["br"]),
        helper.make_node("Equal", ["tl", "zero"], ["mtl"]),  # bool (1,1,4,4)
        helper.make_node("Equal", ["tr", "zero"], ["mtr"]),
        helper.make_node("Equal", ["bl", "zero"], ["mbl"]),
        helper.make_node("Equal", ["br", "zero"], ["mbr"]),
        # overlay reverse priority: BR < BL < TR < TL
        helper.make_node("Where", ["mbr", "c6", "empty"], ["o1"]),
        helper.make_node("Where", ["mbl", "c8", "o1"], ["o2"]),
        helper.make_node("Where", ["mtr", "c4", "o2"], ["o3"]),
        helper.make_node("Where", ["mtl", "c7", "o3"], ["M"]),  # (1,1,4,4) uint8
        helper.make_node("Equal", ["M", "rng"], ["ohb"]),  # (1,10,4,4) bool one-hot
        helper.make_node("Cast", ["ohb"], ["oh"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["oh", "pads", "pf"], ["output"]),  # (1,10,30,30) uint8
    ]
    graph = helper.make_graph(
        nodes, "t257_quadrant_overlay",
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
