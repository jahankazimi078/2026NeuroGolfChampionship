#!/usr/bin/env python3
"""Task 70 minimal rebuild: recolor 1->3 inside the bounding box of the 8-object.

Rule (verified 266/266 in numpy): let R = [rmin..rmax] x [cmin..cmax] be the
axis-aligned bounding box of all cells colored 8 (min/max over their rows/cols).
Output = input, except every cell colored 1 that lies inside R becomes color 3.
Cells colored 0 or 8 are unchanged; colors outside {0,1,8} never occur in inputs.

Bounding box without dynamic shapes: row r is in the row-span iff some 8 lies in a
row <= r (prefix) AND some 8 lies in a row >= r (suffix). prefix = CumSum>0,
suffix = CumSum(reverse)>0. Same for columns. box = rowspan(30,1) AND colspan(1,30).

Build a (1,1,30,30) uint8 label map M of output colors, then Equal(M, range(10))
-> (1,10,30,30) bool output (output tensor is FREE). Cells outside the real grid
(zero-padding) get sentinel 255 so no channel matches -> all-false there, matching
the harness one-hot which is zero outside the grid. present = any of channels
0/1/8 set (the only colors that occur), which is 1 inside the grid, 0 in padding.

Graph (opset 12): three fp32 channel slices, the rest bool/uint8.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task070.onnx"
TASK = 70


def build():
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([8], np.int64), "i8"),
        numpy_helper.from_array(np.array([9], np.int64), "i9"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array(2, np.int64), "axR"),
        numpy_helper.from_array(np.array(3, np.int64), "axC"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(1, np.uint8), "u1"),
        numpy_helper.from_array(np.array(3, np.uint8), "u3"),
        numpy_helper.from_array(np.array(8, np.uint8), "u8"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # fp32 channel planes (only ones counted at 30x30 fp32)
        helper.make_node("Slice", ["input", "i1", "i2", "ax1"], ["ch1"]),
        helper.make_node("Slice", ["input", "i8", "i9", "ax1"], ["ch8"]),
        # bool presence planes
        helper.make_node("Greater", ["ch1", "zero"], ["ch1b"]),
        helper.make_node("Greater", ["ch8", "zero"], ["ch8b"]),
        # present = inside real grid = any channel set (exactly one per cell)
        helper.make_node("ReduceMax", ["input"], ["pres"],
                         axes=[1], keepdims=1),
        helper.make_node("Greater", ["pres", "zero"], ["present"]),
        # row span of the 8s
        helper.make_node("ReduceMax", ["ch8"], ["r8"], axes=[3], keepdims=1),
        helper.make_node("CumSum", ["r8", "axR"], ["rpre"]),
        helper.make_node("CumSum", ["r8", "axR"], ["rrev"], reverse=1),
        helper.make_node("Greater", ["rpre", "zero"], ["rpreb"]),
        helper.make_node("Greater", ["rrev", "zero"], ["rrevb"]),
        helper.make_node("And", ["rpreb", "rrevb"], ["rspan"]),
        # col span of the 8s
        helper.make_node("ReduceMax", ["ch8"], ["c8"], axes=[2], keepdims=1),
        helper.make_node("CumSum", ["c8", "axC"], ["cpre"]),
        helper.make_node("CumSum", ["c8", "axC"], ["crev"], reverse=1),
        helper.make_node("Greater", ["cpre", "zero"], ["cpreb"]),
        helper.make_node("Greater", ["crev", "zero"], ["crevb"]),
        helper.make_node("And", ["cpreb", "crevb"], ["cspan"]),
        # box and the 1->3 recolor cells
        helper.make_node("And", ["rspan", "cspan"], ["box"]),
        helper.make_node("And", ["box", "ch1b"], ["hit"]),
        # label map: 8 / 1 / 0, then 3 on hits, then 255 outside the grid
        helper.make_node("Where", ["ch8b", "u8", "u0"], ["t8"]),
        helper.make_node("Where", ["ch1b", "u1", "t8"], ["t1"]),
        helper.make_node("Where", ["hit", "u3", "t1"], ["t3"]),
        helper.make_node("Where", ["present", "t3", "sent"], ["M"]),
        # one-hot of the label map -> (1,10,30,30) bool output (FREE)
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t070_bbox_recolor",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
