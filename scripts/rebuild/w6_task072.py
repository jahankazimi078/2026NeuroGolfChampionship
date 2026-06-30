#!/usr/bin/env python3
"""Task 072 minimal rebuild: XOR of two stacked 6x5 binary grids.

Rule (verified 268/268 in numpy): the 13x5 input is two 6x5 grids of color 2
separated by a full row of 4s at row index 6. Output is 6x5, color 3 where
(top==2) XOR (bottom==2), else 0.

All examples are fixed 13x5 -> 6x5 with separator at row 6 (top rows 0..5,
bottom rows 7..12), confirmed across all 268 train+test+arc-gen examples.

Graph (opset 12):
  top = Slice(input, ch2, rows0:6, cols0:5)  (1,1,6,5) f32
  bot = Slice(input, ch2, rows7:13, cols0:5) (1,1,6,5) f32
  ta  = Cast(top -> bool)                     (one-hot 0/1 -> presence of color 2)
  tb  = Cast(bot -> bool)
  xor = Xor(ta, tb)                           (1,1,6,5) bool
  L   = Where(xor, 3, 0)                       (1,1,6,5) uint8 (0=color 0, 3=color 3)
  Lp  = Pad(L, -> 30x30, value 255)           (1,1,30,30) uint8 (255 = no channel)
  out = Equal(Lp, range[0..9])                (1,10,30,30) bool  (FREE output)
Inside the 6x5 grid: channel 3 fires where xor true, channel 0 where false.
Sentinel 255 outside the grid matches no channel -> pad cells all-false.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task072.onnx"
TASK = 72


def build():
    init = [
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "top_start"),
        numpy_helper.from_array(np.array([3, 6, 5], np.int64), "top_end"),
        numpy_helper.from_array(np.array([2, 7, 0], np.int64), "bot_start"),
        numpy_helper.from_array(np.array([3, 13, 5], np.int64), "bot_end"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array(3, np.uint8), "v3"),
        numpy_helper.from_array(np.array(0, np.uint8), "v0"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 25], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "top_start", "top_end", "axes"],
                         ["top"]),
        helper.make_node("Slice", ["input", "bot_start", "bot_end", "axes"],
                         ["bot"]),
        helper.make_node("Cast", ["top"], ["ta"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["bot"], ["tb"], to=TensorProto.BOOL),
        helper.make_node("Xor", ["ta", "tb"], ["xor"]),
        helper.make_node("Where", ["xor", "v3", "v0"], ["L"]),
        helper.make_node("Equal", ["L", "rng"], ["E"]),
        helper.make_node("Cast", ["E"], ["Ec"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["Ec", "pads", "v0"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t072_xor",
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
