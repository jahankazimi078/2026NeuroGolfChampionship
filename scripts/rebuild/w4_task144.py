#!/usr/bin/env python3
"""Task 144 minimal rebuild: NOR of two stacked 4x4 grids.

Rule (verified 267/267 in numpy): input is always 9x4 -> rows 0-3 are a 4x4
grid of color 7, row 4 is a separator of color 4, rows 5-8 are a 4x4 grid of
color 2. Output is 4x4: color 3 where BOTH the top cell and the bottom cell are
color 0 (background), else color 0. (a NOR over the color-0 channel of the two
sub-grids.) Output colors are only {0, 3}.

In one-hot terms (input 1,10,30,30): let c0 = channel 0 (is-color-0).
  top  = c0 at rows 0..3, cols 0..3          (1,1,4,4)   uint8
  bot  = c0 at rows 5..8, cols 0..3          (1,1,4,4)   uint8
  ch3  = top * bot                           1 where both background
  ch0  = 1 - ch3                             the complement (every in-grid cell
                                             is either color 0 or color 3)
  inner = Concat(ch0, 0, 0, ch3) on axis=1   (1,4,4,4)   channels 0..3
  output = Pad(inner)                         pad channels 4..9 = 0 and the
                                             spatial 4x4 -> 30x30 with 0.
All intermediates are uint8 (1 byte); only 4 channels are materialised and the
channel/spatial padding to the final (1,10,30,30) happens at the free output.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task144.onnx"
TASK = 144
F16 = TensorProto.FLOAT16


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "t_start"),
        numpy_helper.from_array(np.array([1, 4, 4], np.int64), "t_end"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array([0, 5, 0], np.int64), "b_start"),
        numpy_helper.from_array(np.array([1, 9, 4], np.int64), "b_end"),
        numpy_helper.from_array(np.array(1, np.float16), "one"),
        numpy_helper.from_array(np.zeros((1, 1, 4, 4), np.float16), "zch"),
        # pad channels 1..6 after channel 3 (4 -> 10) and spatial 4 -> 30
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 6, 26, 26], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.float16), "zero"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "t_start", "t_end", "axes"],
                         ["topf"]),
        helper.make_node("Slice", ["input", "b_start", "b_end", "axes"],
                         ["botf"]),
        helper.make_node("Cast", ["topf"], ["top"], to=F16),
        helper.make_node("Cast", ["botf"], ["bot"], to=F16),
        helper.make_node("Mul", ["top", "bot"], ["ch3"]),
        helper.make_node("Sub", ["one", "ch3"], ["ch0"]),
        helper.make_node("Concat", ["ch0", "zch", "zch", "ch3"],
                         ["inner"], axis=1),
        helper.make_node("Pad", ["inner", "pads", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t144_nor",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", F16, [1, 10, 30, 30])],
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
