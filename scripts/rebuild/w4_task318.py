#!/usr/bin/env python3
"""Task 318 minimal rebuild: pixel-wise OR of two stacked 4x4 grids.

Rule (verified 267/267 in numpy): input is a fixed 9x4 layout = a 4x4 grid of
color 1 (rows 0-3), a separator row of 4s (row 4), and a 4x4 grid of color 2
(rows 5-8). Output is 4x4: color 3 where EITHER sub-grid is nonzero, else 0.

Inside rows 0-3 / 5-8, cols 0-3 every cell is a real (non-pad) cell, so a cell is
"on" iff its one-hot channel 0 (background) is 0.  on = OR(top_on, bot_on) =
1 - (top_bg AND bot_bg) = 1 - top_bg*bot_bg.  M = on*3 -> {0 -> ch0, 3 -> ch3}.

Graph (opset 12), tiny intermediates (all <=900 elems):
  top_bg = Slice(input, ch0, rows0:4, cols0:4)   (1,1,4,4) f32
  bot_bg = Slice(input, ch0, rows5:9, cols0:4)   (1,1,4,4) f32
  both   = Mul(top_bg, bot_bg)                    (1,1,4,4)   1 iff both bg
  b3     = Mul(both, three)                       (1,1,4,4)
  M      = Sub(three, b3)                         (1,1,4,4)   0 (bg) or 3 (on)
  Mp     = Pad(M, [...], -1.0)                    (1,1,30,30) -1 outside grid
  output = Equal(Mp, rng[0..9] (1,10,1,1))        (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task318.onnx"
TASK = 318


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "t_starts"),
        numpy_helper.from_array(np.array([1, 4, 4], np.int64), "t_ends"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array([0, 5, 0], np.int64), "b_starts"),
        numpy_helper.from_array(np.array([1, 9, 4], np.int64), "b_ends"),
        numpy_helper.from_array(np.array(1, np.float16), "ONE"),
        # pad small_out (1,4,4,4) -> (1,10,30,30): channel end +6, H/W end +26
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 6, 26, 26], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "t_starts", "t_ends", "axes"],
                         ["top_f"]),
        helper.make_node("Slice", ["input", "b_starts", "b_ends", "axes"],
                         ["bot_f"]),
        helper.make_node("Mul", ["top_f", "bot_f"], ["both_f"]),   # 1 iff both bg
        helper.make_node("Cast", ["both_f"], ["both"], to=TensorProto.FLOAT16),
        helper.make_node("Sub", ["ONE", "both"], ["on"]),          # 1 iff any nonzero
        helper.make_node("Sub", ["both", "both"], ["zero"]),       # (1,1,4,4) zeros
        helper.make_node(
            "Concat", ["both", "zero", "zero", "on"],
            ["small_out"], axis=1),                                # (1,4,4,4)
        helper.make_node("Pad", ["small_out", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t318_or",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16,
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
