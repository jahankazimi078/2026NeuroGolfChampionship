#!/usr/bin/env python3
"""Task 227 minimal rebuild: NOR of two stacked 4x4 grids.

Rule (verified 267/267 in numpy): input is always 8x4 = two stacked 4x4 grids
(top rows 0..3, bottom rows 4..7). Output is 4x4: cell = 2 where BOTH the top
and bottom cell are 0 (NOR), else 0. Colors in {0,1,2,3}; output uses {0,2}.

Key insight: a value is 0 at (r,c) iff one-hot channel 0 is 1 there. So
"both zero" at output cell (r,c) == ch0[r,c] + ch0[r+4,c] == 2. A single Conv on
the ch0 plane with a vertical kernel [1,0,0,0,1] computes that sum, and per
output-channel bias turns it into the threshold semantics directly:
  s = ch0_top + ch0_bot  in {0,1,2}
  channel 2 value = s - 1.5     (>0 iff s==2  -> "both zero")
  channel 0 value = -s + 1.5    (>0 iff s< 2  -> "not both zero", in-grid bg)
  channels 1,3..9 = -1          (always <=0, never fire)
Pad value 0 outside the 4x4 keeps every channel <=0 in the pad region.

Only output channels 0,1,2 are computed (channel 1 is a constant never-fire
plane); Pad then prepends/appends the rest, all filled with 0 (never fire).

Graph (opset 12), 3 nodes:
  s   = Slice(input -> ch0, rows 0:8, cols 0:4)   (1,1,8,4) f32   128 B
  c   = Conv(s, W(3,1,5,1)+bias)                  (1,3,4,4) f32   192 B
  out = Pad(c, [0,0,0,0, 0,7,26,26], 0)           (1,10,30,30)    FREE (graph output)
Memory 320 B, params: W 15 + B 3 + slice 9 + pads 8 + padval 1 = 36.
Cost = 356  (~19.13 pts) vs current 1139 (~17.96 pts).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task227.onnx"
TASK = 227


def build():
    # Produce only 3 output channels [0, 1, 2]; channel 1 is a never-fire plane.
    # Pad then expands channels 0-before / 7-after (filled 0 = never fire).
    W = np.zeros((3, 1, 5, 1), np.float32)
    B = np.full((3,), -1.0, np.float32)
    # channel 2: fires iff s == 2 (both cells zero)
    W[2, 0, 0, 0] = 1.0
    W[2, 0, 4, 0] = 1.0
    B[2] = -1.5
    # channel 0: fires iff s < 2 (in-grid background)
    W[0, 0, 0, 0] = -1.0
    W[0, 0, 4, 0] = -1.0
    B[0] = 1.5

    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([1, 8, 4], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "Bias"),
        # pad: channels [0 before, 7 after], rows [0,26], cols [0,26]
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 7, 26, 26], np.int64), "pads"),
        numpy_helper.from_array(np.array(0.0, np.float32), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["s"]),
        helper.make_node("Conv", ["s", "W", "Bias"], ["c"],
                         kernel_shape=[5, 1], pads=[0, 0, 0, 0]),
        helper.make_node("Pad", ["c", "pads", "padval"], ["output"],
                         mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t227_nor",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
