#!/usr/bin/env python3
"""Task 38 minimal rebuild: count 2x2 all-1 blocks -> 1x5 row of N leading 1s.

Rule (verified 266/266 in numpy): the 9x9 input contains colors {0,1,2}.
Let N = number of (overlapping) 2x2 windows whose four cells are all color 1.
N ranges 1..5 across all examples. Output is a 1x5 grid with N leading 1s
(cols 0..N-1) and 0s after.

Graph (opset 12), tiny intermediates:
  c1   = Slice(input, ch1, 0:9, 0:9) (1,1,9,9) f32  channel-1 mask of 9x9 grid
  conv = Conv(c1, W[1,1,2,2] ones)  (1,1,8,8) f32   sum of each 2x2 window
  ge   = GreaterOrEqual(conv, 3.5) (1,1,8,8) bool   all-1 block iff sum==4
  gef  = Cast(ge -> float16)       (1,1,8,8) f16
  N    = ReduceSum(gef) keepdims   (1,1,1,1) f16  number of all-1 2x2 blocks
  bar  = Less(arange5, N)          (1,1,1,5) bool  bar[j] = j < N  (f16 arange)
  oh   = Where(bar, e1, e0)        (1,10,1,5) u8   one-hot per column
  out  = Pad(oh, [...], 0)         (1,10,30,30) u8   FREE output (harness >0.0)
e1 = (1,10,1,1) = [0,1,0,...,0] (channel-1 one-hot); e0 = [1,0,...,0] (channel-0).
Where broadcasts bar over the 10 channels: a bar column (j<N) selects e1 -> only
channel 1 fires; a non-bar column (j>=N) selects e0 -> only channel 0 (bg) fires;
channels 2..9 are always 0. Pad fills the out-of-grid region with 0, so every
channel stays <=0 outside the 1x5 grid.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task038.onnx"
TASK = 38


def build():
    # Conv weight: ones over the 2x2 window of the single channel-1 plane.
    w = np.ones((1, 1, 2, 2), np.float32)  # 4 params
    init = [
        numpy_helper.from_array(w, "W"),
        numpy_helper.from_array(np.array([3.5], np.float32), "thr"),
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "sl_start"),
        numpy_helper.from_array(np.array([2, 9, 9], np.int64), "sl_end"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_axes"),
        numpy_helper.from_array(
            np.arange(5, dtype=np.float16).reshape(1, 1, 1, 5), "ar5"),
        numpy_helper.from_array(
            np.eye(10, dtype=np.uint8)[1].reshape(1, 10, 1, 1), "e1"),
        numpy_helper.from_array(
            np.eye(10, dtype=np.uint8)[0].reshape(1, 10, 1, 1), "e0"),
        # Pad (1,10,1,5) -> (1,10,30,30): begin/end per dim.
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 29, 25], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padval"),
    ]
    nodes = [
        helper.make_node("Slice",
                         ["input", "sl_start", "sl_end", "sl_axes"], ["c1"]),
        helper.make_node("Conv", ["c1", "W"], ["conv"]),
        helper.make_node("GreaterOrEqual", ["conv", "thr"], ["ge"]),
        helper.make_node("Cast", ["ge"], ["gef"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["gef"], ["N"], keepdims=1),
        helper.make_node("Less", ["ar5", "N"], ["bar"]),
        helper.make_node("Where", ["bar", "e1", "e0"], ["oh"]),
        helper.make_node("Pad", ["oh", "pads", "padval"], ["output"],
                         mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t038_count2x2",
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
