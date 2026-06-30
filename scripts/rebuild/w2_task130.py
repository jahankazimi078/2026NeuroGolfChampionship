#!/usr/bin/env python3
"""Task 130 minimal rebuild: 3x3 grid of 3x3 color blocks -> 3x3 block colors.

Rule (verified 265/265 in numpy): the 9x9 input is a 3x3 array of 3x3 blocks.
Each block is either filled with one solid color (>=7 of its 9 cells) or empty
(only 0s, plus scattered 5 noise).  Single 5-cells appear as noise both inside
filled blocks and on empty background.  Output cell (br,bc) = the color filling
that block, or 0 if the block is empty.

Separation facts across all 265 examples (the golf lever):
  - dominant color count per filled block >= 7
  - any non-dominant non-zero channel (INCLUDING 5) count per block <= 2
  - filled block has exactly 0 zero-cells; empty block has 7..9 zero-cells
So per 3x3 block, for EVERY channel c in 0..9:  blocksum[c] >= 4  iff that channel
is the output color (channel 0 for empty blocks, color channel for filled blocks),
and < 4 otherwise (noise / non-color).  One uniform threshold works for all 10
channels -- no per-channel weights or bias needed beyond a constant -3.

Graph (opset 12), grouped Conv with all-ones kernel + constant bias -3:
  s   = Slice(input, [0:9,0:9] on H,W)          (1,10,9,9) f32   crop the 9x9 grid
  c   = Conv(s, W=ones(10,1,3,3), B=-3, group=10, stride=3)
                                                (1,10,3,3) f32   blocksum - 3
  out = Pad(c, [.,.,27,27], value=-1)           (1,10,30,30)     FREE graph output
Channel c at cell (r<3,col<3) is >0 iff blocksum>=4 -> exactly the output color;
pad region filled with -1 stays <=0.  Output dtype f32 (>0 threshold is free).
Cost = mem(slice 3240 + conv 360) + params(W 90 + B 10 + indices) .
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task130.onnx"
TASK = 130


def build():
    W = np.ones((10, 1, 3, 3), np.float32)
    B = np.full((10,), -3.0, np.float32)
    init = [
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax"),    # axes H,W
        numpy_helper.from_array(np.array([0, 0], np.int64), "st"),    # starts
        numpy_helper.from_array(np.array([9, 9], np.int64), "en"),    # ends
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "B"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64),
                                "pads"),
        numpy_helper.from_array(np.array(-1.0, np.float32), "pv"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["s"]),
        helper.make_node("Conv", ["s", "W", "B"], ["c"],
                         group=10, kernel_shape=[3, 3], strides=[3, 3]),
        helper.make_node("Pad", ["c", "pads", "pv"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t130_blocks",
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
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
