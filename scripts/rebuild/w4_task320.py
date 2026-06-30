#!/usr/bin/env python3
"""Task 320 minimal rebuild: bottom-half recolor of vertical bars (single Conv).

Rule (verified 266/266 in numpy): input columns hold bottom-anchored bars of
color 2. For a bar of height n the bottom floor(n/2) cells become color 8, the
top ceil(n/2) stay 2; background (0) is unchanged. Grids are <=11 tall, 9 wide
(arc-gen distribution); bars sit at the grid bottom.

Per-cell linear characterization (output dtype is free; the harness fires a
channel iff its value > 0, so every channel only needs the correct SIGN):
  mask = input channel 2. For a column let
    d[r] = (#mask strictly above r) - (#mask at-or-below r).
  A mask cell becomes 8 iff d >= 0, stays 2 iff d < 0; d is a column convolution
  of the +1(above)/-1(at-or-below) step kernel with mask. Gating by membership
  is folded in with a BIG self-tap + (-BIG) bias so non-bar cells stay negative.

Single Conv input(1,10,30,30)->output(1,10,30,30) (the output tensor is FREE,
so ZERO intermediate memory). KH=29, symmetric pad 14/14 -> offsets [-14,+14],
which covers any column up to 15 tall (observed max 11). Per output channel the
score sign is exactly the desired one-hot:
  ch0 score = input_ch0 - 0.5                      (>0 iff background)
  ch8 score = step(mask) + BIG*mask_self - BIG + 0.5 (>0 iff bar & d>=0)
  ch2 score = -step(mask) + BIG*mask_self - BIG - 0.5(>0 iff bar & d<0)
  other ch  = -0.5                                 (never fires)
Pad cells: mask_self=0 -> ch8/ch2 score ~ -BIG < 0; input_ch0=0 -> ch0=-0.5 < 0,
so the whole pad region is all-negative (all channels <=0) as required.
Cost: params = 10*10*29 weight + 10 bias = 2910; intermediate memory = 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task320.onnx"
TASK = 320
KH = 29
CENTER = 14          # offsets delta = k - CENTER in [-14, +14]
PAD_T = 14
PAD_B = 14
BIG = 100.0


def build():
    W = np.zeros((10, 10, KH, 1), np.float32)
    B = np.full((10,), -0.5, np.float32)
    for k in range(KH):
        delta = k - CENTER
        W[8, 2, k, 0] = 1.0 if delta < 0 else -1.0   # above-minus-atbelow
        W[2, 2, k, 0] = -1.0 if delta < 0 else 1.0   # negated for stay-2
    W[8, 2, CENTER, 0] += BIG
    B[8] = -BIG + 0.5
    W[2, 2, CENTER, 0] += BIG
    B[2] = -BIG - 0.5
    W[0, 0, CENTER, 0] = 1.0
    B[0] = -0.5

    init = [numpy_helper.from_array(W, "W"),
            numpy_helper.from_array(B, "B")]
    nodes = [helper.make_node("Conv", ["input", "W", "B"], ["output"],
                              kernel_shape=[KH, 1],
                              pads=[PAD_T, 0, PAD_B, 0])]
    graph = helper.make_graph(
        nodes, "t320_barhalf_conv",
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
