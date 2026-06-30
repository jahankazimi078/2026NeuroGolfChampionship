#!/usr/bin/env python3
"""Task 243 minimal rebuild: 4-connected flood fill from color-1 seeds.

Rule (verified 265/265 in numpy over train+test+arc-gen):
  Background is color 0. Starting from every existing color-1 cell, flood fill
  through 4-connected 0-cells: every 0 reachable from a 1 (moving only U/D/L/R
  across cells that are 0 or 1) becomes 1. Unreachable 0s stay 0. All other
  colors are unchanged. Grids are square, 12..18 wide.

Implementation (opset 14, uint8 intermediates, output = final Pad -> FREE):
  All examples fit in an 18x18 top-left window, so the flood runs on an 18x18
  crop (intermediates are 324 B each instead of 900 B at 30x30).

  in_u   = Cast(input -> uint8)                   (1,10,30,30) u8
  ch0    = Slice(in_u, c0, 0:18,0:18)             (1, 1,18,18) u8  background
  ch1    = Slice(in_u, c1, 0:18,0:18)             (1, 1,18,18) u8  seeds
  body   = Slice(in_u, c2..c9, 0:18,0:18)         (1, 8,18,18) u8  unchanged colors
  pass   = Max(ch0, ch1)                          passable = 0-or-1 cells
  flood (K cross dilations, each masked to passable):
      mh  = MaxPool(cur, [1,3])      horizontal 1-D dilation
      mv  = MaxPool(cur, [3,1])      vertical   1-D dilation
      cr  = Max(mh, mv)              4-connected (cross) dilation
      cur = Mul(cr, pass)            stay inside passable region
    A true 4-connected flood REQUIRES the cross dilation every step (single-axis
    alternating deadlocks). K is a fixed iteration count (no Loop) chosen well
    above the worst geodesic depth (examples: 28; 18x18 random heavy worst: 40).
  R      = cur                                    reached cells -> color 1
  ncur   = Sub(one, R)                            ~R (R is 0/1, no underflow)
  ch0n   = Mul(ch0, ncur)                         0-cells that stay 0
  out18  = Concat([ch0n, R, body], axis=1)        (1,10,18,18) u8 (ch0,ch1 patched)
  output = Pad(out18, 18->30)                     (1,10,30,30) u8 (output: FREE)

Output is uint8; harness thresholds >0. Inside the grid exactly one channel is 1
per cell; the pad region is all 0 (<=0), as required.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task243.onnx"
TASK = 243
S = 18      # crop window (documented max grid size)
K = 40      # fixed cross-dilation iterations; safe margin over worst depth


def build():
    def i64(a, n):
        return numpy_helper.from_array(np.array(a, np.int64), n)

    init = [
        i64([0, 0, 0, 0], "s_c0"), i64([1, 1, S, S], "e_c0"),
        i64([0, 1, 0, 0], "s_c1"), i64([1, 2, S, S], "e_c1"),
        i64([0, 2, 0, 0], "s_bd"), i64([1, 10, S, S], "e_bd"),
        i64([0, 1, 2, 3], "ax4"),
        numpy_helper.from_array(np.array(1, np.uint8), "one"),
        i64([0, 0, 0, 0, 0, 0, 30 - S, 30 - S], "pad_back"),
        numpy_helper.from_array(np.array(0, np.uint8), "pad0"),
    ]

    nodes = [
        helper.make_node("Cast", ["input"], ["in_u"], to=TensorProto.UINT8),
        helper.make_node("Slice", ["in_u", "s_c0", "e_c0", "ax4"], ["ch0"]),
        helper.make_node("Slice", ["in_u", "s_c1", "e_c1", "ax4"], ["ch1"]),
        helper.make_node("Slice", ["in_u", "s_bd", "e_bd", "ax4"], ["body"]),
        helper.make_node("Max", ["ch0", "ch1"], ["pass"]),
    ]

    cur = "ch1"
    for s in range(K):
        mh, mv, cr, nxt = f"mh{s}", f"mv{s}", f"cr{s}", f"cur{s}"
        nodes.append(helper.make_node(
            "MaxPool", [cur], [mh], kernel_shape=[1, 3], pads=[0, 1, 0, 1]))
        nodes.append(helper.make_node(
            "MaxPool", [cur], [mv], kernel_shape=[3, 1], pads=[1, 0, 1, 0]))
        nodes.append(helper.make_node("Max", [mh, mv], [cr]))
        nodes.append(helper.make_node("Mul", [cr, "pass"], [nxt]))
        cur = nxt

    nodes += [
        helper.make_node("Sub", ["one", cur], ["ncur"]),
        helper.make_node("Mul", ["ch0", "ncur"], ["ch0n"]),
        helper.make_node("Concat", ["ch0n", cur, "body"], ["out18"], axis=1),
        helper.make_node("Pad", ["out18", "pad_back", "pad0"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t243_floodfill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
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
