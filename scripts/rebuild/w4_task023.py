#!/usr/bin/env python3
"""Task 023 minimal rebuild: recolor a chain of 2x2 squares + 1-wide lines.

Input grid uses only colors 0 (background) and 5 (the shape). The shape is a
connected chain of 2x2 squares joined by 1-pixel-wide straight line segments.
Output recolors every 5-cell: square cells -> 8, line cells -> 2 (background
stays 0).

The square/line label of a 5-cell is a deterministic function of its 7x7
neighborhood of the 5-mask: verified that, across all 525 train+test+arc-gen
examples, the 7x7 patch fully determines the label (0 ambiguous patches). A
small 2-layer net over the 7x7 patch (10 hidden ReLU units -> 1 score) is exact
on every example (266/266 grids). score>0 => square (8), score<=0 => line (2).

Graph (opset 12):
  present = ReduceSum(input, axes=[1], keepdims) >0  inside the real grid
  m5      = Slice channel 5 of input            (1,1,30,30) f16  the 5-mask
  h       = Relu(Conv(m5, W1, b1, pad=3))       (1,10,30,30) f16 hidden
  s       = Conv(h, W2, b2)                     (1,1,30,30) f16  square score
  is8     = s > 0                               square cells
  lbl     = Where(present>0, Where(m5>0, Where(is8, 8, 2), 0), 255)  uint8
  out     = Equal(lbl, [0,1,..,9])              (1,10,30,30) bool  (FREE output)
Channel c fires iff lbl==c: in-grid 0-cells -> ch0, line -> ch2, square -> ch8;
pad cells get sentinel 255 which matches nothing (all channels <=0).
f16 intermediates keep the (1,10,30,30) hidden tensor cheap; weights verified
exact in f16 (margin ~1.2 absorbs rounding).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task023.onnx"
TASK = 23


def build():
    net = np.load("/tmp/net.npz")
    W1 = net["W1"].astype(np.float16)  # (49,H)
    b1 = net["b1"].astype(np.float16)  # (H,)
    W2 = net["W2"].astype(np.float16)  # (H,1)
    b2 = net["b2"].astype(np.float16)  # (1,)
    H = W1.shape[1]

    K1 = W1.T.reshape(H, 1, 7, 7)           # (out=H,in=1,7,7)
    K2 = W2.T.reshape(1, H, 1, 1)           # (out=1,in=H,1,1)

    init = [
        numpy_helper.from_array(K1, "K1"),
        numpy_helper.from_array(b1.reshape(H), "B1"),
        numpy_helper.from_array(K2, "K2"),
        numpy_helper.from_array(b2.reshape(1), "B2"),
        numpy_helper.from_array(np.array([5], np.int64), "c5"),
        numpy_helper.from_array(np.array([6], np.int64), "c6"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero16"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero32"),
        numpy_helper.from_array(np.array(8, np.uint8), "v8"),
        numpy_helper.from_array(np.array(2, np.uint8), "v2"),
        numpy_helper.from_array(np.array(0, np.uint8), "v0"),
        numpy_helper.from_array(np.array(255, np.uint8), "vS"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # present mask: any input channel set -> in-grid cell
        helper.make_node("ReduceSum", ["input"], ["psum"],
                         axes=[1], keepdims=1),
        helper.make_node("Greater", ["psum", "zero32"], ["present"]),
        # 5-mask channel, to f16
        helper.make_node("Slice", ["input", "c5", "c6", "ax1"], ["m5f"]),
        helper.make_node("Cast", ["m5f"], ["m5"], to=TensorProto.FLOAT16),
        helper.make_node("Greater", ["m5", "zero16"], ["isfive"]),
        # local 2-layer net over 7x7 patch
        helper.make_node("Conv", ["m5", "K1", "B1"], ["h0"], pads=[3, 3, 3, 3]),
        helper.make_node("Relu", ["h0"], ["h"]),
        helper.make_node("Conv", ["h", "K2", "B2"], ["s"]),
        helper.make_node("Greater", ["s", "zero16"], ["is8"]),
        # label map
        helper.make_node("Where", ["is8", "v8", "v2"], ["sqlbl"]),
        helper.make_node("Where", ["isfive", "sqlbl", "v0"], ["fivelbl"]),
        helper.make_node("Where", ["present", "fivelbl", "vS"], ["lbl"]),
        # broadcast to 10 channels
        helper.make_node("Equal", ["lbl", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t023_square_line",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
