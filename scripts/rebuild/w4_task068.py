#!/usr/bin/env python3
"""Task 068 minimal rebuild: frame the unique-color cell.

Rule (verified 266/266 in numpy): exactly one color (1-9) occurs exactly once in
the 10x10 input. Output is a 3x3 frame centered on that cell -- the 8 border
cells are color 2 and the center keeps its original color; everything else 0.

Graph (opset 12). The unique color is found as a scalar from the per-channel
counts; its one-hot plane (selected with Gather on the channel axis) is exactly
the unique-cell mask, so no full-channel spatial product is ever materialised.
All spatial work is on the 10x10 grid (every example is 10x10).

  cnt   = ReduceSum(input, axes=[0,2,3])    (10,) f32     per-color count
  eq1   = Equal(cnt, 1.0)                    (10,) bool    the unique color
  eq1i  = Cast(eq1 -> int64)
  prod  = Mul(eq1i, arange10)                (10,) i64
  col   = ReduceSum(prod, axes=[0], kd=1)    (1,)  i64     the unique color value
  U30   = Gather(input, col, axis=1)         (1,1,30,30)   unique-color plane
  U     = Slice(U30, 10x10)                  (1,1,10,10)   unique cell mask
  Ub    = Greater(U, 0)                       bool
  box   = Conv(U, ones3x3, pad=1)            (1,1,10,10)   3x3 dilation
  boxb  = Greater(box, 0)                     bool
  col8  = Cast(col -> uint8)                  (1,)
  inner = Where(Ub,   col8, two)             (1,1,10,10) u8 center=col else 2
  boxed = Where(boxb, inner, zero8)                         outside box -> 0
  M     = Pad(boxed, [.,20,20], 255)         (1,1,30,30) u8 grid 10x10, pad 255
  output= Equal(M, range(10))                (1,10,30,30) bool  FREE output

channel c fires iff M==c: bg 0->ch0, frame 2->ch2, center col->ch(col),
pad 255 matches nothing. If the unique color is 2 the whole 3x3 is ch2 (correct).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task068.onnx"
TASK = 68


def build():
    init = [
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero_f"),
        numpy_helper.from_array(np.arange(10, dtype=np.int32), "arange10"),
        numpy_helper.from_array(np.ones((1, 1, 3, 3), np.float32), "ones3"),
        numpy_helper.from_array(np.array(2, np.uint8), "two"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero8"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "sl_s"),
        numpy_helper.from_array(np.array([10, 10], np.int64), "sl_e"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "sl_ax"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads30"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("Equal", ["cnt", "one"], ["eq1"]),
        helper.make_node("Cast", ["eq1"], ["eq1i"], to=TensorProto.INT32),
        helper.make_node("Mul", ["eq1i", "arange10"], ["prod"]),
        helper.make_node("ReduceSum", ["prod"], ["col"],
                         axes=[0], keepdims=1),
        helper.make_node("Gather", ["input", "col"], ["U30"], axis=1),
        helper.make_node("Slice", ["U30", "sl_s", "sl_e", "sl_ax"], ["U"]),
        helper.make_node("Greater", ["U", "zero_f"], ["Ub"]),
        helper.make_node("Conv", ["U", "ones3"], ["box"], pads=[1, 1, 1, 1]),
        helper.make_node("Greater", ["box", "zero_f"], ["boxb"]),
        helper.make_node("Cast", ["col"], ["col8"], to=TensorProto.UINT8),
        helper.make_node("Where", ["Ub", "col8", "two"], ["inner"]),
        helper.make_node("Where", ["boxb", "inner", "zero8"], ["boxed"]),
        helper.make_node("Pad", ["boxed", "pads30", "sent"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t068_frame_unique",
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
