#!/usr/bin/env python3
"""Task 314 minimal rebuild: per-cellpos block-line fill.

Rule (verified 266/266 in numpy over train+test+arc-gen):
  Every input is 8x8: a 3x3 array of 2x2 blocks separated by all-zero rows/cols
  at indices 2 and 5. Background color is always 1. Within each of the 4 cell
  offsets (dr,dc) of the 2x2 block, the 9 block-cells form a 3x3 grid that holds
  at most ONE non-background color. For each such 3x3 grid, any row or column
  containing that color 2+ times is filled completely with it. Every original
  anomaly cell is also kept. Separators stay 0; all other cells stay 1.

Graph (opset 12) operates on the 8x8 region only (sliced from the one-hot input),
using depthwise convs to count, per cell, how many of its 3 block-row / block-col
partners (at column/row offsets {-6,-3,0,3,6}) carry the same color. A cell is
filled iff it is itself the color (A>=1) OR row-count>=2 OR col-count>=2.

  A    = Slice(input[ ,2:10,0:8,0:8])              (1,8,8,8) f32  anomaly chans
  RC   = Conv(A, hk, group=8, pads=0,6,0,6)        (1,8,8,8) f32  row partner sum
  CC   = Conv(A, vk, group=8, pads=6,0,6,0)        (1,8,8,8) f32  col partner sum
  RCr  = Relu(RC - 1)                              (1,8,8,8) f32  >=1 iff RC>=2
  CCr  = Relu(CC - 1)                              (1,8,8,8) f32
  tot  = A + RCr + CCr                             (1,8,8,8) f32
  fill = Min(tot, 1) * valid                       (1,8,8,8) f32  0/1 per chan 2..9
  amax = ReduceMax(fill, axis=1, keepdims)         (1,1,8,8) f32  any anomaly
  bg   = Relu(valid - amax)                        (1,1,8,8) f32  ch1 background
  cat  = Concat([sep, bg, fill], axis=1)           (1,10,8,8) f32 (sep=ch0)
  ob   = Greater(cat, 0.5)                         (1,10,8,8) bool
  out  = Pad(ob, [0,0,0,0,0,0,22,22], False)       (1,10,30,30) bool  (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task314.onnx"
TASK = 314


def build():
    # depthwise kernels: ones at offsets {-6,-3,0,3,6} -> kernel indices 0,3,6,9,12
    hk = np.zeros((8, 1, 1, 13), np.float32)
    hk[:, 0, 0, [0, 3, 6, 9, 12]] = 1.0
    vk = np.zeros((8, 1, 13, 1), np.float32)
    vk[:, 0, [0, 3, 6, 9, 12], 0] = 1.0

    valid = np.ones((1, 1, 8, 8), np.float32)
    valid[:, :, 2, :] = 0
    valid[:, :, 5, :] = 0
    valid[:, :, :, 2] = 0
    valid[:, :, :, 5] = 0
    sep = (1.0 - valid).astype(np.float32)  # ch0: separator cells

    init = [
        numpy_helper.from_array(np.array([0, 2, 0, 0], np.int64), "s0"),
        numpy_helper.from_array(np.array([1, 10, 8, 8], np.int64), "e0"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "ax0"),
        numpy_helper.from_array(hk, "hk"),
        numpy_helper.from_array(vk, "vk"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(1.0, np.float32), "onec"),
        numpy_helper.from_array(valid, "valid"),
        numpy_helper.from_array(sep, "sep"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 22, 22], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padv"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s0", "e0", "ax0"], ["A"]),
        helper.make_node("Conv", ["A", "hk"], ["RC"],
                         group=8, pads=[0, 6, 0, 6], kernel_shape=[1, 13]),
        helper.make_node("Conv", ["A", "vk"], ["CC"],
                         group=8, pads=[6, 0, 6, 0], kernel_shape=[13, 1]),
        helper.make_node("Sub", ["RC", "one"], ["RCm"]),
        helper.make_node("Relu", ["RCm"], ["RCr"]),
        helper.make_node("Sub", ["CC", "one"], ["CCm"]),
        helper.make_node("Relu", ["CCm"], ["CCr"]),
        helper.make_node("Add", ["A", "RCr"], ["t1"]),
        helper.make_node("Add", ["t1", "CCr"], ["tot"]),
        helper.make_node("Min", ["tot", "onec"], ["totc"]),
        helper.make_node("Mul", ["totc", "valid"], ["fill"]),
        helper.make_node("ReduceMax", ["fill"], ["amax"],
                         axes=[1], keepdims=1),
        helper.make_node("Sub", ["valid", "amax"], ["bgm"]),
        helper.make_node("Relu", ["bgm"], ["bg"]),
        helper.make_node("Concat", ["sep", "bg", "fill"], ["cat"], axis=1),
        helper.make_node("Cast", ["cat"], ["catu"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["catu", "pads", "padv"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t314_blockfill",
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
