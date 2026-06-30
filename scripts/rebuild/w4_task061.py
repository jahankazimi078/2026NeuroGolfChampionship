#!/usr/bin/env python3
"""Task 061 minimal rebuild: repair a corrupted multiplication-table grid.

Rule (verified 267/267 in numpy): every grid is 18x18 and is the modular
multiplication table output[r,c] = ((r*c) mod p) + 1, where p = the maximum
color value present (= number of distinct colors). The input has some cells
zeroed out (holes); since the whole grid is determined by the single scalar
p = max(input color), we ignore the holes entirely and regenerate the table.

Graph (opset 12):
  cval  = Conv(input, W=[0,1,..,9])      (1,1,30,30) f32  per-cell color value
  p     = ReduceMax(cval)                ()          f32  = period p
  pi    = Cast(p -> int64)               ()          i64
  m     = Mod(RC, pi)                     (1,1,30,30) i64  RC[r,c]=r*c constant
  chan  = Add(m, A)                       (1,1,30,30) i64  A = 1 in grid, +50 outside
  out   = Equal(chan, ARANGE)            (1,10,30,30) bool (FREE output)
Channel k fires iff k == (r*c mod p)+1 inside the 18x18 grid; outside the grid
A adds 50 so chan in 50.. never matches any of 0..9 -> all channels <=0 (pad).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task061.onnx"
TASK = 61
GRID = 18


def build():
    # RC[r,c] = r*c on the 18x18 grid, shape (1,1,18,18)
    r = np.arange(GRID, dtype=np.int32).reshape(GRID, 1)
    c = np.arange(GRID, dtype=np.int32).reshape(1, GRID)
    RC = (r * c).reshape(1, 1, GRID, GRID)
    # output channel k = color = (r*c mod p)+1, so channel k fires iff m == k-1.
    # ARANGE[k] = k-1; channel 0 uses 255 (never matches m in 0..8).
    ARANGE = np.array([255, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                      dtype=np.uint8).reshape(1, 10, 1, 1)
    # pad the 18x18 grid to 30x30 with sentinel 99 (never matches 0..9)
    pads = np.array([0, 0, 0, 0, 0, 0, 30 - GRID, 30 - GRID], dtype=np.int64)
    sent = np.array(99, dtype=np.uint8)
    # per-channel index weights to recover the max color present
    CH = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(CH, "CH"),
        numpy_helper.from_array(RC, "RC"),
        numpy_helper.from_array(ARANGE, "ARANGE"),
        numpy_helper.from_array(pads, "pads"),
        numpy_helper.from_array(sent, "sent"),
    ]
    nodes = [
        # presence[k] = does color k appear anywhere -> max over spatial
        helper.make_node("ReduceMax", ["input"], ["pres"],
                         axes=[2, 3], keepdims=1),
        helper.make_node("Mul", ["pres", "CH"], ["cval"]),
        helper.make_node("ReduceMax", ["cval"], ["p"], keepdims=0),
        helper.make_node("Cast", ["p"], ["pi"], to=TensorProto.INT32),
        helper.make_node("Mod", ["RC", "pi"], ["m"]),
        helper.make_node("Cast", ["m"], ["chan8"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["chan8", "pads", "sent"], ["chanp"]),
        helper.make_node("Equal", ["chanp", "ARANGE"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t061_multable",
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
