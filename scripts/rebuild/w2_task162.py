#!/usr/bin/env python3
"""Task 162 minimal rebuild: fill 3x3 all-zero blocks with color 1.

Rule (verified 266/266 in numpy): grid is fixed 20x20. A 3x3 block of all-zero
cells is "chosen" iff no row-major-EARLIER all-zero 3x3 block overlaps it; every
chosen block is filled with color 1. The "any earlier zero-block overlaps"
formulation (NOT sequential greedy) is exact on all examples and is a single
local correlation, so it maps cleanly to one Conv.

Let Z(r,c)=1 iff the 3x3 block with top-left (r,c) is all-zero (r,c in 0..17).
A block is chosen iff Z(r,c)=1 AND no Z(r2,c2)=1 with (r2,c2) strictly earlier
in row-major order and within the overlap window |dr|<=2,|dc|<=2.  Fold the
self-gate and the earlier-count into ONE 5x5 conv kernel Kc:
  Kc center (+13), each earlier overlap tap (-1) ->
  s = 13*Z - (#earlier overlapping zero-blocks);  chosen = s > 12.5.
(13 > 12 = max possible earlier-tap count, so chosen fires iff Z=1 and count=0.)

Graph (opset 12):
  cnt   = Conv(input, K1(1,10,3,3) ch1-9 ones)        (1,1,28,28) f32  nonzero count/block
  cntS  = Slice(cnt -> 18x18)                          (1,1,18,18) f32  valid top-lefts
  Zb    = Less(cntS, 0.5)                              (1,1,18,18) bool all-zero block
  Zf    = Cast(Zb, fp16)
  s     = Conv(Zf, Kc(1,1,5,5), pads=2)               (1,1,18,18) fp16
  chb   = Greater(s, 12.5)                             (1,1,18,18) bool chosen top-left
  chf   = Cast(chb, fp16)
  Md    = ConvTranspose(chf, ones(1,1,3,3))           (1,1,20,20) fp16 dilate->fill
  Mb    = Greater(Md, 0.5)                             (1,1,20,20) bool
  Mp    = Pad(Mb -> 30x30, value=False)               (1,1,30,30) bool
  out   = Where(Mp, e1(1,10,1,1), input)              (1,10,30,30) bool  FREE output
Input never contains color 1, so e1 = [0,1,0..0] paints fill cells to channel 1
and turns off the original channel; outside grid Mp=0,input=0 -> all <=0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task162.onnx"
TASK = 162


def build():
    K1 = np.zeros((1, 10, 3, 3), np.float32)
    K1[0, 1:, :, :] = 1.0  # count nonzero (colored) cells per 3x3 block

    Kc = np.zeros((1, 1, 5, 5), np.float32)
    Kc[0, 0, 2, 2] = 13.0
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if dr < 0 or (dr == 0 and dc < 0):  # row-major earlier within window
                Kc[0, 0, dr + 2, dc + 2] = -1.0

    Kones = np.ones((1, 1, 3, 3), np.float16)  # 3x3 dilation (fill) kernel

    e1 = np.zeros((1, 10, 1, 1), np.float32)
    e1[0, 1, 0, 0] = 1.0

    init = [
        numpy_helper.from_array(K1, "K1"),
        numpy_helper.from_array(Kc.astype(np.float16), "Kc"),
        numpy_helper.from_array(Kones, "Kones"),
        numpy_helper.from_array(e1, "e1"),
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "ss"),
        numpy_helper.from_array(np.array([1, 1, 18, 18], np.int64), "se"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(12.5, np.float16), "twelve5"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half16"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 10, 10], np.int64), "pads"),
        numpy_helper.from_array(np.array(0.0, np.float16), "padval"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "K1"], ["cnt"], kernel_shape=[3, 3]),
        helper.make_node("Slice", ["cnt", "ss", "se"], ["cntS"]),
        helper.make_node("Less", ["cntS", "half"], ["Zb"]),
        helper.make_node("Cast", ["Zb"], ["Zf"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["Zf", "Kc"], ["s"],
                         kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
        helper.make_node("Greater", ["s", "twelve5"], ["chb"]),
        helper.make_node("Cast", ["chb"], ["chf"], to=TensorProto.FLOAT16),
        helper.make_node("ConvTranspose", ["chf", "Kones"], ["Md"],
                         kernel_shape=[3, 3]),
        helper.make_node("Pad", ["Md", "pads", "padval"], ["Mdp"]),
        helper.make_node("Greater", ["Mdp", "half16"], ["Mp"]),
        helper.make_node("Where", ["Mp", "e1", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t162_fill3x3",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
