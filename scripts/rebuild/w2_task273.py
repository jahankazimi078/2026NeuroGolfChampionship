#!/usr/bin/env python3
"""Task 273 minimal rebuild: quadrant-fill.

Rule (verified 266/266 in numpy): 10x10 grid, colors {0,2,4}. A background (0)
cell is recolored to 2 iff there is at least one 4 strictly in EACH of its four
open quadrants (up-left, up-right, down-left, down-right). 4 cells are kept and
the filled-2 region never overlaps a 4, so the output is a disjoint overlay:
  ch4 fires where x4>0 ; ch2 fires where fill ; ch0 fires elsewhere in-grid.

Graph (opset 13), all fp16 / bool intermediates:
  x4f = Slice(input ch4, 0:10, 0:10)      (1,1,10,10) f32   the 4-indicator plane
  x4  = Cast(x4f -> f16)                   (1,1,10,10) f16
  -- separable strict prefix-sum of x4 via fixed FIR convs (exclusive windows) --
  ab  = Conv(x4 , Wvf[1,1,19,1]) pads(9,0) (1,1,10,10) f16   count of 4s strictly above
  be  = Conv(x4 , Wvr[1,1,19,1]) pads(9,0)                    count strictly below
  tl  = Conv(ab , Whf[1,1,1,19]) pads(0,9)                    UL quadrant count
  tr  = Conv(ab , Whr[1,1,1,19]) pads(0,9)                    UR quadrant count
  bl  = Conv(be , Whf) ; br = Conv(be , Whr)                  DL / DR quadrant count
  mn  = Min(tl,tr,bl,br)                    (1,1,10,10) f16   >0 iff all 4 quadrants hit
  fill= Greater(mn, 0)                      bool             cells to recolor to 2
  -- disjoint one-hot overlay, then Pad to 30x30 (output tensor is free) --
  g4   = Greater(x4, 0)                                   ch4 mask (bool)
  color= Where(g4, 4u8, Where(fill, 2u8, 0u8))  (1,1,10,10) uint8 in {0,2,4}
  y5   = Equal(color, classv[1,5,1,1])          (1,5,10,10) bool  (ch0..ch4)
  out  = Pad(y5, +5 channels +20 H/W, False)    (1,10,30,30) bool  (free)
classv = [0, 255, 2, 255, 4]: ch0<-0(bg), ch2<-2(fill), ch4<-4(keep); the two
in-between channels match sentinel 255 (never occurs) so they never fire, and
the channel-axis Pad supplies false channels 5..9 -- no false-plane constant.

Vertical FIR taps i=0..8 (offsets -9..-1) give the STRICT upper prefix; taps
i=10..18 (offsets +1..+9) the strict lower prefix; horizontal kernels are the
same windows along width. Kernels are tiny (4*19 = 76 elements), so the model is
dominated by a handful of fp16 10x10 intermediates -> cost ~= 3.3k << 5937.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task273.onnx"
TASK = 273
N = 10            # grid side
K = N             # FIR length 10: reach 9 with an asymmetric pad
C = N - 1         # 9


def _vk(rev):
    # strict-above kernel: taps 0..8 = 1 (pads top=9,bottom=0)
    # strict-below kernel: taps 1..9 = 1 (pads top=0,bottom=9)
    w = np.zeros((1, 1, K, 1), np.float16)
    rng = range(1, K) if rev else range(0, K - 1)
    for i in rng:
        w[0, 0, i, 0] = 1
    return w


def _hk(rev):
    w = np.zeros((1, 1, 1, K), np.float16)
    rng = range(1, K) if rev else range(0, K - 1)
    for j in rng:
        w[0, 0, 0, j] = 1
    return w


def build():
    init = [
        numpy_helper.from_array(np.array([4, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([5, N, N], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(_vk(False), "Wvf"),
        numpy_helper.from_array(_vk(True), "Wvr"),
        numpy_helper.from_array(_hk(False), "Whf"),
        numpy_helper.from_array(_hk(True), "Whr"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zc"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(2, np.uint8), "u2"),
        numpy_helper.from_array(np.array(4, np.uint8), "u4"),
        numpy_helper.from_array(
            np.array([0, 255, 2, 255, 4], np.uint8).reshape(1, 5, 1, 1),
            "classv"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 10 - 5, 30 - N, 30 - N], np.int64),
            "pad30"),
        numpy_helper.from_array(np.array(False), "padfalse"),
    ]
    # K=10 asymmetric pads: forward kernel looks "before" (pad before=9),
    # reverse kernel looks "after" (pad after=9). [top, left, bottom, right]
    vpf = [C, 0, 0, 0]   # vertical strict-above
    vpr = [0, 0, C, 0]   # vertical strict-below
    hpf = [0, C, 0, 0]   # horizontal strict-left
    hpr = [0, 0, 0, C]   # horizontal strict-right
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["x4f"]),
        helper.make_node("Cast", ["x4f"], ["x4"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["x4", "Wvf"], ["ab"],
                         pads=vpf, kernel_shape=[K, 1]),
        helper.make_node("Conv", ["x4", "Wvr"], ["be"],
                         pads=vpr, kernel_shape=[K, 1]),
        helper.make_node("Conv", ["ab", "Whf"], ["tl"],
                         pads=hpf, kernel_shape=[1, K]),
        helper.make_node("Conv", ["ab", "Whr"], ["tr"],
                         pads=hpr, kernel_shape=[1, K]),
        helper.make_node("Conv", ["be", "Whf"], ["bl"],
                         pads=hpf, kernel_shape=[1, K]),
        helper.make_node("Conv", ["be", "Whr"], ["br"],
                         pads=hpr, kernel_shape=[1, K]),
        helper.make_node("Min", ["tl", "tr", "bl", "br"], ["mn"]),
        helper.make_node("Greater", ["mn", "zc"], ["fill"]),
        helper.make_node("Greater", ["x4", "zc"], ["g4"]),
        helper.make_node("Where", ["fill", "u2", "u0"], ["c2"]),
        helper.make_node("Where", ["g4", "u4", "c2"], ["color"]),
        helper.make_node("Equal", ["color", "classv"], ["y5"]),
        helper.make_node("Pad", ["y5", "pad30", "padfalse"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t273_qfill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


if __name__ == "__main__":
    import os
    os.makedirs(f"{ROOT}/data/processed/rebuild_w2", exist_ok=True)
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={points}")
