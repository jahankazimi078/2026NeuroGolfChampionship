#!/usr/bin/env python3
"""Task 091 minimal rebuild: crop the two-5-rail rectangle, translate to top-left.

Rule (verified 266/266 in numpy on train+test+arc-gen): the input always
contains exactly two vertical "rails" of color-5 (columns that contain 5s),
capped top and bottom by color-8 corner dots, forming a rectangle frame with
arbitrary 8/5 noise inside and discardable 8 noise outside. The output is the
crop of that rectangle's bounding box, placed at the top-left:
  rows = (first 5-row - 1) .. (last 5-row + 1)
  cols = (first 5-col)     .. (last 5-col)
keeping everything inside (interior noise preserved), dropping everything else.
Colors are always {0, 5, 8}; content fits in a 15x15 frame (input <= 15x15).

Graph (opset 12). Only channels 5..8 are carried (colors are {0,5,8}); the
background channel 0 of the output is reconstructed as "inside bbox and neither
5 nor 8", and the remaining channels are filled with an always-empty plane, so
all spatial tensors stay (1,4,15,15) -> tiny. Translation is by runtime delta
via two Gathers in the 15-frame; channels are scattered to their output
positions with a final channel-axis Gather (so no big zero constants).
  sl   = Slice(input, ch 5:9, rows 0:15, cols 0:15)  (1,4,15,15) f32  [planes 5,6,7,8]
  b    = Greater(sl, 0)                                (1,4,15,15) bool
  ch5  = Cast(Slice(b, plane 0:1), fp16)               (1,1,15,15)
  row_any=ReduceMax(ch5,ax3); col_any=ReduceMax(ch5,ax2)        -> (15,)
  rmin5=ArgMax, rmax5=14-ArgMax(reversed); same for cols
  r0=rmin5-1, c0=cmin5 ; h=rmax5-rmin5+3, w=cmax5-cmin5+1
  ridx=min(r0+[0..14],14) ; cidx=min(c0+[0..14],14)    (max USED index 14)
  g    = Gather(Gather(b,ridx,ax2),cidx,ax3)           (1,4,15,15) bool (translated)
  m2d  = (off<h) outer (off<w)                          (1,1,15,15) bool
  g5=g[0]&m2d ; g8=g[3]&m2d ; gz=g[1]&m2d(empty) ; g0=m2d & ~g[0] & ~g[3]
  S    = Concat([g0,g5,g8,gz], axis=1)                 (1,4,15,15) bool
  out10= Gather(S, [0,3,3,3,3,1,3,3,2,3], axis=1)      (1,10,15,15) bool
  out  = Pad(Cast(out10,uint8))                        (1,10,30,30) uint8 (FREE)
Channel c fires iff translated cell was color c and inside the h x w bbox; pad
region / out-of-bbox cells are 0 so all channels <=0 there.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task091.onnx"
TASK = 91
F = 15  # working frame size (content fits in 15x15)


def build():
    off = np.arange(F, dtype=np.int64)
    rev = off[::-1].copy()
    # output channel -> source plane: g0(0) g5(1) g8(2) zero(3)
    chmap = np.array([0, 3, 3, 3, 3, 1, 3, 3, 2, 3], np.int64)
    init = [
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "s5_s"),
        numpy_helper.from_array(np.array([6, F, F], np.int64), "s5_e"),
        numpy_helper.from_array(np.array([8, 0, 0], np.int64), "s8_s"),
        numpy_helper.from_array(np.array([9, F, F], np.int64), "s8_e"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_ax"),
        numpy_helper.from_array(np.array([0], np.int64), "p0"),
        numpy_helper.from_array(np.array([1], np.int64), "p1"),
        numpy_helper.from_array(np.array([2], np.int64), "p2"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(off, "off"),
        numpy_helper.from_array(rev, "rev"),
        numpy_helper.from_array(np.array(1, np.int64), "one"),
        numpy_helper.from_array(np.array(F - 1, np.int64), "Fm1"),
        numpy_helper.from_array(np.array(F - 1, np.int64), "clip"),
        numpy_helper.from_array(np.array(3, np.int64), "three"),
        numpy_helper.from_array(np.array([F], np.int64), "shpF"),
        numpy_helper.from_array(np.array([1, 1, F, 1], np.int64), "shp_F1"),
        numpy_helper.from_array(np.array([1, 1, 1, F], np.int64), "shp_1F"),
        numpy_helper.from_array(chmap, "chmap"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - F, 30 - F], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "zu8"),
    ]
    nodes = [
        # crop fp32 input to colors 5 and 8 in the 15x15 frame, binarize, stack
        helper.make_node("Slice", ["input", "s5_s", "s5_e", "sl_ax"], ["sl5"]),
        helper.make_node("Slice", ["input", "s8_s", "s8_e", "sl_ax"], ["sl8"]),
        helper.make_node("Greater", ["sl5", "zerof"], ["b5"]),  # (1,1,15,15)
        helper.make_node("Greater", ["sl8", "zerof"], ["b8"]),
        helper.make_node("Concat", ["b5", "b8"], ["b"], axis=1),  # (1,2,15,15)
        # channel-5 presence plane, cast fp16 for ReduceMax
        helper.make_node("Cast", ["sl5"], ["ch5"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceMax", ["ch5"], ["row_any4"], axes=[3],
                         keepdims=0),
        helper.make_node("ReduceMax", ["ch5"], ["col_any4"], axes=[2],
                         keepdims=0),
        helper.make_node("Reshape", ["row_any4", "shpF"], ["row15"]),
        helper.make_node("Reshape", ["col_any4", "shpF"], ["col15"]),
        helper.make_node("ArgMax", ["row15"], ["rmin5"], axis=0, keepdims=0),
        helper.make_node("ArgMax", ["col15"], ["cmin5"], axis=0, keepdims=0),
        helper.make_node("Gather", ["row15", "rev"], ["row15r"], axis=0),
        helper.make_node("Gather", ["col15", "rev"], ["col15r"], axis=0),
        helper.make_node("ArgMax", ["row15r"], ["rmaxr"], axis=0, keepdims=0),
        helper.make_node("ArgMax", ["col15r"], ["cmaxr"], axis=0, keepdims=0),
        helper.make_node("Sub", ["Fm1", "rmaxr"], ["rmax5"]),
        helper.make_node("Sub", ["Fm1", "cmaxr"], ["cmax5"]),
        helper.make_node("Sub", ["rmin5", "one"], ["r0"]),
        helper.make_node("Add", ["off", "r0"], ["ridx0"]),
        helper.make_node("Add", ["off", "cmin5"], ["cidx0"]),
        helper.make_node("Min", ["ridx0", "clip"], ["ridx"]),
        helper.make_node("Min", ["cidx0", "clip"], ["cidx"]),
        helper.make_node("Gather", ["b", "ridx"], ["g1"], axis=2),
        helper.make_node("Gather", ["g1", "cidx"], ["g"], axis=3),  # (1,4,15,15)
        # output bbox size and 2D keep mask
        helper.make_node("Sub", ["rmax5", "rmin5"], ["dr"]),
        helper.make_node("Sub", ["cmax5", "cmin5"], ["dc"]),
        helper.make_node("Add", ["dr", "three"], ["h"]),
        helper.make_node("Add", ["dc", "one"], ["w"]),
        helper.make_node("Less", ["off", "h"], ["rmask"]),
        helper.make_node("Less", ["off", "w"], ["cmask"]),
        helper.make_node("Reshape", ["rmask", "shp_F1"], ["rmaskc"]),  # 1,1,15,1
        helper.make_node("Reshape", ["cmask", "shp_1F"], ["cmaskc"]),  # 1,1,1,15
        helper.make_node("And", ["rmaskc", "cmaskc"], ["m2d"]),  # (1,1,15,15)
        # per-color masked planes (g plane0=ch5, plane1=ch8)
        helper.make_node("Slice", ["g", "p0", "p1", "ax1"], ["gp5"]),  # plane0
        helper.make_node("Slice", ["g", "p1", "p2", "ax1"], ["gp8"]),  # plane1
        helper.make_node("And", ["gp5", "m2d"], ["g5"]),
        helper.make_node("And", ["gp8", "m2d"], ["g8"]),
        # background ch0 = inside bbox and not 5 and not 8
        helper.make_node("Not", ["gp5"], ["ngp5"]),
        helper.make_node("Not", ["gp8"], ["ngp8"]),
        helper.make_node("And", ["m2d", "ngp5"], ["mn5"]),
        helper.make_node("And", ["mn5", "ngp8"], ["g0"]),
        # empty plane (always false): g5 AND NOT g5 -> (1,1,15,15) all-false
        helper.make_node("And", ["gp5", "ngp5"], ["gz"]),
        # assemble source planes [g0,g5,g8,gz], cast small, scatter to 10 chans
        helper.make_node("Concat", ["g0", "g5", "g8", "gz"], ["S"], axis=1),
        helper.make_node("Cast", ["S"], ["Su8"], to=TensorProto.UINT8),  # 1,4
        helper.make_node("Gather", ["Su8", "chmap"], ["out10"], axis=1),
        helper.make_node("Pad", ["out10", "pads", "zu8"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t091_crop_translate",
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
