#!/usr/bin/env python3
"""Task 278 minimal rebuild: ring of 3s around paired 2s.

Rule (verified 265/265 in numpy): a cell that is a 2 AND has at least one
4-adjacent 2 neighbour is "paired". Take the 8-connected (3x3) dilation of all
paired cells; every dilated cell that is NOT itself a 2 is painted color 3.
Isolated 2s (no 4-adjacent 2) are left untouched. Inputs use colors {0,2}
only, grids <= 18x18, so all 3s land within index 0..17.

Graph (opset 12), works on an 18x18 window (grids never exceed 18; all output
3s within index 17). channel 2 = mask of 2s.

  c2    = Slice(input ch2, rows/cols 0:18)        (1,1,18,18) f32  the 2-mask
  nbr   = Conv(c2, cross4, pad1)                   (1,1,18,18) f32  #4-nbr 2s
  pcnt  = Mul(c2, nbr)                             (1,1,18,18) f32  >0 iff paired
  dil   = Conv(pcnt, ones3x3, pad1)               (1,1,18,18) f32  >0 iff in box
  isdil = Greater(dil, 0)                          (1,1,18,18) bool
  is2   = Cast(c2 -> bool)                         (1,1,18,18) bool
  ring  = And(isdil, Not(is2))   [via Less to fuse]                ring cells
  # label map M: 3 on ring, 2 on the 2s, 0 on real bg, 255 (sentinel) on pad
  M     = Where(ring, 3u8, Where(is2, 2u8, bgOrPad))
  Mp    = Pad(M, ...)  -> (1,1,30,30) sentinel padding outside 18x18 window
  out   = Equal(Mp, [0..9](1,10,1,1))             (1,10,30,30) bool  (FREE)

Channel c fires iff Mp==c; sentinel 255 in the pad region matches nothing,
so the pad region stays all-false (required). Real background cells get M=0
so channel 0 fires there (correct).
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task278.onnx"
TASK = 278
N = 18  # window size (grids <= 18x18)


def build():
    cross = np.array([[[[0, 1, 0],
                        [1, 0, 1],
                        [0, 1, 0]]]], np.float16)          # (1,1,3,3)
    ones3 = np.ones((1, 1, 3, 3), np.float16)
    rng = np.array([list(range(10))], np.uint8).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(np.array([0, 2, 0, 0], np.int64), "sl_st"),
        numpy_helper.from_array(np.array([1, 3, N, N], np.int64), "sl_en"),
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "sl_st0"),
        numpy_helper.from_array(np.array([1, 1, N, N], np.int64), "sl_en0"),
        numpy_helper.from_array(cross, "cross"),
        numpy_helper.from_array(ones3, "ones3"),
        numpy_helper.from_array(np.array(0.0, np.float16), "f0"),
        numpy_helper.from_array(np.array(0.5, np.float16), "fhalf"),
        numpy_helper.from_array(np.array(0.5, np.float32), "fhalf32"),
        numpy_helper.from_array(np.array(3, np.uint8), "u3"),
        numpy_helper.from_array(np.array(2, np.uint8), "u2"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        # pad M (1,1,18,18) -> (1,1,30,30): [b0,c0,h0,w0, b1,c1,h1,w1]
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(rng, "rng"),
    ]
    nodes = [
        # channel-2 mask (the 2s) and channel-0 mask (real background),
        # both cropped to the 18x18 window
        helper.make_node("Slice", ["input", "sl_st", "sl_en"], ["c2f"]),
        helper.make_node("Slice", ["input", "sl_st0", "sl_en0"], ["c0"]),
        # work the conv chain in fp16 to halve the dominant intermediates
        helper.make_node("Cast", ["c2f"], ["c2"], to=TensorProto.FLOAT16),
        # count of 4-adjacent 2s
        helper.make_node("Conv", ["c2", "cross"], ["nbr"], pads=[1, 1, 1, 1]),
        # paired indicator (>0 iff a 2 with a 2-neighbour)
        helper.make_node("Mul", ["c2", "nbr"], ["pcnt"]),
        # 3x3 dilation of paired cells
        helper.make_node("Conv", ["pcnt", "ones3"], ["dil"], pads=[1, 1, 1, 1]),
        helper.make_node("Greater", ["dil", "f0"], ["isdil"]),
        # is this cell a 2?  (c2 > 0.5)
        helper.make_node("Greater", ["c2", "fhalf"], ["is2"]),
        # is this a real background cell?  (channel-0 one-hot set)
        helper.make_node("Greater", ["c0", "fhalf32"], ["is0"]),
        # ring = isdil AND is0  (dilated, not a 2, AND a real bg cell ->
        # never leaks into the pad region, which has c0==0)
        helper.make_node("And", ["isdil", "is0"], ["ring"]),
        # background-or-pad: real bg -> 0, pad -> sentinel 255
        helper.make_node("Where", ["is0", "u0", "sent"], ["bgpad"]),
        # M = ring?3 : (is2?2 : bgpad)
        helper.make_node("Where", ["is2", "u2", "bgpad"], ["m0"]),
        helper.make_node("Where", ["ring", "u3", "m0"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t278_ring",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
