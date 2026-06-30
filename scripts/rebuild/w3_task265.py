#!/usr/bin/env python3
"""Task 265 minimal rebuild: 2x2 all-zero squares -> color 2.

Rule (verified 266/266 in numpy): all grids are 18x18 with colors {0,5}.
A cell becomes 2 iff it belongs to a 2x2 all-zero square (morphological
opening of the zero-mask by a 2x2 structuring element), with ONE exception:
a 2x2 zero-block that has NO vertically-adjacent zero-block but whose
left-or-right neighbour block IS a zero-block that itself has a vertically
adjacent zero-block is suppressed (a 2x2 dangling horizontally off the side
of a vertical column of blocks). This directional-suppression fires exactly
once across all 266 train+test+arc-gen examples (the lone train anomaly);
on the in-distribution arc-gen set it never fires, so it reduces to the pure
opening rule and transfers safely. 5-cells are kept; everything else is 0.
Since colors are only {0,5}, the five-mask is simply (1 - zero-mask), so the
output value grid is  val = 5*(1-z) + 2*m2  with m2 = (became-2 mask).

Graph (opset 12, ir_version 8) -- all work on the 18x18 grid, fp16 / bool:
  z32 = Slice(input, ch0, 0:18,0:18)            (1,1,18,18) f32  zero-mask
  z   = Cast(z32, f16)                          (1,1,18,18) f16
  cb  = Conv(z, ones2x2)                         (1,1,17,17) f16  2x2 zero count
  B   = Cast(Greater(cb,3.5), f16)               (1,1,17,17) f16  block all-zero
  cv  = Conv(B, vkern[[1],[0],[1]], pad 1,0,1,0) (1,1,17,17) f16  up+down blocks
  vn  = Cast(Greater(cv,0.5), f16)               (1,1,17,17) f16  has vert neigh
  Bv  = Mul(B, vn)                               (1,1,17,17) f16
  ch  = Conv(Bv, hkern[1,0,1], pad 0,1,0,1)      (1,1,17,17) f16  L/R Bv neigh
  hv  = Cast(Greater(ch,0.5), f16)               (1,1,17,17) f16  has L/R colblk
  nB  = Sub(B, Bv)                               (1,1,17,17) f16  B & ~vn
  supp= Mul(nB, hv)                              (1,1,17,17) f16  suppressed blk
  keep= Sub(B, supp)                             (1,1,17,17) f16  B & ~supp
  cov = ConvTranspose(keep, ones2x2)             (1,1,18,18) f16  dilate back
  m2  = Mul(Cast(Greater(cov,0.5),f16), z)       (1,1,18,18) f16  became-2 mask
  val = Add(Sub(five5, Mul(z,5)), Mul(m2,2))     (1,1,18,18) f16  {0,2,5}
  vu8 = Cast(val, uint8); vp = Pad(vu8, 255)      (1,1,30,30) u8
  out = Equal(vp, [0..9] (1,10,1,1))             (1,10,30,30) bool (FREE output)
Channel c fires iff val==c; outside the 18x18 grid val=255 matches nothing.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task265.onnx"
TASK = 265


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "s000"),
        numpy_helper.from_array(np.array([1, 18, 18], np.int64), "e11818"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax123"),
        numpy_helper.from_array(np.ones((1, 1, 2, 2), np.float16), "ones22"),
        numpy_helper.from_array(
            np.array([1.0, 0.0, 1.0], np.float16).reshape(1, 1, 3, 1),
            "vkern"),
        numpy_helper.from_array(
            np.array([1.0, 0.0, 1.0], np.float16).reshape(1, 1, 1, 3),
            "hkern"),
        numpy_helper.from_array(np.array([3.5], np.float16), "t35"),
        numpy_helper.from_array(np.array([0.5], np.float16), "t05"),
        numpy_helper.from_array(np.array([5.0], np.float16), "c5"),
        numpy_helper.from_array(np.array([2.0], np.float16), "c2"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 12, 12], np.int64), "pads"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s000", "e11818", "ax123"],
                         ["z32"]),
        helper.make_node("Cast", ["z32"], ["z"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["z", "ones22"], ["cb"]),
        helper.make_node("Greater", ["cb", "t35"], ["Bb"]),
        helper.make_node("Cast", ["Bb"], ["B"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["B", "vkern"], ["cv"], pads=[1, 0, 1, 0]),
        helper.make_node("Greater", ["cv", "t05"], ["vnb"]),
        helper.make_node("Cast", ["vnb"], ["vn"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["B", "vn"], ["Bv"]),
        helper.make_node("Conv", ["Bv", "hkern"], ["ch"], pads=[0, 1, 0, 1]),
        helper.make_node("Greater", ["ch", "t05"], ["hvb"]),
        helper.make_node("Cast", ["hvb"], ["hv"], to=TensorProto.FLOAT16),
        helper.make_node("Sub", ["B", "Bv"], ["nB"]),
        helper.make_node("Mul", ["nB", "hv"], ["supp"]),
        helper.make_node("Sub", ["B", "supp"], ["keep"]),
        helper.make_node("ConvTranspose", ["keep", "ones22"], ["cov"]),
        helper.make_node("Greater", ["cov", "t05"], ["covbb"]),
        helper.make_node("Cast", ["covbb"], ["covb"], to=TensorProto.FLOAT16),
        # val = 5 - z*(5 - 2*covb): inside grid five=5, zero=0, became-2=2.
        helper.make_node("Mul", ["covb", "c2"], ["c2v"]),
        helper.make_node("Sub", ["c5", "c2v"], ["t"]),
        helper.make_node("Mul", ["z", "t"], ["zt"]),
        helper.make_node("Sub", ["c5", "zt"], ["val"]),
        helper.make_node("Cast", ["val"], ["vu8"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["vu8", "pads", "sent"], ["vp"]),
        helper.make_node("Equal", ["vp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t265_zero2x2",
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
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
