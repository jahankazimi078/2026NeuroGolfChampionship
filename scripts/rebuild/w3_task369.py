#!/usr/bin/env python3
"""Task 369 minimal rebuild: recolor 0-components by size (local conv formula).

Rule (verified 265/265 in numpy on train+test+arc-gen): inputs are 10x10 grids
of colors {0,5} only; 5 is background (kept as 5).  The 4-connected components of
0s have size <= 3 and are recolored by size: size-1 -> 3, size-2 -> 2, size-3 -> 1.

Local formula (no BFS needed because max size is 3): for a 0-cell let
  deg = number of 4-connected 0-neighbours (excl. self)   (Conv cross kernel)
  m   = max of (deg*z) over the cell and its 4 cross neighbours  (MaxPool 1x3 / 3x1)
  s   = deg + m
  color = clip(4 - s, 1, 3) = clip(4 - deg - m, 1, 3)
which gives  size1: deg0,m0 -> 3 ; size2: deg1,m1 -> 2 ; size3-end: deg1,m2 -> 1 ;
size3-mid: deg2,m2 -> 1.  Verified exact on all (deg,size) classes present.

Because the 10x10 region is entirely filled (every cell is 0 or 5), inside the
slice  L = where(z, color, 5)  with no extra present-mask.  Pad to 30x30 with a
sentinel that matches no channel, then Equal against arange(10) -> one-hot output
(channel 0 never fires; outside grid all-false).

Graph (opset 12), all intermediates at 10x10 (100 elems) in fp32 or uint8:
  z    = Slice(input, ch0, 10x10)         (1,1,10,10) f32
  deg  = Conv(z, cross)                    (1,1,10,10) f32
  dz   = Mul(deg, z)                       (1,1,10,10) f32
  mh   = MaxPool(dz, 1x3)                  (1,1,10,10) f32
  mv   = MaxPool(dz, 3x1)                  (1,1,10,10) f32
  m    = Max(mh, mv)                       (1,1,10,10) f32
  col  = Clip(Sub(4, Add(deg,m)), 1, 3) folded as: t=Add(deg,m); col=Clip(four-? )
         implemented: dm=Add(deg,m); fm=Sub(four,dm); col=Clip(fm,1,3)
  L    = Where(zb, col, five)              (1,1,10,10) f32  (zb = Cast z->bool)
  L8   = Cast(L -> uint8)                  (1,1,10,10) u8
  Lp   = Pad(L8, sentinel 200)             (1,1,30,30) u8
  out  = Equal(Lp, arange(10))             (1,10,30,30) bool  (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task369.onnx"
TASK = 369


def build():
    f16 = TensorProto.FLOAT16
    # cross kernel: sums 4-connected neighbours, excludes centre
    cross = np.array([[[[0, 1, 0],
                        [1, 0, 1],
                        [0, 1, 0]]]], np.float16)  # (1,1,3,3)
    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([1, 10, 10], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(cross, "cross"),
        numpy_helper.from_array(np.array(4.0, np.float16), "four"),
        numpy_helper.from_array(np.array(1.0, np.float16), "lo"),
        numpy_helper.from_array(np.array(3.0, np.float16), "hi"),
        numpy_helper.from_array(np.array(5.0, np.float16), "five"),
        # pad L8 (1,1,10,10) -> (1,1,30,30), top-left anchored, sentinel 200
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(200, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["z32"]),
        helper.make_node("Cast", ["z32"], ["z"], to=f16),
        helper.make_node("Conv", ["z", "cross"], ["deg"], pads=[1, 1, 1, 1]),
        helper.make_node("Mul", ["deg", "z"], ["dz"]),
        helper.make_node("MaxPool", ["dz"], ["mh"],
                         kernel_shape=[1, 3], pads=[0, 1, 0, 1]),
        helper.make_node("MaxPool", ["dz"], ["mv"],
                         kernel_shape=[3, 1], pads=[1, 0, 1, 0]),
        helper.make_node("Max", ["mh", "mv"], ["m"]),
        helper.make_node("Add", ["deg", "m"], ["dm"]),
        helper.make_node("Sub", ["four", "dm"], ["fm"]),
        helper.make_node("Clip", ["fm", "lo", "hi"], ["col"]),
        helper.make_node("Cast", ["z"], ["zb"], to=TensorProto.BOOL),
        helper.make_node("Where", ["zb", "col", "five"], ["L"]),
        helper.make_node("Cast", ["L"], ["L8"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["L8", "pads", "sent"], ["Lp"]),
        helper.make_node("Equal", ["Lp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t369_recolor_by_size",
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
