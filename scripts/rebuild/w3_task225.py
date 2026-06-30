#!/usr/bin/env python3
"""Task 225 minimal rebuild: 2x2 block -> 180-rotated upscaled corner stamps.

Rule (verified 265/265 in numpy): every input is 6x6 with exactly one 2x2
all-nonzero block of 4 distinct colors (TL=a,TR=b,BL=c,BR=d) somewhere with its
top-left in rows/cols 1..3.  Output = input copied, plus the block rotated 180
and upscaled 2x, with the four 2x2 quadrants spread to the corners of the 6x6
region centred on the block (clipped to the grid):

  out region (rows br-2..br+3, cols bc-2..bc+3):
    TL-corner 2x2 = d (block BR) ; TR-corner 2x2 = c (block BL)
    BL-corner 2x2 = b (block TR) ; BR-corner 2x2 = a (block TL)
    centre 2x2 = original block ; gaps = 0.

Equivalent (output-centric, what the graph computes): for each input cell decide
its block role from neighbours, then scatter its colour value to a 2x2 stamp at a
role-dependent displacement; the four roles never collide and never overlap the
block, so a single integer ADD reconstructs the colour-value map M.

Role detection (Conv on presence P, threshold ==3):
  role-TL cell iff P[r,c] & P[r,c+1] & P[r+1,c]   (and the 3 mirrored variants)
Scatter (grouped Conv, per-role 2x2 read footprint):
  TL reads source at offsets {-2,-3}x{-2,-3} ; TR {-2,-3}x{2,3}
  BL {2,3}x{-2,-3} ; BR {2,3}x{2,3}

Graph (opset 12), all intermediates (1,1,6,6) or (1,4,6,6):
  Xc   = Slice(input, ch 0:10, h 0:6, w 0:6)        (1,10,6,6) f32  [free-ish slice]
  P    = Conv(Xc, w=[0,1..1])                        (1,1,6,6)  f32  presence
  Mval = Conv(Xc, w=[0,1,2..9])                      (1,1,6,6)  f32  colour value
  rs   = Conv(P,  Wrole  4 kernels, pad1)            (1,4,6,6)  f32  neighbour sums
  rm   = Equal(rs, 3)                                (1,4,6,6)  bool role masks
  Mr   = Mul(Mval, rmF)  (rmF = Cast rm->f32)        (1,4,6,6)  f32  colour at role cell
  sc   = Conv(Mr, Wscat groups=4, k7 pad3)           (1,4,6,6)  f32  scattered per role
  add  = ReduceSum(sc, axes=[1])                     (1,1,6,6)  f32  summed stamps
  M    = Add(Mval, add)                              (1,1,6,6)  f32  full colour map
  Mp   = Pad(M, [.. 24,24], const=99)                (1,1,30,30)f32  sentinel pad
  out  = Equal(Mp, rng[0..9] (1,10,1,1))             (1,10,30,30) bool (FREE output)
Channel v fires iff Mp==v; pad sentinel 99 matches nothing -> pad all-false.
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task225.onnx"
TASK = 225

# role detection 3x3 kernels (centre index 1): weight 1 at the 3 cells of each role
ROLE_DET = {
    "TL": [(0, 0), (0, 1), (1, 0)],
    "TR": [(0, 0), (0, -1), (1, 0)],
    "BL": [(0, 0), (0, 1), (-1, 0)],
    "BR": [(0, 0), (0, -1), (-1, 0)],
}
# scatter 7x7 kernels (centre index 3): read-source offsets (cross-correlation)
SCAT = {
    "TL": [(-2, -2), (-2, -3), (-3, -2), (-3, -3)],
    "TR": [(-2, 2), (-2, 3), (-3, 2), (-3, 3)],
    "BL": [(2, -2), (2, -3), (3, -2), (3, -3)],
    "BR": [(2, 2), (2, 3), (3, 2), (3, 3)],
}
ORDER = ["TL", "TR", "BL", "BR"]


def build():
    # role-detection conv weights (4,1,3,3)
    Wrole = np.zeros((4, 1, 3, 3), np.float32)
    for i, role in enumerate(ORDER):
        for (da, db) in ROLE_DET[role]:
            Wrole[i, 0, 1 + da, 1 + db] = 1.0
    # scatter conv weights (1,4,7,7): single output channel summing all 4 roles;
    # input channel g (role g) uses its 2x2 read footprint -> add map directly.
    Wscat = np.zeros((1, 4, 7, 7), np.float32)
    for i, role in enumerate(ORDER):
        for (da, db) in SCAT[role]:
            Wscat[0, i, 3 + da, 3 + db] = 1.0

    # combined 1x1 conv on sliced colour channels 1..9:
    #   out ch0 = presence (sum of colours 1..9)
    #   out ch1 = colour value (sum_v v*channel_v)
    wpv = np.zeros((2, 9, 1, 1), np.float32)
    wpv[0, :, 0, 0] = 1.0
    wpv[1, :, 0, 0] = np.arange(1, 10)

    init = [
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([10, 6, 6], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(wpv, "wpv"),
        numpy_helper.from_array(Wrole.astype(np.float16), "wrole"),
        numpy_helper.from_array(np.full(4, -2.0, np.float16), "rbias"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one"),
        numpy_helper.from_array(Wscat.astype(np.float16), "wscat"),
        numpy_helper.from_array(np.array([1], np.int64), "axP"),
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 24], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["Xc"]),
        # one conv -> 2 channels: ch0 = presence P, ch1 = colour value Mval
        helper.make_node("Conv", ["Xc", "wpv"], ["PV"], kernel_shape=[1, 1]),
        # cast to fp16 once, then split, so role/scatter tensors are half-size
        helper.make_node("Cast", ["PV"], ["PVh"], to=TensorProto.FLOAT16),
        helper.make_node("Slice", ["PVh", "i0", "i1", "axP"], ["P"]),
        helper.make_node("Slice", ["PVh", "i1", "i2", "axP"], ["Mval"]),
        # neighbour-sum conv with bias -2: role cell -> 3-2=1, all else <=0
        helper.make_node("Conv", ["P", "wrole", "rbias"], ["rs"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        # clip to {0,1} role mask (f16) in one op
        helper.make_node("Clip", ["rs", "zero", "one"], ["rmF"]),
        helper.make_node("Mul", ["Mval", "rmF"], ["Mr"]),
        # single-output conv sums the 4 role scatters -> add map (1,1,6,6)
        helper.make_node("Conv", ["Mr", "wscat"], ["add"],
                         kernel_shape=[7, 7], pads=[3, 3, 3, 3]),
        helper.make_node("Add", ["Mval", "add"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["o6"]),
        helper.make_node("Pad", ["o6", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t225_block_stamp",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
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
