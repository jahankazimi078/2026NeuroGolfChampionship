#!/usr/bin/env python3
"""Task 221 minimal rebuild: count-driven raster tiling of a 3x3 grid.

Rule (verified 267/267 in numpy): every input is 3x3. Let Z = number of zero
cells and N = 9 - Z (number of nonzero cells). The output is (3Z) x (3Z),
viewed as a Z x Z grid of 3x3 blocks. The first N blocks (raster order:
block k -> block-row k//Z, block-col k%Z) are filled with a copy of the input;
the remaining in-grid cells are color 0. Equivalently, with the input tiled
periodically (period 3), output cell (r,c) takes the tiled color iff its block
index (r//3)*Z + (c//3) < N and r,c < 3Z; else 0; pad (r or c >= 3Z) is empty.

Graph (opset 12). Index/color math kept in uint8, masks bool; everything is
shaped (1,1,S,S) so a single Pad lifts to (1,1,30,30) and the final Equal
broadcasts to the (1,10,30,30) bool output (FREE). S=21 (max output, Z=7).
No per-example tables -> transfers to the hidden examples.

  blk  = Slice(input, 0:3, 0:3 on H,W)         (1,10,3,3) f32
  cg   = Conv(blk, chidx 1x1)                   (1,1,3,3)  f32  color grid
  cgu  = Cast(cg -> uint8)                       (1,1,3,3)  u8
  zmsk = Equal(cgu, 0u8)                         (1,1,3,3)  bool zero cells
  Zi   = ReduceSum(Cast(zmsk,u8))                (1,1,1,1)  u8   Z = #zeros
  Ni   = Sub(9u8, Zi)                            (1,1,1,1)  u8   N = 9 - Z
  Lim  = Mul(Zi, 3u8)                            (1,1,1,1)  u8   3Z
  tile = Tile(cgu, (1,1,7,7))                    (1,1,21,21) u8  periodic colors
  kZ   = Mul(BR, Zi)                             (1,1,21,1) u8   BR = r//3
  k    = Add(kZ, BC)                             (1,1,21,21) u8  BC = c//3
  act  = Less(k, Ni)                             (1,1,21,21) bool active block
  rin  = Less(RR, Lim)                           (1,1,21,1) bool r in grid
  cin  = Less(CC, Lim)                           (1,1,1,21) bool c in grid
  ingr = And(rin, cin)                           (1,1,21,21) bool in-grid
  keep = And(act, ingr)                          (1,1,21,21) bool draw color
  m1   = Where(keep, tile, 0u8)                  (1,1,21,21) u8
  M    = Where(ingr, m1, 255u8)                  (1,1,21,21) u8  pad sentinel
  Mp   = Pad(M, [...,9,9], 255u8)                (1,1,30,30) u8
  out  = Equal(Mp, range(0..9) as (1,10,1,1))    (1,10,30,30) bool  FREE
Channel c fires iff M == c; sentinel 255 matches nothing -> pad all-false.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task221.onnx"
TASK = 221
S = 21  # max output side (Z=7 -> 3Z=21)


def build():
    BR = (np.arange(S) // 3).astype(np.float16).reshape(1, 1, S, 1)  # block-row
    BC = (np.arange(S) // 3).astype(np.float16).reshape(1, 1, 1, S)  # block-col
    RR = np.arange(S, dtype=np.float16).reshape(1, 1, S, 1)
    CC = np.arange(S, dtype=np.float16).reshape(1, 1, 1, S)
    chidx = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # Conv weight

    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "s0"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "e3"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(chidx, "chidx"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(9, np.float16), "h9"),
        numpy_helper.from_array(np.array(3, np.float16), "h3"),
        numpy_helper.from_array(np.array([1, 1, 7, 7], np.int64), "reps"),
        numpy_helper.from_array(BR, "BR"),
        numpy_helper.from_array(BC, "BC"),
        numpy_helper.from_array(RR, "RR"),
        numpy_helper.from_array(CC, "CC"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 9, 9], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        helper.make_node("Slice", ["input", "s0", "e3", "ax23"], ["blk"]),
        helper.make_node("Conv", ["blk", "chidx"], ["cg"]),
        helper.make_node("Cast", ["cg"], ["cgu"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["cgu", "u0"], ["zmsk"]),
        helper.make_node("Cast", ["zmsk"], ["zf"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["zf"], ["Zi"], axes=[2, 3], keepdims=1),
        helper.make_node("Sub", ["h9", "Zi"], ["Ni"]),
        helper.make_node("Mul", ["Zi", "h3"], ["Lim"]),
        helper.make_node("Tile", ["cgu", "reps"], ["tile"]),
        helper.make_node("Mul", ["BR", "Zi"], ["kZ"]),
        helper.make_node("Add", ["kZ", "BC"], ["k"]),
        helper.make_node("Less", ["k", "Ni"], ["act"]),
        helper.make_node("Less", ["RR", "Lim"], ["rin"]),
        helper.make_node("Less", ["CC", "Lim"], ["cin"]),
        helper.make_node("And", ["rin", "cin"], ["ingr"]),
        helper.make_node("Where", ["act", "tile", "u0"], ["m1"]),
        helper.make_node("Where", ["ingr", "m1", "sent"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t221_tile",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
