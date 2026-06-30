#!/usr/bin/env python3
"""Task 189 minimal rebuild: cross-split quadrant recolor.

Rule (verified 266/266 in numpy): input is always 9x9, split by a full 8-cross
at row r8 in {2,6} and col c8 in {2,6}.  The 6x6 quadrant on the far side of the
cross holds a pattern of 3s; the 2x2 quadrant diagonally opposite holds 4 "key"
colors laid out 2x2.  Output is 6x6: every pattern cell (the 3s) is recolored by
the key color of the 3x3 sub-quadrant it occupies; non-pattern cells stay 0.

  pattern rows = arange(6) + ro,   ro = 3 if r8==2 else 0   (the far 6 rows)
  pattern cols = arange(6) + co,   co = 3 if c8==2 else 0
  key rows (2) = {0,1} if r8==2 else {7,8}                  (the near 2 rows)
  key cols (2) = {0,1} if c8==2 else {7,8}
  out6[R,C] = key[R//3, C//3] if pattern[R,C]!=0 else 0

Strategy: build a single (1,1,9,9) value grid, find r8/c8 by ArgMax of the
8-count per row/col, Gather the 6 far pattern rows+cols (mask), Gather the 2 near
key rows+cols with a 3x-repeat index ([k,k,k,k+1,k+1,k+1]) to upsample the key
2x2 straight to 6x6, blend, one-hot via Equal against [0..9], Pad to 30x30.

Graph (opset 12), tiny intermediates:
  vfull = Conv(input, [0..9] 1x1)        (1,1,30,30) f32 3600B
  g9    = Slice(vfull, 0:9,0:9)          (1,1,9,9)   f32  324B
  is8   = Cast(Equal(g9, 8))             (1,1,9,9)   f32  324B
  rsum  = ReduceSum(is8, ax=3)           (1,1,9,1)        36B
  csum  = ReduceSum(is8, ax=2)           (1,1,1,9)        36B
  r8    = ArgMax(rsum, ax=2)             ()  i64
  c8    = ArgMax(csum, ax=3)             ()  i64
  ro=3*[r8<4], co=3*[c8<4]; kr=7*(1-[r8<4]), kc=7*(1-[c8<4])   scalars
  pat_r = ro + [0,1,2,3,4,5]; pat_c likewise
  key_r = kr + [0,0,0,1,1,1]; key_c likewise
  P  = Gather(Gather(g9,pat_r,2),pat_c,3) (1,1,6,6) f32 144B   pattern (0/3)
  Kf = Gather(Gather(g9,key_r,2),key_c,3) (1,1,6,6) f32 144B   key field
  ov = Mul(Kf, Cast(Greater(P,0)))        (1,1,6,6) f32 144B   blend
  out6 = Equal(ov, [0..9] (1,10,1,1))     (1,10,6,6) bool 360B  one-hot
  output = Pad(out6, ...)                 (1,10,30,30) bool   (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task189.onnx"
TASK = 189


def build():
    Wconv = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # value grid
    init = [
        numpy_helper.from_array(Wconv, "Wconv"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "s00"),
        numpy_helper.from_array(np.array([9, 9], np.int64), "e99"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array(3, np.uint8), "threeu"),
        numpy_helper.from_array(np.array(0, np.uint8), "zerou"),
        numpy_helper.from_array(np.array(4, np.int64), "four"),
        numpy_helper.from_array(np.array(3, np.int64), "three"),
        numpy_helper.from_array(np.array(7, np.int64), "seven"),
        numpy_helper.from_array(np.array(1, np.int64), "one"),
        numpy_helper.from_array(np.array([9], np.int64), "v9"),
        numpy_helper.from_array(np.array([0, 1, 2, 3, 4, 5], np.int64), "pofs"),
        numpy_helper.from_array(np.array([0, 0, 0, 1, 1, 1], np.int64), "kofs"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 24], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s00", "e99", "ax23"], ["xs"]),
        helper.make_node("Conv", ["xs", "Wconv"], ["g9f"]),
        helper.make_node("Cast", ["g9f"], ["g9"], to=TensorProto.UINT8),
        # cross row/col = the all-8 row/col = the max row/col sum of the grid
        helper.make_node("ReduceSum", ["g9f"], ["rsum0"], axes=[1, 3],
                         keepdims=0),
        helper.make_node("ReduceSum", ["g9f"], ["csum0"], axes=[1, 2],
                         keepdims=0),
        helper.make_node("Reshape", ["rsum0", "v9"], ["rsum"]),
        helper.make_node("Reshape", ["csum0", "v9"], ["csum"]),
        helper.make_node("ArgMax", ["rsum"], ["r8"], axis=0, keepdims=0),
        helper.make_node("ArgMax", ["csum"], ["c8"], axis=0, keepdims=0),
        # ro/co = 3 if cross at 2 (far side is rows>cross), kr/kc = 7 otherwise
        helper.make_node("Less", ["r8", "four"], ["rltb"]),
        helper.make_node("Less", ["c8", "four"], ["cltb"]),
        helper.make_node("Cast", ["rltb"], ["rlt"], to=TensorProto.INT64),
        helper.make_node("Cast", ["cltb"], ["clt"], to=TensorProto.INT64),
        helper.make_node("Mul", ["rlt", "three"], ["ro"]),
        helper.make_node("Mul", ["clt", "three"], ["co"]),
        helper.make_node("Sub", ["one", "rlt"], ["rgt"]),
        helper.make_node("Sub", ["one", "clt"], ["cgt"]),
        helper.make_node("Mul", ["rgt", "seven"], ["kr"]),
        helper.make_node("Mul", ["cgt", "seven"], ["kc"]),
        helper.make_node("Add", ["ro", "pofs"], ["pat_r"]),
        helper.make_node("Add", ["co", "pofs"], ["pat_c"]),
        helper.make_node("Add", ["kr", "kofs"], ["key_r"]),
        helper.make_node("Add", ["kc", "kofs"], ["key_c"]),
        helper.make_node("Gather", ["g9", "pat_r"], ["pr"], axis=2),
        helper.make_node("Gather", ["pr", "pat_c"], ["P"], axis=3),
        helper.make_node("Gather", ["g9", "key_r"], ["kr0"], axis=2),
        helper.make_node("Gather", ["kr0", "key_c"], ["Kf"], axis=3),
        helper.make_node("Equal", ["P", "threeu"], ["pmaskb"]),
        helper.make_node("Where", ["pmaskb", "Kf", "zerou"], ["ov"]),
        helper.make_node("Equal", ["ov", "rng"], ["out6b"]),
        helper.make_node("Cast", ["out6b"], ["out6"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["out6", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t189_cross_quadrant_recolor",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
