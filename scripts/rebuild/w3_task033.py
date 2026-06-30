#!/usr/bin/env python3
"""Task 33 minimal rebuild: 3x3 grid of 5x5 blocks, template-union fill.

Rule (verified exact on all 265 examples):
The grid is always 17x17, a 3x3 arrangement of 5x5 blocks separated by full
rows/cols of a single separator color at indices 5 and 11.  The separator color
(= value at cell (5,0)) is in 1..9 and never appears inside a block's content.
Build the TEMPLATE = cellwise union (OR of nonzero) over the nine 5x5 blocks.
Output: for every block, every TEMPLATE cell that is empty (0) in that block is
filled with the separator color; existing content and separator lines are kept.

Graph (opset 12, ir_version 8).  Value plane is the only fp32 tensor; everything
else is fp16 / uint8 / bool to keep memory tiny.  Final Equal-vs-channel decode
with a sentinel (10) in the pad region is the FREE graph output.

  vp     = Conv(input, [0..9] 1x1)               (1,1,30,30) f32  value plane
  vp17   = Slice(vp, [0:17,0:17])                 (1,1,17,17) f32
  idx17  = Cast(vp17 -> f16)                       (1,1,17,17) f16  value plane cropped
  pool   = MaxPool(idx17, k=3, dilation=6, s=1)   (1,1, 5, 5) f16  per-cell block max
  t5b    = Greater(pool, 0.5)                      (1,1,5,5) bool   in-template cells
  t5u    = Cast(t5b -> uint8)
  t6     = Pad(t5u, +(1 row,1 col), 0)            (1,1,6,6) uint8  add separator gap
  t18    = Tile(t6, [1,1,3,3])                    (1,1,18,18) uint8
  t17u   = Slice(t18, [0:17,0:17])                (1,1,17,17) uint8 template tiled into blocks
  tmplb  = Cast(t17u -> bool)
  empty  = Less(idx17, 0.5)                        (1,1,17,17) bool
  cond   = And(empty, tmplb)                       (1,1,17,17) bool fill here
  sep    = Slice(idx17, [5:6,0:1])                (1,1,1,1) f16    separator color
  oidx   = Where(cond, sep, idx17)                (1,1,17,17) f16  output index plane
  oidxu  = Cast(oidx -> uint8)                     (1,1,17,17) uint8
  oidx30 = Pad(oidxu, +13 row/col, 10)            (1,1,30,30) uint8 sentinel 10 outside
  output = Equal(oidx30, [0..9] (1,10,1,1))       (1,10,30,30) bool  FREE
Channel c fires iff oidx30 == c; pad region (=10) matches no channel -> all <=0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task033.onnx"
TASK = 33

F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT


def build():
    cidx = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # value plane weights
    rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)     # decode channels
    init = [
        numpy_helper.from_array(cidx, "cidx"),
        numpy_helper.from_array(rng, "rng"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(np.array(10, np.uint8), "u10"),
        # template pool slice [0:5,0:5]
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "z2"),
        numpy_helper.from_array(np.array([17, 17], np.int64), "f17"),
        # pad t5u (1,1,5,5) -> (1,1,6,6): +1 at bottom and right
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 1, 1], np.int64), "pad6"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        # tile reps
        numpy_helper.from_array(np.array([1, 1, 3, 3], np.int64), "reps"),
        # sep = vph[5:6, 0:1]
        numpy_helper.from_array(np.array([5, 0], np.int64), "sepstart"),
        numpy_helper.from_array(np.array([6, 1], np.int64), "sepend"),
        # pad oidx (1,1,17,17) -> (1,1,30,30): +13 at bottom and right, value 10
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 13, 13], np.int64), "pad30"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "cidx"], ["vp"]),            # (1,1,30,30) f32
        helper.make_node("Slice", ["vp", "z2", "f17", "ax23"], ["vp17"]),  # (1,1,17,17) f32
        helper.make_node("Cast", ["vp17"], ["idx17"], to=F16),          # (1,1,17,17) f16
        helper.make_node("MaxPool", ["idx17"], ["pool"],
                         kernel_shape=[3, 3], dilations=[6, 6],
                         strides=[1, 1]),                               # (1,1,5,5)
        helper.make_node("Greater", ["pool", "half"], ["t5b"]),
        helper.make_node("Cast", ["t5b"], ["t5u"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["t5u", "pad6", "u0"], ["t6"]),         # (1,1,6,6)
        helper.make_node("Tile", ["t6", "reps"], ["t18"]),             # (1,1,18,18)
        helper.make_node("Slice", ["t18", "z2", "f17", "ax23"], ["t17u"]),  # (1,1,17,17)
        helper.make_node("Cast", ["t17u"], ["tmplb"], to=TensorProto.BOOL),
        helper.make_node("Less", ["idx17", "half"], ["empty"]),
        helper.make_node("And", ["empty", "tmplb"], ["cond"]),
        helper.make_node("Slice", ["idx17", "sepstart", "sepend", "ax23"], ["sep"]),  # (1,1,1,1)
        helper.make_node("Where", ["cond", "sep", "idx17"], ["oidx"]),  # (1,1,17,17)
        helper.make_node("Cast", ["oidx"], ["oidxu"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["oidxu", "pad30", "u10"], ["oidx30"]),  # (1,1,30,30) uint8
        helper.make_node("Equal", ["oidx30", "rng"], ["output"]),      # (1,10,30,30)
    ]
    graph = helper.make_graph(
        nodes, "t033_template_fill",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
