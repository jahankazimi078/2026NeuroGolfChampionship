#!/usr/bin/env python3
"""Task 354 minimal rebuild: marker-column color flows into solid rectangles.

Rule (verified exact on all 266 examples = 3 train + 1 test + 262 arc-gen):
The grid is always 10x10.  Row 0 holds single-cell color markers (colors 1..9,
never 5), one per marker column.  Below row 0 the only nonzero color is 5, drawn
as solid axis-aligned rectangles (verified: every 5-component is a full
rectangle, max dimension 7).  Each 5-rectangle is recolored to the marker whose
column lies within the rectangle's column span: the marker color flows straight
down its column into the rectangle and spreads to fill the whole solid
rectangle.  Equivalently: seed every 5-cell in a marker's WHOLE column with that
marker's color (the per-column marker colour is broadcast down all rows and
masked to 5-cells, so the marker column is filled vertically for free), then
max-dilate that colour HORIZONTALLY through the 5-mask, RE-MASKING after every
pool so a colour can never cross a non-5 gap into a neighbouring rectangle (the
min gap between distinct rectangles is 1 cell, incl. diagonal-touch, so kernel-3
re-masked each step never bleeds).  Because rectangles are solid and the marker
column is already seeded down its full height, four masked kernel-3 HORIZONTAL
passes fill every rectangle (max rectangle width is 7); no vertical pass is
needed.  Verified across all examples: every marker column intersects exactly one
rectangle, so the column seed never injects a colour into a wrong rectangle, and
the result is identical to the connected-component "marker-in-col-span" rule.

No 5s ever appear in row 0 and nothing nonzero appears below row 0 except 5, so
the value plane is reconstructed without a full-grid Conv: take channel 5 of the
one-hot input (cropped to 10x10) as the 5-mask, recover the per-column marker
colors from the channel-weighted sum of input row 0, dilate, then add the row-0
markers back (row 0 has no 5-cells, so dilation output there is 0).

Graph (opset 12, ir_version 8).  The whole dilation runs in uint8 (colors fit in
0..9; ORT MaxPool supports uint8, padding edges with 0 which is harmless since
values are >=0 and every pool is re-masked).  Largest tensors: a (1,1,10,10) f32
channel-5 slice / row-0 slice and the final (1,1,30,30) uint8 decode plane.  No
(1,1,30,30) f32 plane.

  m5     = Slice(input ch5, [0:10,0:10])     (1,1,10,10) f32  5-mask (one-hot ch 5)
  m5b    = Cast(m5 -> bool)                   (1,1,10,10) bool 5-cells (mask for Where)
  r0oh   = Slice(input, [row 0, col 0:10])    (1,10, 1,10) f32 row-0 one-hot
  r0col  = Conv(r0oh, [0..9] 1x1)             (1, 1, 1,10) f32 per-column marker color
  r0cu   = Cast(r0col -> uint8)               (1, 1, 1,10) u8
  cur0   = Where(m5b, r0cu, 0)                (1,1,10,10) u8   seed (marker color in its column @5-cells)
  --- 4 x { MaxPool(k=[1,3]), Where(m5b,.,0) }  (horizontal, uint8) ---
  res5   = (final cur)                        (1,1,10,10) u8   recolored 5s (0 elsewhere)
  r0pad  = Pad(r0cu, +9 rows below, 0)        (1,1,10,10) u8   markers placed at row 0
  res    = Max(res5, r0pad)                   (1,1,10,10) u8   full value plane (disjoint -> union)
  resp   = Pad(res, +20 row/col, 99)          (1,1,30,30) u8   sentinel 99 outside grid
  output = Equal(resp, [0..9] (1,10,1,1))     (1,10,30,30) bool  FREE
Channel c fires iff resp == c; pad region (=99) matches no channel -> all <=0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task354.onnx"
TASK = 354

F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT


def build():
    cwt = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)    # 1x1 conv: channel->value
    rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)      # decode channels
    init = [
        numpy_helper.from_array(cwt, "cwt"),
        numpy_helper.from_array(rng, "rng"),
        # m5 = input[:, 5:6, 0:10, 0:10]
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "m5_st"),
        numpy_helper.from_array(np.array([6, 10, 10], np.int64), "m5_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax123"),
        # r0oh = input[:, :, 0:1, 0:10]
        numpy_helper.from_array(np.array([0, 0], np.int64), "r0_st"),
        numpy_helper.from_array(np.array([1, 10], np.int64), "r0_en"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        # pad r0cu (1,1,1,10) -> (1,1,10,10): +9 rows at bottom (axis 2)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 9, 0], np.int64), "padrow"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        # pad resu (1,1,10,10) -> (1,1,30,30): +20 bottom/right, value 99
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pad30"),
        numpy_helper.from_array(np.array(99, np.uint8), "u99"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "m5_st", "m5_en", "ax123"], ["m5"]),  # (1,1,10,10) f32
        helper.make_node("Cast", ["m5"], ["m5b"], to=TensorProto.BOOL),
        helper.make_node("Slice", ["input", "r0_st", "r0_en", "ax23"], ["r0oh"]),  # (1,10,1,10) f32
        helper.make_node("Conv", ["r0oh", "cwt"], ["r0col"]),           # (1,1,1,10) f32
        helper.make_node("Cast", ["r0col"], ["r0cu"], to=TensorProto.UINT8),
        helper.make_node("Where", ["m5b", "r0cu", "u0"], ["cur0"]),     # seed (1,1,10,10) u8
    ]
    cur = "cur0"
    for i in range(4):                                                  # 4 horizontal kernel-3 passes
        pk, nc = f"pk{i}", f"cur{i+1}"
        nodes += [
            helper.make_node("MaxPool", [cur], [pk],
                             kernel_shape=[1, 3], strides=[1, 1],
                             auto_pad="SAME_UPPER"),
            helper.make_node("Where", ["m5b", pk, "u0"], [nc]),
        ]
        cur = nc
    nodes += [
        helper.make_node("Pad", ["r0cu", "padrow", "u0"], ["r0pad"]),  # (1,1,10,10) u8 markers @row0
        helper.make_node("Max", [cur, "r0pad"], ["res"]),               # (1,1,10,10) u8 union
        helper.make_node("Pad", ["res", "pad30", "u99"], ["resp"]),     # (1,1,30,30) uint8
        helper.make_node("Equal", ["resp", "rng"], ["output"]),         # (1,10,30,30) bool
    ]
    graph = helper.make_graph(
        nodes, "t354_marker_fill",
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
