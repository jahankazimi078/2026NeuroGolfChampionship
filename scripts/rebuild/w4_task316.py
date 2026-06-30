#!/usr/bin/env python3
"""Task 316 minimal rebuild: column compaction into a 3x3 snake grid.

Rule (verified 266/266 in numpy): the 10x10 input holds non-zero colored cells
(colors 1-9, count 6-9), and CRUCIALLY there is AT MOST ONE non-zero cell per
COLUMN. So reading the non-zero cells in column-major order is just reading the
non-empty columns left-to-right. Fill a 3x3 output grid in boustrophedon/snake
order with that color list: row 0 left->right, row 1 right->left, row 2
left->right. Unused snake cells (when count < 9) stay color 0 (background).

Mapping snake-slot -> 3x3 row-major position is the fixed involution
K = [0,1,2,5,4,3,6,7,8] (only the middle row reverses). So the 3x3 cell at
row-major position p takes the color of the non-empty column whose left-to-right
rank == K[p].

Graph (opset 12). A single Conv with a kernel spanning all 30 rows collapses
both the channel dim and the row dim at once, giving the color value of each
column in one tiny (1,1,1,30) tensor:

  colval[w] = sum_{c,h} c * input[c,h,w]          (<=1 nonzero per column)

so weight[0,c,h,0] = c (for every row h). Then compute each column's
left-to-right rank among non-empty columns (exclusive cumsum of presence),
scatter each column's color into a length-10 array at its rank (empty/pad
columns dumped into a dustbin slot 9), gather the colors back in snake order,
and one-hot into the 3x3 output. Every wide tensor is at most 30 elements.

  cvc   = Conv(input, w[1,10,30,1])               (1,1,1,30) f32  colorval/col
  cvi   = Cast(Reshape(cvc,[1,30]) -> uint8)       (1,30)
  presb = Greater(cvi, 0)                           (1,30) bool
  presi = Cast(presb -> int32)
  rank  = CumSum(presi, axis1, exclusive=1)         (1,30) int32
  idx   = Where(presb, rank, 9)                     (1,30) int32  dustbin=9
  slots = ScatterElements(zeros[1,10], idx, cvi)    (1,10) uint8
  outc  = Reshape(Gather(slots, K, axis1), [9,1])   (9,1) uint8   color/position
  oh    = Equal(outc, arange10[1,10])               (9,10) bool   one-hot
  grid  = Reshape(Transpose(Cast(oh)), [1,10,3,3])
  outp  = Pad(grid, pads, 0)                        (1,10,30,30) uint8 (FREE)

Empty snake slots get color 0 -> channel 0 fires; pad cells all 0 -> cropped.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task316.onnx"
TASK = 316


def build():
    # Conv weight: out=1, in=10, kh=10 (region rows), kw=1.  w[0,c,h,0] = c.
    # strides=[30,1] -> single row-window over rows 0-9 -> output H=1.
    cw = np.zeros((1, 10, 10, 1), np.float32)
    for c in range(10):
        cw[0, c, :, 0] = c
    Ki = np.array([0, 1, 2, 5, 4, 3, 6, 7, 8], np.int32)
    arange10 = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)
    init = [
        numpy_helper.from_array(cw, "cw"),
        numpy_helper.from_array(np.array([0], np.int64), "sl_s"),
        numpy_helper.from_array(np.array([10], np.int64), "sl_e"),
        numpy_helper.from_array(np.array([3], np.int64), "sl_a"),
        numpy_helper.from_array(np.array([1, 10], np.int64), "sh_10"),
        numpy_helper.from_array(np.array(0, np.uint8), "zerou"),
        numpy_helper.from_array(np.array(1, np.int64), "axis1"),
        numpy_helper.from_array(np.array(9, np.int32), "nine"),
        numpy_helper.from_array(np.zeros((1, 10), np.uint8), "slots0"),
        numpy_helper.from_array(Ki, "K"),
        numpy_helper.from_array(arange10, "arange10"),
        numpy_helper.from_array(np.array([1, 1, 3, 3], np.int64), "sh_g"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padv"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "cw"], ["cvc"], strides=[30, 1]),
        helper.make_node("Slice", ["cvc", "sl_s", "sl_e", "sl_a"], ["cvs"]),
        helper.make_node("Reshape", ["cvs", "sh_10"], ["cvf"]),
        helper.make_node("Cast", ["cvf"], ["cvi"], to=TensorProto.UINT8),
        helper.make_node("Greater", ["cvi", "zerou"], ["presb"]),
        helper.make_node("Cast", ["presb"], ["presi"], to=TensorProto.INT32),
        helper.make_node("CumSum", ["presi", "axis1"], ["rank"], exclusive=1),
        helper.make_node("Where", ["presb", "rank", "nine"], ["idx"]),
        helper.make_node("ScatterElements", ["slots0", "idx", "cvi"],
                         ["slots"], axis=1),
        helper.make_node("Gather", ["slots", "K"], ["outc"], axis=1),
        helper.make_node("Reshape", ["outc", "sh_g"], ["outg"]),
        helper.make_node("Equal", ["outg", "arange10"], ["oh"]),
        helper.make_node("Cast", ["oh"], ["grid"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["grid", "pads", "padv"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t316_col_snake",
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
