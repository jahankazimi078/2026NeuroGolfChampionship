#!/usr/bin/env python
"""Task 345 minimal rebuild: vertical 2-lines that sidestep around 5s.

Rule (verified 264/264 in numpy): grid is always 10x10, colors always {0,2,5}.
Each bottom-row 2 launches a vertical line of 2s up its column.  If the column
contains a 5 (at row r5), the line rises in the original column from the bottom
up to and including the row just below the 5 (row r5+1), and from that row up it
sidesteps one column to the right: rows 0..r5 of column c+1 are 2, and the corner
cell (r5+1, c+1) is also 2 (so the bend spans both columns).  The 5 stays.  Each
line-column contains at most one 5 across all 264 examples (max 1 jog).

Closed form on the 10x10 plane (let L[r,k]=1 iff r>k, strictly-lower triangular):
  f      = ch5 crop                              (10,10)  five mask
  B      = ReduceMax(ch2 crop, axis rows)        (1,10)   column has bottom-2
  f5     = f * B                                 (10,10)  5s inside a line column
  above  = L @ f5                                (10,10)  count of 5s strictly above
  colH5  = ReduceMax(f5, axis rows)              (1,10)   column has a 5
  upper  = (above==0) * colH5                    (10,10)  rows 0..r5 of 5-columns
  origCol= B * (1 - upper)                       (10,10)  below-the-5 part + straight
  shiftP = max(upper, shiftDown(upper))          (10,10)  rows 0..r5+1
  shifted= shiftRight(shiftP)                     (10,10)  the sidestepped leg in c+1
  two    = max(origCol, shifted) > 0.5           (10,10)  bool  all line cells
Then Pad two to (1,1,30,30) with False and out = Where(two, e2, input): the 5s and
background come from the (free) input tensor; two never overlaps a 5 (checked).

Graph (opset 12): one MatMul (100-param L), shifts via Pad+Slice (no params),
fp16 work tensors (200 B) and bool masks (100 B); output bool tensor is FREE.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task345.onnx"
TASK = 345
N = 10


def build():
    rows = np.arange(N)
    L = (rows[:, None] > rows[None, :]).astype(np.float16)  # strict lower-tri
    e2 = np.zeros((10, 1, 1), np.float32)
    e2[2, 0, 0] = 1.0

    init = [
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([10], np.int64), "i10"),
        # channel+spatial crops: ch5 -> (1,1,10,10), ch2 -> (1,1,10,10)
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "s5cr"),
        numpy_helper.from_array(np.array([6, 10, 10], np.int64), "e5cr"),
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "s2cr"),
        numpy_helper.from_array(np.array([3, 10, 10], np.int64), "e2cr"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax123"),
        numpy_helper.from_array(L, "L"),
        numpy_helper.from_array(np.array([10, 10], np.int64), "sh1010"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        # pads for shiftDown (top of axis0 +1) and shiftRight (left of axis1 +1)
        numpy_helper.from_array(np.array([1, 0, 0, 0], np.int64), "padTop"),
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "padLeft"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        # pad two (1,1,10,10) -> (1,1,30,30) with False
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pad30"),
        numpy_helper.from_array(np.array(False), "falsev"),
        numpy_helper.from_array(np.array([1, 1, 10, 10], np.int64), "sh1110"),
        numpy_helper.from_array(e2, "e2"),
    ]
    nodes = [
        # crop the 5- and 2-channels to the 10x10 active region
        helper.make_node("Slice", ["input", "s5cr", "e5cr", "ax123"], ["fchw"]),
        helper.make_node("Cast", ["fchw"], ["fh"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["fh", "sh1010"], ["f"]),
        helper.make_node("Slice", ["input", "s2cr", "e2cr", "ax123"], ["tchw"]),
        helper.make_node("Cast", ["tchw"], ["th"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["th", "sh1010"], ["t2"]),
        # column-line flag B (1,10) bool
        helper.make_node("ReduceMax", ["t2"], ["B"], axes=[0], keepdims=1),
        helper.make_node("Greater", ["B", "half"], ["Bb"]),         # (1,10) bool
        # 5s inside line columns; count of 5s strictly above each row
        helper.make_node("Mul", ["f", "B"], ["f5"]),
        helper.make_node("MatMul", ["L", "f5"], ["above"]),
        helper.make_node("Less", ["above", "half"], ["aboveZb"]),   # ==0 bool
        helper.make_node("ReduceMax", ["f5"], ["colH5"], axes=[0], keepdims=1),
        helper.make_node("Greater", ["colH5", "half"], ["colH5b"]),  # (1,10) bool
        # upper = rows 0..r5 of 5-columns
        helper.make_node("And", ["aboveZb", "colH5b"], ["upper"]),  # (10,10) bool
        # origCol = line column AND NOT upper  (below-the-5 part + straight)
        helper.make_node("Not", ["upper"], ["nupper"]),
        helper.make_node("And", ["Bb", "nupper"], ["origCol"]),     # (10,10) bool
        # shiftDown(upper): pad top by 1 (False), slice first 10 rows
        helper.make_node("Pad", ["upper", "padTop", "falsev"], ["upPadT"]),
        helper.make_node("Slice", ["upPadT", "i0", "i10", "ax0"], ["upDown"]),
        helper.make_node("Or", ["upper", "upDown"], ["shiftP"]),
        # shiftRight(shiftP): pad left by 1 (False), slice first 10 cols
        helper.make_node("Pad", ["shiftP", "padLeft", "falsev"], ["spPadL"]),
        helper.make_node("Slice", ["spPadL", "i0", "i10", "ax1"], ["shifted"]),
        helper.make_node("Or", ["origCol", "shifted"], ["twob10"]),  # (10,10) bool
        helper.make_node("Reshape", ["twob10", "sh1110"], ["two4"]),
        helper.make_node("Pad", ["two4", "pad30", "falsev"], ["twob"]),
        helper.make_node("Where", ["twob", "e2", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t345_lines",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
