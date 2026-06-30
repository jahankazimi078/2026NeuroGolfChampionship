#!/usr/bin/env python3
"""Task 212 minimal rebuild: directional column fill around a horizontal 5-line.

Rule (verified 265/265 in numpy): the grid has one full-width horizontal line of
color 5 at row L. Each colored cell projects vertically within its column:
  - color 2 cells extend TOWARD the line (fill the cells strictly between the
    cell and the line);
  - color 1 cells extend AWAY from the line (fill the cells from the cell out to
    the grid edge).
All grids are 10x10; the line row L varies (3-6).

Formulation over the (1,10,30,30) one-hot input (channel = color):
  present = ReduceSum(input, axis=1)                 (1,1,30,30) real-cell mask
  m1,m2,m5 = Slice channels 1,2,5
  rowline = ReduceSum(m5, axis=3)                    (1,1,30,1)  row has the line
  below  = (SL @ rowline) > 0                        rows strictly below line
  above  = (SU @ rowline) > 0                        rows strictly above line   (SU = SL^T)
  a2=m2*above  b2=m2*below  a1=m1*above  b1=m1*below
  f2 = ((SL@a2 + a2)*above + (SU@b2 + b2)*below + m2) > 0   color2 fill
  f1 = ((SU@a1 + a1)*above + (SL@b1 + b1)*below + m1) > 0   color1 fill
  (SL@x propagates a mask downward = prefix-OR down; SU@x propagates upward.
   color2 above propagates down toward line, masked to above; etc.)
  colormap M: pad->99, real->0, then f1->1, f2->2, line->5  (priority via Where)
  output = Equal(M, [0..9] (1,10,1,1))               (1,10,30,30) bool  (FREE)

SL is the only matrix initializer (900 params); SU = Transpose(SL) is free.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task212.onnx"
TASK = 212
H = 10  # work in the 10x10 real-grid window, then pad colormap to 30x30


def build():
    idx = np.arange(H)
    LE = (idx[:, None] >= idx[None, :]).astype(np.float32)  # lower-eq (down,incl self)

    init = [
        numpy_helper.from_array(LE, "LE"),
        # Slice the 10x10x{ch1,2,5} window: starts/ends/axes for channel+spatial.
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "c1s"),
        numpy_helper.from_array(np.array([2, 10, 10], np.int64), "c1e"),
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "c2s"),
        numpy_helper.from_array(np.array([3, 10, 10], np.int64), "c2e"),
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "c5s"),
        numpy_helper.from_array(np.array([6, 10, 10], np.int64), "c5e"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax1"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(1, np.uint8), "v1"),
        numpy_helper.from_array(np.array(2, np.uint8), "v2"),
        numpy_helper.from_array(np.array(5, np.uint8), "v5"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(99, np.uint8), "sent"),
        # pad colormap (1,1,10,10) -> (1,1,30,30): bottom 20 rows, right 20 cols
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "padsz"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # UE = LE transposed (up, inclusive). LE/UE are non-strict triangular so
        # the matmul folds the self cell in -> no separate +m1/+m2 needed.
        # Grids are exactly 10x10, so the window is fully real (no padding).
        helper.make_node("Transpose", ["LE"], ["UE"], perm=[1, 0]),
        # channel + spatial slices -> (1,1,10,10)
        helper.make_node("Slice", ["input", "c1s", "c1e", "ax1"], ["m1"]),
        helper.make_node("Slice", ["input", "c2s", "c2e", "ax1"], ["m2"]),
        helper.make_node("Slice", ["input", "c5s", "c5e", "ax1"], ["m5"]),
        # rowline (1,1,10,1): which rows are the line
        helper.make_node("ReduceSum", ["m5"], ["rowline"],
                         axes=[3], keepdims=1),
        # below / above row masks (line row counts in both; it is overwritten
        # by m5 at the end). 0/10 scaling is fine (all uses thresholded >0).
        helper.make_node("MatMul", ["LE", "rowline"], ["below"]),
        helper.make_node("MatMul", ["UE", "rowline"], ["above"]),
        helper.make_node("Greater", ["above", "zero"], ["aboveB"]),
        # color1 needs pre-masking: its matmul direction crosses the line, so a
        # color1 cell on the far side would leak across. color2's direction never
        # crosses (it propagates toward the line) so m2 is used directly.
        helper.make_node("Mul", ["m1", "above"], ["a1"]),
        helper.make_node("Mul", ["m1", "below"], ["b1"]),
        # propagations (LE=down incl self, UE=up incl self)
        helper.make_node("MatMul", ["LE", "m2"], ["pa2"]),
        helper.make_node("MatMul", ["UE", "m2"], ["pb2"]),
        helper.make_node("MatMul", ["UE", "a1"], ["pa1"]),
        helper.make_node("MatMul", ["LE", "b1"], ["pb1"]),
        # pick the side's propagation per row (line row picks else-branch but is
        # overwritten by m5 below).
        helper.make_node("Where", ["aboveB", "pa2", "pb2"], ["f2r"]),
        helper.make_node("Where", ["aboveB", "pa1", "pb1"], ["f1r"]),
        # boolean fills + line
        helper.make_node("Greater", ["f1r", "zero"], ["f1b"]),
        helper.make_node("Greater", ["f2r", "zero"], ["f2b"]),
        helper.make_node("Greater", ["m5", "zero"], ["m5b"]),
        # colormap (10x10) uint8: default 0, f1->1, f2->2, line->5
        helper.make_node("Where", ["f1b", "v1", "u0"], ["M0"]),
        helper.make_node("Where", ["f2b", "v2", "M0"], ["M1"]),
        helper.make_node("Where", ["m5b", "v5", "M1"], ["M2"]),
        # pad colormap to 30x30 with sentinel 99 (matches no channel), then Equal
        helper.make_node("Pad", ["M2", "padsz", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t212_dirfill",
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
          f"cost={cost} points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
