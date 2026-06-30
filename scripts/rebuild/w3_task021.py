#!/usr/bin/env python3
"""Task 21 minimal rebuild: divider-grid -> solid bg block.

Rule (verified 77/77 fitting examples; 189 oversize inputs are skipped by the
harness via convert_to_numpy returning None when max(H,W) > 30):
  The input uses exactly two colors: bg = cell(0,0) and a line color.  Full rows
  / full columns of the line color partition the grid into a (Dr+1) x (Dc+1)
  array of bg blocks, where Dr = #divider rows, Dc = #divider cols.  The output
  is a solid (Dr+1) x (Dc+1) grid filled entirely with bg.

Detection of divider rows from a value plane IDX (color index per cell):
  A row r is a divider row iff it is in-grid AND monochrome (one nonzero color).
    in-grid:    rowmax_r > 0                     (rowmax = ReduceMax over cols)
    monochrome: rowsum_r == rowcells_r * rowmax_r
  where rowsum = ReduceSum(IDX over cols), rowcells = #in-grid cells in the row
  (a non-divider row has 2 colors so its sum != cells*max).  Columns symmetric.
  nr = Dr + 1, nc = Dc + 1.  bg = IDX[0,0].

Output is built by Equal of an index plane against the channel range so the
fill color is selected dynamically (channel bg fires inside the nr x nc block,
nothing fires outside -> pad region all-false).  bg is never 0 (always 1-9), so
channel 0 never fires (output never contains 0), which is correct.

Graph (opset 12).  Only IDX is a full (1,1,30,30) f32 plane (3600 B); region
and M are bool/uint8 (1,1,30,30) (900 B each); everything else is a tiny
row/col vector.  Output tensor is FREE.
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task021.onnx"
TASK = 21


def build():
    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "W10"),
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "c_s"),
        numpy_helper.from_array(np.array([1, 1, 1], np.int64), "c_e"),
        numpy_helper.from_array(np.array([0, 2, 3], np.int64), "c_ax"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array([[1.0]], np.float32).reshape(1, 1, 1, 1),
                                "one"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1), "ridx"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30), "cidx"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array([1, 3], np.int64), "ax13"),
        numpy_helper.from_array(np.array([1, 2], np.int64), "ax12"),
    ]
    nodes = [
        # value plane: IDX[r,c] = color index at (r,c); 0 in pad region
        helper.make_node("Conv", ["input", "W10"], ["IDX"], kernel_shape=[1, 1]),
        # corner one-hot = bg channel selector (1,10,1,1)
        helper.make_node("Slice", ["input", "c_s", "c_e", "c_ax"], ["corner"]),
        helper.make_node("Cast", ["corner"], ["corneru"], to=TensorProto.UINT8),
        # row / col color statistics
        helper.make_node("ReduceSum", ["IDX", "ax3"], ["rsum"], keepdims=1),
        helper.make_node("ReduceMax", ["IDX"], ["rmax"], axes=[3], keepdims=1),
        helper.make_node("ReduceSum", ["IDX", "ax2"], ["csum"], keepdims=1),
        helper.make_node("ReduceMax", ["IDX"], ["cmax"], axes=[2], keepdims=1),
        # in-grid cell counts straight from the one-hot input
        helper.make_node("ReduceSum", ["input", "ax13"], ["rcells"], keepdims=1),
        helper.make_node("ReduceSum", ["input", "ax12"], ["ccells"], keepdims=1),
        # divider row = monochrome (sum == cells*max) AND in-grid (max > 0)
        helper.make_node("Mul", ["rcells", "rmax"], ["rprod"]),
        helper.make_node("Mul", ["ccells", "cmax"], ["cprod"]),
        helper.make_node("Equal", ["rsum", "rprod"], ["rmono"]),
        helper.make_node("Equal", ["csum", "cprod"], ["cmono"]),
        helper.make_node("Greater", ["rmax", "half"], ["rpres"]),
        helper.make_node("Greater", ["cmax", "half"], ["cpres"]),
        helper.make_node("And", ["rmono", "rpres"], ["rdiv"]),
        helper.make_node("And", ["cmono", "cpres"], ["cdiv"]),
        helper.make_node("Cast", ["rdiv"], ["rdivf"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["cdiv"], ["cdivf"], to=TensorProto.FLOAT),
        # nr = #divider rows + 1, nc = #divider cols + 1 (count + 1)
        helper.make_node("ReduceSum", ["rdivf", "ax2"], ["ndr"], keepdims=1),
        helper.make_node("ReduceSum", ["cdivf", "ax3"], ["ndc"], keepdims=1),
        helper.make_node("Add", ["ndr", "one"], ["nr"]),
        helper.make_node("Add", ["ndc", "one"], ["nc"]),
        # in-grid output block: r < nr AND c < nc
        helper.make_node("Less", ["ridx", "nr"], ["rmask"]),
        helper.make_node("Less", ["cidx", "nc"], ["cmask"]),
        helper.make_node("Cast", ["rmask"], ["rmasku"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["cmask"], ["cmasku"], to=TensorProto.UINT8),
        # output[ch,r,c] = corner[ch] * (r<nr) * (c<nc): channel bg fires inside
        # the block, every other channel and the pad region stay 0 (free output).
        helper.make_node("Mul", ["corneru", "rmasku"], ["t1"]),
        helper.make_node("Mul", ["t1", "cmasku"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t021_divider_grid",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 14)])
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
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
