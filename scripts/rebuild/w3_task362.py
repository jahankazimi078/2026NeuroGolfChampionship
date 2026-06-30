#!/usr/bin/env python3
"""Task 362 minimal rebuild: move a cross diagonally by the 5-marker count.

Rule (VERIFIED 267/267 in numpy): each 10x10 grid holds a full plus/cross of a
single color C (vertical line at column j, horizontal line at row i) plus k
marker 5s stacked in column 9 (rows 0..k-1).  The output is the same cross moved
DOWN by k rows and LEFT by k columns (new row i+k, new col j-k); the marker 5s
are erased.  k in {1,2,3}; i+k and j-k always stay inside the 10x10 grid.

Implementation works entirely from CHEAP channel projections of the one-hot
input (never materialises a 10x10x10 crop):

  rowproj = ReduceSum(input, axis=3)            (1,10,30,1)  per-channel row counts
  colproj = ReduceSum(input, axis=2)            (1,10,1,30)  per-channel col counts
  chcount = ReduceSum(rowproj, axis=2)          (1,10,1,1)   per-channel totals
  present = chcount > 0                          -> sum(ch*present) = 5 + C
  C       = ReduceSum(ch*present) - 5            scalar       cross color
  k       = chcount[5] (Gather)                  scalar       marker count
  rowcross= Conv1x1(rowproj, w: 1 for c in 1..9\\{5})  (1,1,30,1)  cross cells / row
  colcross= Conv1x1(colproj, w)                  (1,1,1,30)
  hrow    = rowcross > 5   (the full hline row)  one-hot over 30 rows
  vcol    = colcross > 5   (the full vline col)  one-hot over 30 cols
  iin     = sum(arange30*hrow), jin = sum(arange30*vcol)   scalars
  it = iin+k, jt = jin-k
  newrow  = (|arange10 - it| < .5), newcol = (|arange10 - jt| < .5)   shifted one-hots
  outcross= newrow[:,None] | newcol[None,:]      (10,10) bool
  M       = where(outcross, C, 0) -> uint8       (1,1,10,10)
  Mp      = Pad(M -> 30x30, value 200 sentinel)  (1,1,30,30) uint8
  out     = Equal(Mp, [0..9] uint8 (1,10,1,1))   (1,10,30,30) bool FREE
Channel c fires where Mp==c: channel 0 on background, channel C on the moved
cross, nothing in the pad region (Mp=200).
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task362.onnx"
TASK = 362
N = 10


def build():
    ch = np.arange(10, dtype=np.float32)
    # cross-select weight: 1 for colors 1..9 except 5
    wsel = np.ones(10, np.float32)
    wsel[0] = 0.0
    wsel[5] = 0.0
    init = [
        numpy_helper.from_array(ch.reshape(1, 10, 1, 1), "chW"),     # channel-index conv
        numpy_helper.from_array(wsel.reshape(1, 10, 1, 1), "selW"),  # cross-select conv
        numpy_helper.from_array(np.array(5.0, np.float32), "five"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(5.0, np.float32), "thr"),
        numpy_helper.from_array(np.array([5], np.int64), "i5"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1), "ar30row"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30), "ar30col"),
        numpy_helper.from_array(np.arange(N, dtype=np.float32), "ar10"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(np.array(200, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0, np.uint8), "z8"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(np.array([N, 1], np.int64), "rshR"),
        numpy_helper.from_array(np.array([1, N], np.int64), "rshC"),
        numpy_helper.from_array(np.array([1, 1, N, N], np.int64), "rshM"),
    ]
    nodes = [
        # channel projections
        helper.make_node("ReduceSum", ["input"], ["rowproj"], axes=[3], keepdims=1),  # (1,10,30,1)
        helper.make_node("ReduceSum", ["input"], ["colproj"], axes=[2], keepdims=1),  # (1,10,1,30)
        # per-channel totals -> present -> cross color C
        helper.make_node("ReduceSum", ["rowproj"], ["chcount"], axes=[2], keepdims=1),  # (1,10,1,1)
        helper.make_node("Greater", ["chcount", "zero"], ["presb"]),
        helper.make_node("Cast", ["presb"], ["pres"], to=TensorProto.FLOAT),
        helper.make_node("Conv", ["pres", "chW"], ["sumcp"], kernel_shape=[1, 1]),  # (1,1,1,1) = 5+C
        helper.make_node("Sub", ["sumcp", "five"], ["C"]),                          # scalar-ish (1,1,1,1)
        # marker count k = chcount[5]
        helper.make_node("Gather", ["chcount", "i5"], ["chc5"], axis=1),            # (1,1,1,1)
        # cross-cell row/col projections
        helper.make_node("Conv", ["rowproj", "selW"], ["rowcross"], kernel_shape=[1, 1]),  # (1,1,30,1)
        helper.make_node("Conv", ["colproj", "selW"], ["colcross"], kernel_shape=[1, 1]),  # (1,1,1,30)
        helper.make_node("Greater", ["rowcross", "thr"], ["hrowb"]),
        helper.make_node("Greater", ["colcross", "thr"], ["vcolb"]),
        helper.make_node("Cast", ["hrowb"], ["hrow"], to=TensorProto.FLOAT),  # (1,1,30,1)
        helper.make_node("Cast", ["vcolb"], ["vcol"], to=TensorProto.FLOAT),  # (1,1,1,30)
        # iin = sum(ar30row*hrow), jin = sum(ar30col*vcol) -> scalars
        helper.make_node("Mul", ["hrow", "ar30row"], ["iv"]),  # (1,1,30,1)
        helper.make_node("ReduceSum", ["iv"], ["iin"], keepdims=0),  # scalar
        helper.make_node("Mul", ["vcol", "ar30col"], ["jv"]),  # (1,1,1,30)
        helper.make_node("ReduceSum", ["jv"], ["jin"], keepdims=0),  # scalar
        # k, C as scalars (ReduceSum over the singleton (1,1,1,1) tensors)
        helper.make_node("ReduceSum", ["chc5"], ["k"], keepdims=0),
        helper.make_node("ReduceSum", ["C"], ["Cs"], keepdims=0),
        # shifted targets
        helper.make_node("Add", ["iin", "k"], ["it"]),
        helper.make_node("Sub", ["jin", "k"], ["jt"]),
        # one-hot shifted row / col over 10-range
        helper.make_node("Sub", ["ar10", "it"], ["drow"]),
        helper.make_node("Mul", ["drow", "drow"], ["drow2"]),
        helper.make_node("Less", ["drow2", "half"], ["newrowb"]),
        helper.make_node("Sub", ["ar10", "jt"], ["dcol"]),
        helper.make_node("Mul", ["dcol", "dcol"], ["dcol2"]),
        helper.make_node("Less", ["dcol2", "half"], ["newcolb"]),
        # broadcast-Or the two shifted one-hots -> (10,10) cross mask (bool)
        helper.make_node("Reshape", ["newrowb", "rshR"], ["rowcol"]),  # (10,1) bool
        helper.make_node("Reshape", ["newcolb", "rshC"], ["colrow"]),  # (1,10) bool
        helper.make_node("Or", ["rowcol", "colrow"], ["outcross"]),    # (10,10) bool
        # paint cross color (uint8) where mask else 0 -> value plane, pad, decode
        helper.make_node("Cast", ["Cs"], ["Cu8"], to=TensorProto.UINT8),
        helper.make_node("Where", ["outcross", "Cu8", "z8"], ["M2d"]),  # (10,10) u8
        helper.make_node("Reshape", ["M2d", "rshM"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t362_cross_shift",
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
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    verify()
