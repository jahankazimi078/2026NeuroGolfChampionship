#!/usr/bin/env python3
"""Task 228 minimal rebuild: hollow box with 4 inner-corner markers reflected out.

Rule (verified 266/266 in numpy): each 10x10 input has a hollow rectangular box
(outline) of one color B (the most-frequent nonzero color) with exactly four
colored markers, one just inside each inner corner. The output keeps the box
outline, clears the interior, and moves each marker to the cell just OUTSIDE the
diagonally-opposite outer corner -- a per-axis reflection of the box bounds
r0,c0,r1,c1: row r0+1 -> r1+1, row r1-1 -> r0-1; col c0+1 -> c1+1,
col c1-1 -> c0-1. Marker colors are preserved.

Because the four markers occupy distinct rows {r0+1,r1-1} and columns {c0+1,c1-1},
the relocation is separable and collision-free, so it is applied to a single
VALUE MAP (color id per cell) rather than per channel:
    Vmarkers_out = Rrow @ Vmarkers @ Rcol^T
with Rrow, Rcol^T 10x10 permutation matrices built at runtime from the box bounds
as sums of outer products of one-hot row/col target vectors. The bounds come from
the box row/col presence vectors via fixed +/-1 shift matrices (first/last true
index = presence minus its shifted copy). Final V = Vmoved + boxcolor*boxmask is
padded to 30x30 (sentinel 99) and decoded with one Equal against [0..9]; the bool
output tensor is FREE.

Cost tricks: the color-id value map is produced by a single 1x1 Conv (weight
[0..9]) over the free input -- no 10x10x10 one-hot intermediate; the box-color
channel sums come straight from the free input via ReduceSum. Everything else is
fp16 at 10x10 scale.

Graph (opset 12).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task228.onnx"
TASK = 228


def shiftmat(k):
    """10x10 matrix S with S@v shifting a one-hot index by +k (clamped off-grid)."""
    S = np.zeros((10, 10), np.float32)
    for j in range(10):
        i = j + k
        if 0 <= i < 10:
            S[i, j] = 1.0
    return S


def build():
    FP = np.float16
    Sp1 = shiftmat(1).reshape(1, 1, 10, 10).astype(FP)
    Sm1 = shiftmat(-1).reshape(1, 1, 10, 10).astype(FP)
    ch0bias = np.zeros((1, 10), np.float32)
    ch0bias[0, 0] = -1e4                        # keep ch0 from winning box argmax
    convw = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # 1x1 conv -> color id
    Krow = np.arange(10, dtype=FP).reshape(1, 10)                 # color id per channel
    K = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)       # decode range

    init = [
        numpy_helper.from_array(convw, "convw"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "sl_start"),
        numpy_helper.from_array(np.array([10, 10], np.int64), "sl_end"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "sl_axes"),
        numpy_helper.from_array(np.array([1, 1, 10, 1], np.int64), "rs_col"),
        numpy_helper.from_array(np.array([1, 1, 1, 10], np.int64), "rs_row"),
        numpy_helper.from_array(np.array([1, 1, 1, 1], np.int64), "rs_one"),
        numpy_helper.from_array(ch0bias, "ch0bias"),
        numpy_helper.from_array(Sp1, "Sp1"),
        numpy_helper.from_array(Sm1, "Sm1"),
        numpy_helper.from_array(np.array(0.0, FP), "zero"),
        numpy_helper.from_array(np.array(1.0, FP), "one"),
        numpy_helper.from_array(Krow, "Krow"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64),
                                "pads"),
        numpy_helper.from_array(K, "K"),
        numpy_helper.from_array(np.array(99, np.uint8), "sent"),
    ]

    nodes = [
        # value map (color id per cell) via 1x1 conv, then crop to 10x10 and fp16
        helper.make_node("Conv", ["input", "convw"], ["gridfull"]),  # (1,1,30,30) f32
        helper.make_node("Slice", ["gridfull", "sl_start", "sl_end", "sl_axes"],
                         ["grid32"]),                               # (1,1,10,10) f32
        helper.make_node("Cast", ["grid32"], ["grid"],
                         to=TensorProto.FLOAT16),                   # (1,1,10,10)
        # box color B = argmax over channels of channel pixel-sum (ch0 suppressed)
        helper.make_node("ReduceSum", ["input"], ["chsum"], axes=[2, 3],
                         keepdims=0),                               # (1,10) f32
        helper.make_node("Add", ["chsum", "ch0bias"], ["chs2"]),   # (1,10)
        helper.make_node("ReduceMax", ["chs2"], ["mx"], axes=[1],
                         keepdims=1),                               # (1,1)
        helper.make_node("Equal", ["chs2", "mx"], ["boxselB"]),    # (1,10) bool
        helper.make_node("Cast", ["boxselB"], ["boxsel"],
                         to=TensorProto.FLOAT16),                   # (1,10)
        # box color id = sum_c c * boxsel[c]  (scalar)
        helper.make_node("Mul", ["boxsel", "Krow"], ["bcv"]),      # (1,10)
        helper.make_node("ReduceSum", ["bcv"], ["boxcolor"], axes=[1],
                         keepdims=1),                               # (1,1)
        helper.make_node("Reshape", ["boxcolor", "rs_one"], ["bc4"]),  # (1,1,1,1)
        # box presence map = (grid == boxcolor)
        helper.make_node("Equal", ["grid", "bc4"], ["boxmaskB"]),  # (1,1,10,10) bool
        helper.make_node("Cast", ["boxmaskB"], ["boxmask"],
                         to=TensorProto.FLOAT16),                   # (1,1,10,10)
        # box row/col presence (col vectors), clamp to {0,1}
        helper.make_node("ReduceSum", ["boxmask"], ["rowsum"], axes=[3],
                         keepdims=1),                               # (1,1,10,1)
        helper.make_node("ReduceSum", ["boxmask"], ["colsum"], axes=[2],
                         keepdims=1),                               # (1,1,1,10)
        helper.make_node("Reshape", ["colsum", "rs_col"], ["colcol"]),  # (1,1,10,1)
        helper.make_node("Clip", ["rowsum", "zero", "one"], ["rowany"]),
        helper.make_node("Clip", ["colcol", "zero", "one"], ["colany"]),
        # first/last true index one-hots
        helper.make_node("MatMul", ["Sp1", "rowany"], ["rdown"]),
        helper.make_node("MatMul", ["Sm1", "rowany"], ["rup"]),
        helper.make_node("Sub", ["rowany", "rdown"], ["r0d"]),
        helper.make_node("Sub", ["rowany", "rup"], ["r1d"]),
        helper.make_node("Clip", ["r0d", "zero", "one"], ["r0oh"]),
        helper.make_node("Clip", ["r1d", "zero", "one"], ["r1oh"]),
        helper.make_node("MatMul", ["Sp1", "colany"], ["cdown"]),
        helper.make_node("MatMul", ["Sm1", "colany"], ["cup"]),
        helper.make_node("Sub", ["colany", "cdown"], ["c0d"]),
        helper.make_node("Sub", ["colany", "cup"], ["c1d"]),
        helper.make_node("Clip", ["c0d", "zero", "one"], ["c0oh"]),
        helper.make_node("Clip", ["c1d", "zero", "one"], ["c1oh"]),
        # shifted target one-hots (col vectors)
        helper.make_node("MatMul", ["Sp1", "r0oh"], ["r0p"]),  # r0+1
        helper.make_node("MatMul", ["Sp1", "r1oh"], ["r1p"]),  # r1+1
        helper.make_node("MatMul", ["Sm1", "r1oh"], ["r1m"]),  # r1-1
        helper.make_node("MatMul", ["Sm1", "r0oh"], ["r0m"]),  # r0-1
        helper.make_node("MatMul", ["Sp1", "c0oh"], ["c0p"]),  # c0+1
        helper.make_node("MatMul", ["Sp1", "c1oh"], ["c1p"]),  # c1+1
        helper.make_node("MatMul", ["Sm1", "c1oh"], ["c1m"]),  # c1-1
        helper.make_node("MatMul", ["Sm1", "c0oh"], ["c0m"]),  # c0-1
        # row vectors for outer products
        helper.make_node("Reshape", ["r0p", "rs_row"], ["r0pR"]),
        helper.make_node("Reshape", ["r1m", "rs_row"], ["r1mR"]),
        helper.make_node("Reshape", ["c1p", "rs_row"], ["c1pR"]),
        helper.make_node("Reshape", ["c0m", "rs_row"], ["c0mR"]),
        # Rrow = outer(r1p,r0p)+outer(r0m,r1m)   (out_r <- in_r)
        helper.make_node("MatMul", ["r1p", "r0pR"], ["Rrow1"]),
        helper.make_node("MatMul", ["r0m", "r1mR"], ["Rrow2"]),
        helper.make_node("Add", ["Rrow1", "Rrow2"], ["Rrow"]),
        # Rcol^T = outer(c0p,c1p)+outer(c1m,c0m)
        helper.make_node("MatMul", ["c0p", "c1pR"], ["RcolT1"]),
        helper.make_node("MatMul", ["c1m", "c0mR"], ["RcolT2"]),
        helper.make_node("Add", ["RcolT1", "RcolT2"], ["RcolT"]),
        # marker value map = grid with box cells removed
        helper.make_node("Sub", ["one", "boxmask"], ["nb"]),       # (1,1,10,10)
        helper.make_node("Mul", ["grid", "nb"], ["Vmark"]),        # (1,1,10,10)
        # relocate: Vout = Rrow @ Vmark @ Rcol^T
        helper.make_node("MatMul", ["Rrow", "Vmark"], ["Vt"]),     # (1,1,10,10)
        helper.make_node("MatMul", ["Vt", "RcolT"], ["Vmoved"]),   # (1,1,10,10)
        # add box value back: V = Vmoved + boxcolor*boxmask
        helper.make_node("Mul", ["boxmask", "bc4"], ["boxval"]),   # (1,1,10,10)
        helper.make_node("Add", ["Vmoved", "boxval"], ["V10"]),    # (1,1,10,10) f16
        # value map -> uint8, pad to 30x30 (sentinel 99), decode with one Equal
        helper.make_node("Cast", ["V10"], ["V10u"], to=TensorProto.UINT8),  # (1,1,10,10)
        helper.make_node("Pad", ["V10u", "pads", "sent"], ["Vpad"]),  # (1,1,30,30) u8
        helper.make_node("Equal", ["Vpad", "K"], ["output"]),      # (1,10,30,30) bool
    ]

    graph = helper.make_graph(
        nodes, "t228_box_reflect",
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
