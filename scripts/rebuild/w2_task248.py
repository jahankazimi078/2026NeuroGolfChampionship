#!/usr/bin/env python3
"""Task 248 minimal rebuild: bouncing-ball diagonal path, depends only on width W.

Rule (verified 13/13 in numpy): input is a 10xW grid (W in 2..10) with a single 1
at the bottom-left (9,0); output draws the ball's bouncing diagonal path -- a
triangular wave of column position vs row, starting at (9,0) and moving up.  The
path depends ONLY on W.  W is recoverable from the input because the background
(color-0) one-hot fills the whole 10xW grid: total sum over all channels = 10*W.

Graph (opset 12).  W one-hot -> table lookup of the precomputed 10x10 path plane;
a single value-map V is built and decoded by one Equal:
  tot    = ReduceSum(input)                              ()      = 10*W
  sel    = Equal(tot, widths[20..100])                  (9,) bool   W one-hot
  selH   = Cast(sel -> fp16)                            (9,)
  path   = MatMul(selH(1,9), T(9,100))                  (1,100) fp16
  path10 = Reshape(path, (1,1,10,10))
  pad    = Pad(path10, [..,20,20])                      (1,1,30,30) fp16
  pres   = ReduceMax(input, axes=[1])                   (1,1,30,30) fp16  (1 in-grid)
  V      = pad + 5*(1 - pres)                           (1,1,30,30) fp16
           = pad + (5 - 5*pres) folded as one Add over Mul/Sub
  out    = Equal(V, K(1,10,1,1))                        (1,10,30,30) bool  (FREE)
K = [0,1,2,3,4,6,7,8,9,10]: ch0 fires where V==0 (in-grid non-path), ch1 where
V==1 (path); outside grid V==5 matches no channel; channels 2..9 never fire.
Table T is the 9x10x10 set of path planes (900 params, 90 nonzeros).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task248.onnx"
TASK = 248


def path_plane(W):
    o = np.zeros((10, W), np.float32)
    period = 2 * (W - 1)
    for r in range(10):
        s = 9 - r
        m = s % period
        col = m if m <= W - 1 else period - m
        o[r, col] = 1.0
    return o


def col_idx(W):
    cols = np.zeros(10, np.float32)
    period = 2 * (W - 1)
    for r in range(10):
        s = 9 - r
        m = s % period
        cols[r] = m if m <= W - 1 else period - m
    return cols


def build():
    # Small tables keyed by the width one-hot (W in 2..10):
    #   C[k, r] = path column at row r for W=k+2   (9x10)
    #   Wvec[k] = W                                (9,)  -> grid-extent threshold
    C = np.stack([col_idx(W) for W in range(2, 11)]).astype(np.float32)  # (9,10)
    Wvec = np.arange(2, 11, dtype=np.float32).reshape(9, 1)              # (9,1)
    widths = (np.arange(2, 11, dtype=np.float32) * 10.0)                 # 20..100
    carange = np.arange(10, dtype=np.float16).reshape(1, 1, 1, 10)
    K = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9, 10],
                 np.uint8).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(widths.astype(np.float32), "widths"),
        numpy_helper.from_array(C.astype(np.float16), "C"),
        numpy_helper.from_array(Wvec.astype(np.float16), "Wvec"),
        numpy_helper.from_array(carange, "carange"),
        numpy_helper.from_array(
            np.array([1, 1, 10, 1], np.int64), "shpcol"),
        numpy_helper.from_array(
            np.array([1, 1, 1, 1], np.int64), "shpw"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(5, np.uint8), "padval"),
        numpy_helper.from_array(np.array(5, np.uint8), "five"),
        numpy_helper.from_array(K, "K"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["tot"],
                         axes=[0, 1, 2, 3], keepdims=0),
        helper.make_node("Equal", ["tot", "widths"], ["sel"]),
        helper.make_node("Cast", ["sel"], ["selH"], to=TensorProto.FLOAT16),
        helper.make_node("Unsqueeze", ["selH"], ["sel2"], axes=[0]),  # (1,9)
        helper.make_node("MatMul", ["sel2", "C"], ["colrow"]),    # (1,10) path col/row
        helper.make_node("Reshape", ["colrow", "shpcol"], ["colsel"]),  # (1,1,10,1)
        helper.make_node("MatMul", ["sel2", "Wvec"], ["wflat"]),  # (1,1) = W
        helper.make_node("Reshape", ["wflat", "shpw"], ["W"]),    # (1,1,1,1)
        # path cell <-> col index == colsel[row]; outside grid <-> col >= W
        helper.make_node("Equal", ["carange", "colsel"], ["pathm"]),    # (1,1,10,10)
        helper.make_node("GreaterOrEqual", ["carange", "W"], ["outm"]),  # (1,1,10,10)
        helper.make_node("Cast", ["pathm"], ["pathu"], to=TensorProto.UINT8),
        helper.make_node("Where", ["outm", "five", "pathu"], ["V10"]),   # 5 / 1 / 0
        helper.make_node("Pad", ["V10", "pads", "padval"], ["V"]),       # (1,1,30,30) u8
        helper.make_node("Equal", ["V", "K"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t248_bounce",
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
