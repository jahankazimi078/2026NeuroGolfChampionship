#!/usr/bin/env python3
"""Task 92 minimal rebuild: connect same-color dot pairs with straight lines.

Rule (verified 265/265 in numpy): each nonzero color appears as exactly two
dots that share a row OR a column. Connect the two dots with a straight line
of that color (segment between and including the dots). Where a vertical line
crosses a horizontal line, the vertical color wins.

Projection method (no (1,10,30,30) intermediates -- everything is (10,30) or
(30,30)). Per channel k:
  rowcount[k,r] = #dots of k in row r ;  hrow[k,r] = (rowcount==2)  -> k's
                 horizontal pair lives in row r (at most one row per channel).
  colproj[k,c]  = max over rows = 1 at each column holding a k-dot.
  colbetween[k,c] = (prefix>0)&(suffix>0) over columns of colproj  -> the
                 inclusive column span of k's dots.
The horizontal line colour grid is the sum over channels of the outer product
of the (coloured) row indicator and the column span:
  Hln[r,c] = sum_k (k*hrow[k,r]) * colbetween[k,c]   ==  P^T @ colbetween
Because each row has at most one horizontal pair, only one k contributes per
cell, so Hln is exactly the segment colour (0 off-segment). Vertical is the
symmetric transpose. Vertical overrides horizontal; in-grid background -> 0;
pad -> 99 (matches no output channel). Final Equal vs [0..9] is the free output.

All matmuls are tiny (30x30, 10x30); fp16 is exact (sums stay <=2 along a row /
column and the final cross-channel sum has a single nonzero term).
Graph: opset 12, ir_version 8.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task092.onnx"
TASK = 92
N = 30


def build():
    U = np.triu(np.ones((N, N), np.float16))            # U[i,j]=1 if j>=i
    L = np.tril(np.ones((N, N), np.float16))            # L = U^T
    cv = np.arange(10, dtype=np.float16).reshape(10, 1)   # colour weight (10,1)
    rng = np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(np.array([2.0], np.float16), "two16"),
        numpy_helper.from_array(np.array([0.0], np.float16), "zero"),
        numpy_helper.from_array(np.array(99, np.float16), "sent"),
        numpy_helper.from_array(cv, "cv"),
        numpy_helper.from_array(U, "U"),
        numpy_helper.from_array(L, "L"),
        numpy_helper.from_array(np.array([10, 30], np.int64), "sh_10_30"),
        numpy_helper.from_array(rng, "rng"),
    ]
    nodes = [
        # Two projections on the free fp32 input drive everything; reshape to
        # 2D (10,30) channel-major matrices so all later ops are tiny.
        helper.make_node("ReduceMax", ["input"], ["colproj32"], axes=[2],
                         keepdims=0),                       # (1,10,30) cols hit
        helper.make_node("ReduceMax", ["input"], ["rowproj32"], axes=[3],
                         keepdims=0),                       # (1,10,30) rows hit
        helper.make_node("Cast", ["colproj32"], ["cp1"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["rowproj32"], ["rp1"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["cp1", "sh_10_30"], ["cp"]),   # (10,30)[k,c]
        helper.make_node("Reshape", ["rp1", "sh_10_30"], ["rp"]),   # (10,30)[k,r]
        # h-pair channels have 2 distinct columns; v-pair channels have 2 rows.
        helper.make_node("ReduceSum", ["cp"], ["ncol"], axes=[1], keepdims=1),
        helper.make_node("ReduceSum", ["rp"], ["nrow"], axes=[1], keepdims=1),
        helper.make_node("Equal", ["ncol", "two16"], ["hpairb"]),  # (10,1)
        helper.make_node("Equal", ["nrow", "two16"], ["vpairb"]),
        helper.make_node("Cast", ["hpairb"], ["hpair"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["vpairb"], ["vpair"], to=TensorProto.FLOAT16),
        # column / row span via cumsum-min (already 0/1 on real colour channels)
        helper.make_node("MatMul", ["cp", "U"], ["cpre"]),    # (10,30) col prefix
        helper.make_node("MatMul", ["cp", "L"], ["csuf"]),
        helper.make_node("Min", ["cpre", "csuf"], ["CB"]),    # (10,30) col span
        helper.make_node("MatMul", ["rp", "U"], ["rpre"]),    # (10,30) row prefix
        helper.make_node("MatMul", ["rp", "L"], ["rsuf"]),
        helper.make_node("Min", ["rpre", "rsuf"], ["RB"]),    # (10,30) row span
        # ---- horizontal ----  P[k,r] = cv[k] * hpair[k] * rp[k,r]
        helper.make_node("Mul", ["rp", "hpair"], ["hrow"]),       # (10,30)
        helper.make_node("Mul", ["hrow", "cv"], ["P"]),           # coloured
        # Gemm transA gives P^T @ CB = (30,30); contracts channel axis k
        helper.make_node("Gemm", ["P", "CB"], ["Hln"], transA=1),
        # ---- vertical ----  Q[k,c] = cv[k] * vpair[k] * cp[k,c]
        helper.make_node("Mul", ["cp", "vpair"], ["vcol"]),       # (10,30)
        helper.make_node("Mul", ["vcol", "cv"], ["Q"]),           # coloured
        helper.make_node("Gemm", ["RB", "Q"], ["Vln"], transA=1),  # (30,30)
        # ---- in-grid row / col extent (rectangle = rowin (x) colin) ----
        helper.make_node("ReduceMax", ["rp"], ["rowin"], axes=[0],
                         keepdims=1),                       # (1,30) over channels
        helper.make_node("ReduceMax", ["cp"], ["colin"], axes=[0],
                         keepdims=1),                       # (1,30)
        helper.make_node("Greater", ["rowin", "zero"], ["rowp"]),  # (1,30) rows
        helper.make_node("Greater", ["colin", "zero"], ["colp"]),  # (1,30) cols
        helper.make_node("Transpose", ["rowp"], ["rowpT"], perm=[1, 0]),  # (30,1)
        helper.make_node("And", ["rowpT", "colp"], ["gridpos"]),   # (30,30)
        # ---- combine: vertical wins; in-grid bg -> 0; pad -> sentinel ----
        helper.make_node("Equal", ["Vln", "zero"], ["Vz"]),     # no vertical here
        helper.make_node("Where", ["Vz", "Hln", "Vln"], ["merged"]),  # V wins
        helper.make_node("Where", ["gridpos", "merged", "sent"], ["oidx"]),
        # Equal broadcasts (30,30) vs rng (1,10,1,1) -> (1,10,30,30) bool output
        helper.make_node("Equal", ["oidx", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t092_connect",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
