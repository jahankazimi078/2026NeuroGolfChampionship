#!/usr/bin/env python3
"""Task 084 minimal rebuild: anti-diagonal + bottom bar on a colored left column.

Rule (verified 175/175 numpy on train+test+arc-gen): input is an N x N grid whose
left column (col 0) is a single color C in 1..9, everything else 0. Output keeps
col0 = C, draws an anti-diagonal of color 2 on cells where r+c == N-1 and c >= 1,
and a bottom row of color 4 on cells r == N-1, 1 <= c < N; all other inside cells 0.

Graph (opset 12): build a (30,30) uint8 code map M (cell -> output color, 201
outside grid) using 1-D int32 index grids (so no full-grid int intermediate is
materialised) plus bool masks and a Where chain, then one final
Equal(M, [0..9]) -> (1,10,30,30) bool output (the output tensor is FREE).

Per-row anti-diagonal column = N-1-r, so diag = (cg == N-1-rg) without an r+c grid.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task084.onnx"
TASK = 84


def build():
    K = 21  # working canvas (max grid side is 21); M padded to 30x30 at the end
    rg = np.arange(K, dtype=np.int32).reshape(K, 1)
    cg = np.arange(K, dtype=np.int32).reshape(1, K)
    init = [
        numpy_helper.from_array(np.array([1, 1], np.int64), "s11"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "i00"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(rg, "rg"),
        numpy_helper.from_array(cg, "cg"),
        numpy_helper.from_array(
            np.array([0, 0, 30 - K, 30 - K], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "chan"),
        numpy_helper.from_array(np.array(1, np.int32), "one"),
        numpy_helper.from_array(np.array(0, np.int32), "zero"),
        numpy_helper.from_array(np.array(2, np.uint8), "two"),
        numpy_helper.from_array(np.array(4, np.uint8), "four"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(201, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # side length N (int32 scalar) = sqrt(area); area = total present cells.
        helper.make_node("ReduceSum", ["input"], ["area"], keepdims=0),
        helper.make_node("Sqrt", ["area"], ["Nf"]),
        helper.make_node("Cast", ["Nf"], ["N"], to=TensorProto.INT32),
        helper.make_node("Sub", ["N", "one"], ["Nm1"]),
        # color C at row0/col0 -> uint8 scalar (single (1,10,1,1) slice)
        helper.make_node("Slice", ["input", "i00", "s11", "ax23"], ["c10"]),
        helper.make_node("Mul", ["c10", "chan"], ["cprod"]),
        helper.make_node("ReduceSum", ["cprod"], ["Cf"], keepdims=0),
        helper.make_node("Cast", ["Cf"], ["C"], to=TensorProto.UINT8),
        # per-row diagonal column = Nm1 - rg  (30,1) int32, tiny
        helper.make_node("Sub", ["Nm1", "rg"], ["dcol"]),
        # bool masks. diag = (cg == N-1-r): for r<N-1 this implies cg>=1, and the
        # only spurious cell is (N-1,0) which the col0 Where overrides last, so no
        # explicit cge1 is needed for the diagonal.
        helper.make_node("Greater", ["cg", "zero"], ["cge1"]),        # (1,30)
        helper.make_node("Less", ["cg", "N"], ["cltN"]),              # (1,30)
        helper.make_node("And", ["cge1", "cltN"], ["cmid"]),          # (1,30)
        helper.make_node("Equal", ["cg", "dcol"], ["diag"]),          # (30,30)
        helper.make_node("Equal", ["rg", "Nm1"], ["r_eq"]),           # (30,1)
        helper.make_node("And", ["r_eq", "cmid"], ["bot"]),           # (30,30)
        helper.make_node("Less", ["rg", "N"], ["rltN"]),              # (30,1)
        helper.make_node("And", ["rltN", "cltN"], ["inside"]),        # (30,30)
        helper.make_node("Equal", ["cg", "zero"], ["c0"]),            # (1,30)
        helper.make_node("And", ["c0", "rltN"], ["col0"]),            # (30,30)
        # build code map M via Where chain (uint8)
        helper.make_node("Where", ["inside", "u0", "sent"], ["M0"]),  # base
        helper.make_node("Where", ["bot", "four", "M0"], ["M1"]),
        helper.make_node("Where", ["diag", "two", "M1"], ["M2"]),
        helper.make_node("Where", ["col0", "C", "M2"], ["M"]),
        # pad working canvas up to 30x30 with the outside sentinel
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        # one-hot via Equal (output tensor is FREE, any dtype)
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t084_antidiag_bar",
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
    build()
    verify()
