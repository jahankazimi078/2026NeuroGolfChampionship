#!/usr/bin/env python3
"""Task 342 minimal rebuild: collapse 4 scattered pixels onto a 2x2 block by quadrant.

Rule (verified 266/266 in numpy): the input has one 2x2 block of color 8 and
exactly four scattered single-color pixels, one in each quadrant (above/below x
left/right) of the block (no scattered pixel ever shares a block row or column).
The output is all-zero except the 2x2 block region, whose four corner cells take
the color of the scattered pixel lying toward that corner: block top-left cell =
color of the up-left pixel, top-right = up-right, bottom-left = down-left,
bottom-right = down-right. All examples (train+test+262 arc-gen) are exactly 10x10.

Construction (opset 12). The input is FREE. The whole computation runs on the
fixed 10x10 grid; only V30 (the 1x1-conv value grid, sliced to 10x10) and the
length-10 vectors / 10x10 M are intermediates. Strict tri matrices Ls(b<a),Us(b>a).
  V30 = Conv1x1(input, colw=[0..7,0,9]) -> slice (1,1,10,10) value grid (block=0)
  b8  = Slice input ch8 spatial 0:10 -> (1,1,10,10)
  brow=ReduceMax_cols(b8) bcol=ReduceMax_rows(b8) (10,)
  la=(Ls@brow==0) ua=(Us@brow==0) lc=(Ls@bcol==0) uc=(Us@bcol==0)
  R0=brow*la R1=brow*ua C0=bcol*lc C1=bcol*uc
  ra=la*(1-brow) rb=ua*(1-brow) ca=lc*(1-bcol) cb=uc*(1-bcol)
  TL=ra@V@ca TR=ra@V@cb BL=rb@V@ca BR=rb@V@cb     four quadrant scalar colours
  top=C0*TL+C1*TR  bot=C0*BL+C1*BR
  M=[R0 R1]@[top;bot] (10,2)@(2,10) -> 10x10 value grid
  Mu=Cast uint8 -> static Pad to (1,1,30,30) with sentinel 250
  out = Equal(Mpad, [0..9])   FREE bool output (pad region matches no channel)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task342.onnx"
TASK = 342
N = 10


def build():
    colw = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 9], np.float32).reshape(1, 10)
    Ls = np.tril(np.ones((N, N), np.float32), -1)   # strict b<a
    Us = np.triu(np.ones((N, N), np.float32), 1)    # strict b>a
    rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(colw, "colw"),               # (1,10)
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "slax"),
        numpy_helper.from_array(np.array([0, 8, 0, 0], np.int64), "s8b"),
        numpy_helper.from_array(np.array([1, 9, N, N], np.int64), "e9b"),
        numpy_helper.from_array(Ls, "Ls"),
        numpy_helper.from_array(Us, "Us"),
        numpy_helper.from_array(np.array(0.0, np.float32), "z"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array([1, 1, N, N], np.int64), "sh4d"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(250, np.uint8), "sent"),
        numpy_helper.from_array(rng, "rng"),
        # pad length-10 row vector to length-30 (zeros) for contracting input H
        numpy_helper.from_array(np.array([0, 20], np.int64), "rpad"),
        # slice length-30 -> length-10
        numpy_helper.from_array(np.array([0], np.int64), "z0"),
        numpy_helper.from_array(np.array([N], np.int64), "tenv"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
    ]

    nodes = [
        helper.make_node("Slice", ["input", "s8b", "e9b", "slax"], ["b8"]),  # (1,1,10,10)
        helper.make_node("ReduceMax", ["b8"], ["brow"], axes=[0, 1, 3], keepdims=0),  # (10,)
        helper.make_node("ReduceMax", ["b8"], ["bcol"], axes=[0, 1, 2], keepdims=0),  # (10,)
        helper.make_node("MatMul", ["Ls", "brow"], ["lar"]),
        helper.make_node("MatMul", ["Us", "brow"], ["uar"]),
        helper.make_node("MatMul", ["Ls", "bcol"], ["lac"]),
        helper.make_node("MatMul", ["Us", "bcol"], ["uac"]),
        helper.make_node("Equal", ["lar", "z"], ["la_b"]),
        helper.make_node("Equal", ["uar", "z"], ["ua_b"]),
        helper.make_node("Equal", ["lac", "z"], ["lc_b"]),
        helper.make_node("Equal", ["uac", "z"], ["uc_b"]),
        helper.make_node("Cast", ["la_b"], ["la"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["ua_b"], ["ua"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["lc_b"], ["lc"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["uc_b"], ["uc"], to=TensorProto.FLOAT),
        helper.make_node("Sub", ["one", "brow"], ["nbr"]),
        helper.make_node("Sub", ["one", "bcol"], ["nbc"]),
        helper.make_node("Mul", ["brow", "la"], ["R0"]),
        helper.make_node("Mul", ["brow", "ua"], ["R1"]),
        helper.make_node("Mul", ["bcol", "lc"], ["C0"]),
        helper.make_node("Mul", ["bcol", "uc"], ["C1"]),
        helper.make_node("Mul", ["la", "nbr"], ["ra"]),
        helper.make_node("Mul", ["ua", "nbr"], ["rb"]),
        helper.make_node("Mul", ["lc", "nbc"], ["ca"]),
        helper.make_node("Mul", ["uc", "nbc"], ["cb"]),
        # contract input over H with quadrant-row indicator (padded to length 30),
        # then collapse channels by colw to get the quadrant value profile.
        helper.make_node("Pad", ["ra", "rpad"], ["ra30"]),  # (30,)
        helper.make_node("Pad", ["rb", "rpad"], ["rb30"]),
        helper.make_node("MatMul", ["ra30", "input"], ["raI"]),  # (1,10,30)
        helper.make_node("MatMul", ["rb30", "input"], ["rbI"]),
        helper.make_node("MatMul", ["colw", "raI"], ["raV30c"]),  # (1,1,30)
        helper.make_node("MatMul", ["colw", "rbI"], ["rbV30c"]),
        helper.make_node("Squeeze", ["raV30c"], ["raV30"], axes=[0, 1]),  # (30,)
        helper.make_node("Squeeze", ["rbV30c"], ["rbV30"], axes=[0, 1]),
        helper.make_node("Slice", ["raV30", "z0", "tenv", "ax0"], ["raV"]),  # (10,)
        helper.make_node("Slice", ["rbV30", "z0", "tenv", "ax0"], ["rbV"]),
        helper.make_node("MatMul", ["raV", "ca"], ["TL"]),  # scalar
        helper.make_node("MatMul", ["raV", "cb"], ["TR"]),
        helper.make_node("MatMul", ["rbV", "ca"], ["BL"]),
        helper.make_node("MatMul", ["rbV", "cb"], ["BR"]),
        helper.make_node("Mul", ["C0", "TL"], ["c0tl"]),
        helper.make_node("Mul", ["C1", "TR"], ["c1tr"]),
        helper.make_node("Mul", ["C0", "BL"], ["c0bl"]),
        helper.make_node("Mul", ["C1", "BR"], ["c1br"]),
        helper.make_node("Add", ["c0tl", "c1tr"], ["top"]),
        helper.make_node("Add", ["c0bl", "c1br"], ["bot"]),
        helper.make_node("Unsqueeze", ["R0"], ["R0u"], axes=[1]),
        helper.make_node("Unsqueeze", ["R1"], ["R1u"], axes=[1]),
        helper.make_node("Concat", ["R0u", "R1u"], ["Rmat"], axis=1),  # (10,2)
        helper.make_node("Unsqueeze", ["top"], ["topu"], axes=[0]),
        helper.make_node("Unsqueeze", ["bot"], ["botu"], axes=[0]),
        helper.make_node("Concat", ["topu", "botu"], ["Cmat"], axis=0),  # (2,10)
        helper.make_node("MatMul", ["Rmat", "Cmat"], ["M2"]),  # (10,10)
        helper.make_node("Cast", ["M2"], ["Mu2"], to=TensorProto.UINT8),
        helper.make_node("Reshape", ["Mu2", "sh4d"], ["Mu"]),  # (1,1,10,10)
        helper.make_node("Pad", ["Mu", "pads", "sent"], ["Mpad"]),  # (1,1,30,30)
        helper.make_node("Equal", ["Mpad", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t342",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} cost={None if mem is None else mem+params} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
