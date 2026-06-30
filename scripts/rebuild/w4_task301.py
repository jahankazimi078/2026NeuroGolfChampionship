#!/usr/bin/env python3
"""Task 301 minimal rebuild: sort single-color row-bars by length.

Rule (verified 266/266 in numpy): each input row is a single-color horizontal
bar of `cnt` nonzero cells. Output reorders rows so bar length is ascending
top->bottom (stable for ties = original row order), each bar right-aligned to the
grid width W (occupies columns [W-cnt, W)). Bar color is preserved.

Graph (opset 12): reduce input over width early; compute per-row count, color,
stable ascending rank (via a single boolean precedence matrix), permute, draw
right-aligned bars into a (30,30) color grid M (sentinel -1 outside the valid
HxW region), then Equal vs a (1,10,1,1) color range to emit the one-hot output
(output tensor is FREE). fp16 used for the (30,30) arithmetic tensors (all values
are small integers, exact in fp16) to halve intermediate memory.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task301.onnx"
TASK = 301
N = 30
F16 = TensorProto.FLOAT16


def build():
    chrow = np.arange(10, dtype=np.float16).reshape(1, 10, 1)
    lowerb = np.tril(np.ones((N, N), bool), -1)              # (30,30) bool j<i
    posf = np.arange(N, dtype=np.float16).reshape(N, 1)
    pos4 = np.arange(N, dtype=np.float16).reshape(1, 1, N, 1)
    widrow4 = np.arange(N, dtype=np.float16).reshape(1, 1, 1, N)
    rng = np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(chrow, "chrow"),
        numpy_helper.from_array(lowerb, "lowerb"),
        numpy_helper.from_array(posf, "posf"),
        numpy_helper.from_array(pos4, "pos4"),
        numpy_helper.from_array(widrow4, "widrow4"),
        numpy_helper.from_array(rng, "rng"),
        numpy_helper.from_array(np.array([1000.0], np.float16), "big"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(np.array(-1.0, np.float16), "neg1"),
        numpy_helper.from_array(np.array([N, 1], np.int64), "shp30_1"),
        numpy_helper.from_array(np.array([1, N], np.int64), "shp1_30"),
        numpy_helper.from_array(np.array([1, 1, N, 1], np.int64), "shp_col"),
        numpy_helper.from_array(np.array([1, 1, 1, 1], np.int64), "shp_sc"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0c"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
    ]

    nodes = [
        # ---- small stage kept in fp32 (these (1,10,30)/(1,30)/(30,1) tensors are
        # cheap; only the (30,30) matrices and 4D grid are cast to fp16) ----
        # one fp32 reduction over width: per-(channel,row) cell count
        helper.make_node("ReduceSum", ["input"], ["rsumA"], axes=[3], keepdims=0),  # (1,10,30)
        helper.make_node("ReduceMax", ["input"], ["colp"], axes=[1, 2], keepdims=0),  # (1,30) cols
        helper.make_node("Cast", ["rsumA"], ["rsum"], to=F16),
        # presence per (channel,row): rsum>0  (derive instead of a 2nd reduction)
        helper.make_node("Greater", ["rsum", "zero"], ["rmaxb"]),  # (1,10,30) bool
        helper.make_node("Cast", ["rmaxb"], ["rmax"], to=F16),
        helper.make_node("ReduceSum", ["colp"], ["Wv"], axes=[1], keepdims=1),  # (1,1)
        helper.make_node("Cast", ["Wv"], ["Wvf"], to=F16),
        helper.make_node("Reshape", ["Wvf", "shp_sc"], ["Wv4"]),  # (1,1,1,1) fp16
        helper.make_node("ReduceSum", ["rsum"], ["totalfill"], axes=[1], keepdims=0),  # (1,30)
        helper.make_node("Slice", ["rsum", "ax0c", "ax1", "ax1"], ["ch0"]),  # (1,1,30)
        helper.make_node("Reshape", ["ch0", "shp1_30"], ["ch0r"]),
        helper.make_node("Sub", ["totalfill", "ch0r"], ["cntrow"]),  # (1,30)
        helper.make_node("Reshape", ["cntrow", "shp30_1"], ["cnt"]),  # (30,1) fp16
        helper.make_node("Mul", ["rmax", "chrow"], ["chr"]),  # (1,10,30) fp16
        helper.make_node("ReduceMax", ["chr"], ["colvalr"], axes=[1], keepdims=0),  # (1,30)
        helper.make_node("Reshape", ["colvalr", "shp30_1"], ["colval"]),  # (30,1) fp16
        helper.make_node("Reshape", ["totalfill", "shp30_1"], ["rowfill"]),  # (30,1)
        helper.make_node("Equal", ["rowfill", "zero"], ["ispad"]),  # (30,1) bool
        helper.make_node("Not", ["ispad"], ["realb"]),
        helper.make_node("Cast", ["realb"], ["realf"], to=F16),
        helper.make_node("ReduceSum", ["realf"], ["numreal"], axes=[0], keepdims=1),  # (1,1)
        helper.make_node("Reshape", ["numreal", "shp_sc"], ["numreal4"]),  # (1,1,1,1)
        # key = cnt or big(pad)  (fp16, (30,1))
        helper.make_node("Where", ["ispad", "big", "cnt"], ["key"]),  # (30,1)
        helper.make_node("Reshape", ["key", "shp1_30"], ["keyT"]),  # (1,30)
        # precedence matrix prec[i,j] = key_j<key_i OR (key_j==key_i AND j<i)
        helper.make_node("Less", ["keyT", "key"], ["ltb"]),  # (30i,30j) bool
        helper.make_node("Equal", ["keyT", "key"], ["eqb"]),
        helper.make_node("And", ["eqb", "lowerb"], ["tieb"]),
        helper.make_node("Or", ["ltb", "tieb"], ["precb"]),  # (30,30) bool
        helper.make_node("Cast", ["precb"], ["precf"], to=F16),
        helper.make_node("ReduceSum", ["precf"], ["rank"], axes=[1], keepdims=1),  # (30,1)
        helper.make_node("Reshape", ["rank", "shp1_30"], ["rankT"]),  # (1,30)
        helper.make_node("Equal", ["rankT", "posf"], ["Pmb"]),  # (30p,30r) bool
        helper.make_node("Cast", ["Pmb"], ["Pm"], to=F16),
        helper.make_node("MatMul", ["Pm", "colval"], ["scol"]),  # (30,1)
        helper.make_node("MatMul", ["Pm", "cnt"], ["scnt"]),  # (30,1)
        # reshape per-position vectors to 4D (1,1,30,1) so the grid tail is 4D and
        # we never materialise a second full (30,30) reshape of M.
        helper.make_node("Reshape", ["scol", "shp_col"], ["scol4"]),  # (1,1,30,1)
        helper.make_node("Reshape", ["scnt", "shp_col"], ["scnt4"]),  # (1,1,30,1)
        # cell is "on" iff: bar region (Wv-scnt <= w < Wv) AND valid row (p<numreal).
        # w<Wv is implied by w<Wv (ltW); p<numreal implied since real rows have
        # scnt>0 -> start<Wv; but pad/empty positions get scnt=0 -> start==Wv ->
        # geL&ltW empty anyway. Still gate by validp for the all-zero-row case.
        helper.make_node("Sub", ["Wv4", "scnt4"], ["start"]),  # (1,1,30,1)
        helper.make_node("GreaterOrEqual", ["widrow4", "start"], ["geL"]),  # (1,1,30,30)
        helper.make_node("Less", ["widrow4", "Wv4"], ["ltW"]),  # (1,1,1,30)
        helper.make_node("Less", ["pos4", "numreal4"], ["validp"]),  # (1,1,30,1)
        helper.make_node("And", ["ltW", "validp"], ["valid"]),  # (1,1,30,30) in-grid
        helper.make_node("And", ["geL", "valid"], ["barcells"]),  # (1,1,30,30) bar
        helper.make_node("Where", ["valid", "zero", "neg1"], ["bg"]),  # 0 in-grid else -1
        helper.make_node("Where", ["barcells", "scol4", "bg"], ["M4"]),  # (1,1,30,30)
        helper.make_node("Equal", ["M4", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t301_sortbars",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
