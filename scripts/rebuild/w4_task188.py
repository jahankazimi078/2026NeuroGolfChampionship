#!/usr/bin/env python3
"""Task 188 minimal rebuild: de-duplicate a 1x2 (horizontal) or 2x1 (vertical) tiling.

Rule (verified 266/266 in numpy): the input grid is two identical copies of a
tile, side-by-side (left half == right half) OR stacked (top half == bottom
half). Output is one copy. Horizontal split (W even AND left half == right half)
is preferred; otherwise the vertical split (top half) is taken. The only
shape-ambiguous case is the square 4x4 grid, which is correctly disambiguated by
the content comparison below.

All shapes static (1,10,30,30). Width/height come straight out of Conv kernels
(no 30x30 presence intermediate). Color comparison uses a single-channel uint8
grid C (color+1 at real cells, 0 in padding). Final masking uses a bool keep
grid + Where so no 30x30 float keep tensor is materialised.

Graph (opset 12):
  Cf   = Conv(input, chvals+1)         (1,1,30,30) f32 -> color+1
  C    = Cast(Cf -> uint8)             (1,1,30,30) u8
  Wrow = Conv(input, ones(1,10,1,30))  (1,1,30,1)  f32 per-row present count
  W    = ReduceMax(Wrow, axis=2)       () width
  Hcol = Conv(input, ones(1,10,30,1))  (1,1,1,30)  f32 per-col present count
  H    = ReduceMax(Hcol, axis=3)       () height
  halfW= Floor(W*0.5); parityW = W-2*halfW   (0 iff W even)
  Hmask= Less(cols*2, W)  (1,1,1,30) bool  keep left cols
  Vmask= Less(rows*2, H)  (1,1,30,1) bool  keep top rows
  idxc = Cast(Clip(cols+halfW,0,29)->i64) squeezed to (30,)
  Cg   = Gather(C, idxc, axis=3)       (1,1,30,30) u8  C shifted left by halfW
  same = Equal(C, Cg)                  (1,1,30,30) bool
  miss = And(Hmask, Not(same))         (1,1,30,30) bool  left-half mismatch
  mmax = ReduceMax(Cast(miss,u8))      () 1 iff any left-half mismatch
  hsB  = (mmax==0) AND (parityW==0)    scalar bool   horizontal split valid
  keepB= (hsB & Hmask) | (~hsB & Vmask)   (1,1,30,30) bool
  output = Where(keepB, input, 0)      (1,10,30,30) f32  (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task188.onnx"
TASK = 188


def build():
    chw = (np.arange(10, dtype=np.float32) + 1.0).reshape(1, 10, 1, 1)
    cols = np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30)
    rows = np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1)

    init = [
        numpy_helper.from_array(chw, "chw"),
        numpy_helper.from_array(cols, "cols"),
        numpy_helper.from_array(rows, "rows"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(29.0, np.float32), "c29"),
        numpy_helper.from_array(np.array(0, np.uint8), "zu8"),
        numpy_helper.from_array(np.array(1, np.uint8), "oneU"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "chw"], ["Cf"]),
        helper.make_node("Cast", ["Cf"], ["C"], to=TensorProto.UINT8),
        # presence of each column / row from the color grid C (binary uint8)
        helper.make_node("ReduceMax", ["C"], ["colpU"], axes=[2], keepdims=1),
        helper.make_node("ReduceMax", ["C"], ["rowpU"], axes=[3], keepdims=1),
        helper.make_node("Min", ["colpU", "oneU"], ["colBinU"]),
        helper.make_node("Min", ["rowpU", "oneU"], ["rowBinU"]),
        helper.make_node("Cast", ["colBinU"], ["colBinF"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["rowBinU"], ["rowBinF"], to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", ["colBinF"], ["W"],
                         axes=[0, 1, 2, 3], keepdims=1),
        helper.make_node("ReduceSum", ["rowBinF"], ["H"],
                         axes=[0, 1, 2, 3], keepdims=1),
        # halfW + parity
        helper.make_node("Mul", ["W", "half"], ["Wh"]),
        helper.make_node("Floor", ["Wh"], ["halfW"]),
        helper.make_node("Mul", ["halfW", "two"], ["halfW2"]),
        helper.make_node("Sub", ["W", "halfW2"], ["parityW"]),
        # masks (bool)
        helper.make_node("Mul", ["cols", "two"], ["cols2"]),
        helper.make_node("Less", ["cols2", "W"], ["Hmask"]),
        helper.make_node("Mul", ["rows", "two"], ["rows2"]),
        helper.make_node("Less", ["rows2", "H"], ["Vmask"]),
        # shift indices idxc = clip(cols+halfW,0,29) -> int64 -> (30,)
        helper.make_node("Add", ["cols", "halfW"], ["shifted"]),
        helper.make_node("Clip", ["shifted", "zero", "c29"], ["clipped"]),
        helper.make_node("Cast", ["clipped"], ["idxc"], to=TensorProto.INT64),
        helper.make_node("Squeeze", ["idxc"], ["idxc1"], axes=[0, 1, 2]),
        helper.make_node("Gather", ["C", "idxc1"], ["Cg"], axis=3),
        # left-half match test: a cell is "ok" if outside left half OR colors match
        helper.make_node("Equal", ["C", "Cg"], ["same"]),
        helper.make_node("Not", ["Hmask"], ["notH"]),
        helper.make_node("Or", ["same", "notH"], ["okmask"]),
        helper.make_node("Cast", ["okmask"], ["okU"], to=TensorProto.UINT8),
        helper.make_node("ReduceMin", ["okU"], ["omin"],
                         axes=[0, 1, 2, 3], keepdims=1),
        # hsB = (all left-half cells ok) AND (parityW==0)
        helper.make_node("Equal", ["omin", "zu8"], ["anymiss"]),
        helper.make_node("Not", ["anymiss"], ["allok"]),
        helper.make_node("Equal", ["parityW", "zero"], ["par0"]),
        helper.make_node("And", ["allok", "par0"], ["hsB"]),
        # keepB = (hsB & Hmask) | (~hsB & Vmask)
        helper.make_node("Not", ["hsB"], ["nhsB"]),
        helper.make_node("And", ["hsB", "Hmask"], ["kHsel"]),
        helper.make_node("And", ["nhsB", "Vmask"], ["kVsel"]),
        helper.make_node("Or", ["kHsel", "kVsel"], ["keepB"]),
        # output = keepB ? input : 0   (FREE output tensor)
        helper.make_node("Where", ["keepB", "input", "zero"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t188_dedup_tile",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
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
