#!/usr/bin/env python3
"""Task 295 minimal rebuild: staircase triangle from a 1-row bar.

Rule (verified 268/268 in numpy): input is a single row of width W with the
first `cnt` cells one color k (rest background). Output is an H x W grid,
H = W // 2; row r is color k in the first (cnt + r) cells (clipped to W),
background elsewhere. I.e. cell (r,c) is colored iff (c - r < cnt) and r < H
and c < W.

Recover from the one-hot input (1,10,30,30):
  chan_sum = ReduceSum(input, axes=[0,2,3])       (10,) f32  per-channel count
  W        = ReduceSum(chan_sum)                   ()         in-grid cells (1 row)
  cnt      = ReduceSum(chan_sum * mask1to9)        ()         colored cells
  color    = ReduceMax((chan_sum>0) * cidx)        ()         the single color k
  H        = Floor(W * 0.5)                         ()
Masks over constant index grids D=c-r, Rg=r, Cg=c (30x30 f32):
  colored  = (D<cnt) & (Rg<H) & (Cg<W)
  ingrid   = (Rg<H) & (Cg<W)
  M(uint8) = where(colored, color, where(ingrid, 0, 255))
  output   = Equal(M, range[0..9])                 (1,10,30,30) bool (FREE)
Channel 0 fires on in-grid background (M==0); channel k on triangle (M==k);
outside grid M==255 matches nothing -> all channels off (matches benchmark).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task295.onnx"
TASK = 295

Rg = np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1)   # r
Cg = np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30)   # c


def build():
    init = [
        numpy_helper.from_array(
            np.array([0] + [1] * 9, np.float32), "mask1to9"),
        numpy_helper.from_array(np.arange(10, dtype=np.float32), "cidx"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(0.0, np.float32), "W0"),
        numpy_helper.from_array(Rg, "Rg"),
        numpy_helper.from_array(Cg, "Cg"),
        numpy_helper.from_array(np.array(0, np.uint8), "bg0"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["chan_sum"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("ReduceSum", ["chan_sum"], ["W"], keepdims=0),
        helper.make_node("Mul", ["chan_sum", "mask1to9"], ["csm"]),
        helper.make_node("ReduceSum", ["csm"], ["cnt"], keepdims=0),
        helper.make_node("Greater", ["chan_sum", "W0"], ["pres"]),
        helper.make_node("Cast", ["pres"], ["presf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["presf", "cidx"], ["colv"]),
        helper.make_node("ReduceMax", ["colv"], ["colf"], keepdims=0),
        helper.make_node("Cast", ["colf"], ["color"], to=TensorProto.UINT8),
        helper.make_node("Mul", ["W", "half"], ["Wh"]),
        helper.make_node("Floor", ["Wh"], ["H"]),
        # lim[r] = cnt + r ; colored iff c < lim and within grid
        helper.make_node("Add", ["Rg", "cnt"], ["lim"]),          # (1,1,30,1)
        helper.make_node("Less", ["Cg", "lim"], ["condD"]),       # (1,1,30,30)
        helper.make_node("Less", ["Rg", "H"], ["condR"]),         # (1,1,30,1)
        helper.make_node("Less", ["Cg", "W"], ["condC"]),         # (1,1,1,30)
        helper.make_node("And", ["condR", "condC"], ["ingrid"]),  # (1,1,30,30)
        # inside grid: triangle(condD)->color else bg 0 ; outside grid->255
        helper.make_node("Where", ["condD", "color", "bg0"], ["tri"]),
        helper.make_node("Where", ["ingrid", "tri", "sent"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t295_staircase",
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
