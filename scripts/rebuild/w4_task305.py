#!/usr/bin/env python3
"""Task 305 minimal rebuild: diagonal-stripe pattern completion.

Rule (verified 266/266 in numpy): every 16x16 grid is anti-diagonal constant,
output[r,c] = ((r+c) mod P) + 1, where P = number of distinct nonzero colors
present in the input (the present colors are always exactly {1..P}, i.e.
P = max color). The input is the same pattern with random cells zeroed; the
output fills the holes.

Graph (opset 12):
  presence = ReduceMax(input, axes=[2,3])      (1,10,1,1) f32  channel present?
  s        = ReduceSum(presence, axes=[1])     (1,1,1,1)  f32  = P+1 (chan 0 always present)
  P        = Cast(s - 1 ... ) we instead Sub 1 then Cast to int32  scalar P
  m        = Mod(Kdiag, P)                      (16,16) int32   (r+c) mod P
  mp       = Pad(m, sentinel=-2)                (30,30) int32
  output   = Equal(mp, chan_table)             (1,10,30,30) bool (FREE output)
chan_table[ch] = ch-1, so channel ch fires where m == ch-1 i.e. color = m+1 = ch.
Channel 0 compares to -1 (never), pad region is -2 (never) -> pad all <=0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task305.onnx"
TASK = 305


def build():
    Kdiag = np.add.outer(np.arange(16), np.arange(16)).astype(np.int8)  # (16,16)
    chan = np.array([-1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                    np.int8).reshape(1, 10, 1, 1)
    init = [
        numpy_helper.from_array(Kdiag, "Kdiag"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one_f"),
        numpy_helper.from_array(chan, "chan"),
        numpy_helper.from_array(
            np.array([0, 0, 30 - 16, 30 - 16], np.int64), "pads"),
        numpy_helper.from_array(np.array(-2, np.int8), "sent"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["presence"],
                         axes=[0, 2, 3], keepdims=0),  # (10,)
        helper.make_node("ReduceSum", ["presence"], ["s"],
                         axes=[0], keepdims=0),  # scalar = P+1
        helper.make_node("Sub", ["s", "one_f"], ["Pf"]),  # P (float) scalar
        helper.make_node("Cast", ["Pf"], ["P"], to=TensorProto.INT8),  # scalar
        helper.make_node("Mod", ["Kdiag", "P"], ["m"]),   # (16,16) int32
        helper.make_node("Pad", ["m", "pads", "sent"], ["mp"]),  # (30,30) int32
        helper.make_node("Equal", ["mp", "chan"], ["output"]),  # (1,10,30,30) bool FREE
    ]
    graph = helper.make_graph(
        nodes, "t305_diag",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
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
