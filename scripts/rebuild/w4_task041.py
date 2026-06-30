#!/usr/bin/env python3
"""Task 041 minimal rebuild: per-color horizontal fill-between.

Rule (verified 266/266 in numpy): for each colour c and each row r, fill every
cell between the leftmost and rightmost occurrence of c with c.  Per-colour
ranges are disjoint per row, so equivalently a cell takes the colour of its
NEAREST nonzero neighbour on the left iff that equals the NEAREST nonzero
neighbour on the right.

Channel-collapsed graph (all working tensors are (1,1,30,30)):
  cid = Conv(input, [-1000,1..9])      colour id; background -> -1000 (loses prefix-max)
  eL  = cid + 10*(x+1)                 position-dominant code, ascending  (nearest left = max)
  eR  = cid + 10*(30-x)                position-dominant code, descending (nearest right = max)
  lc  = prefix-max(eL) via MaxPool(1,30) left-pad   -> code of nearest-left nonzero
  rc  = suffix-max(eR) via MaxPool(1,30) right-pad  -> code of nearest-right nonzero
  match: colours equal  <=> (lc-rc) divisible by 10  (10*pos dominates, |colour diff|<10)
  fillcolour = lc%10 where matched and a left neighbour exists, else 0
  output = Equal(fillcolour, range(0..9))    one-hot (FREE output tensor)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task041.onnx"
TASK = 41
F = TensorProto.FLOAT16


def f16(a):
    return numpy_helper.from_array(a.astype(np.float16))


def build():
    col = np.arange(30)
    posL10 = (10 * (col + 1)).reshape(1, 1, 1, 30)
    posR10 = (10 * (30 - col)).reshape(1, 1, 1, 30)
    # cid: non-colour (inside-bg ch0=1, OR pad all-0) -> -1000 ; colour c -> c
    W = np.array([0] + [1000 + c for c in range(1, 10)], np.float32).reshape(1, 10, 1, 1)
    B = np.array([-1000], np.float32)
    rng = np.arange(10).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "B"),
        numpy_helper.from_array(posL10.astype(np.float16), "posL"),
        numpy_helper.from_array(posR10.astype(np.float16), "posR"),
        numpy_helper.from_array(np.array(10, np.float16), "ten"),
        numpy_helper.from_array(np.array(0, np.float16), "z"),
        numpy_helper.from_array(np.array(1, np.float16), "one"),
        numpy_helper.from_array(rng.astype(np.float16), "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "W"], ["cid32"], kernel_shape=[1, 1]),
        helper.make_node("Cast", ["cid32"], ["cid"], to=F),
        helper.make_node("Add", ["cid", "posL"], ["eL"]),
        helper.make_node("Add", ["cid", "posR"], ["eR"]),
        helper.make_node("MaxPool", ["eL"], ["lc"],
                         kernel_shape=[1, 30], pads=[0, 29, 0, 0]),
        helper.make_node("MaxPool", ["eR"], ["rc"],
                         kernel_shape=[1, 30], pads=[0, 0, 0, 29]),
        helper.make_node("Sub", ["lc", "rc"], ["d"]),
        helper.make_node("Mod", ["d", "ten"], ["dm"], fmod=1),
        helper.make_node("Equal", ["dm", "z"], ["ceq"]),
        helper.make_node("Greater", ["lc", "z"], ["has"]),
        helper.make_node("And", ["ceq", "has"], ["fm"]),
        helper.make_node("Mod", ["lc", "ten"], ["lcol"], fmod=1),
        # base colour for non-filled cells: inside-bg (cid<-500) -> 0 (channel 0),
        # pad (cid==0) -> -1 (no channel fires)
        helper.make_node("Less", ["cid32", "neg"], ["bg"]),
        helper.make_node("Cast", ["bg"], ["bgf"], to=F),
        helper.make_node("Sub", ["bgf", "one"], ["base"]),
        helper.make_node("Where", ["fm", "lcol", "base"], ["fc"]),
        helper.make_node("Equal", ["fc", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t041_fill",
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
    if mem is None:
        print(f"wrong={wrong} mem=None (unmeasurable)")
    else:
        print(f"wrong={wrong} mem={mem} params={params} cost={mem+params} "
              f"points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
