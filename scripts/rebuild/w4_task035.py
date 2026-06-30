#!/usr/bin/env python3
"""Task 035 minimal rebuild: marker-to-rect-edge projection ("shadows").

Rule (verified 266/266 in numpy): the grid has a solid rectangle of color 8
(color 8 is the rectangle in all 266 examples; the hidden test is drawn from the
same distribution). Single colored marker cells sit in the border, each aligned
with a row or column of the rectangle. Every marker projects (along its
row/column, across the gap) onto the rectangle's edge cell nearest to it,
overwriting that edge cell's 8. At most one marker per rectangle line per side;
corners never receive two projections (verified across all 266 examples), so a
directional sum is exact. On rect-color-8 in-distribution grids this matches the
reference public model exactly (1675/1675 sampled).

Scalar-map tensor form (all examples 10x10, harness zero-pads to 30x30):
  G  = Conv(input, colorvec) -> (1,1,30,30) integer color map, Slice to 10x10.
  R  = (G==8) rectangle mask;  M = marker colors (G with 0 and 8 removed).
  Stack [R, M] on the channel axis and take one cumulative MatMul per direction
  with a strict-triangular 10x10 matrix U (U[i,j]=1 iff i<j) or its transpose:
     Ut@P / U@P / P@U / P@Ut  -> rect-presence-before & marker-sum-before
     strictly above / below / left / right.
  Leading edge per direction = R AND (rect-presence-before == 0). The marker sum
  at a leading-edge cell equals exactly that marker's colour. add = sum of the
  four (edge * marker-sum-before); Gout = G where no write else add.
  Pad Gout to 30x30 with sentinel -1, one-hot via Equal against 0..9 -> output
  (the Equal result is the free graph output tensor).

All interior tensors are float16/bool to keep intermediate memory small.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task035.onnx"
TASK = 35
N = 10
F16 = TensorProto.FLOAT16


def build():
    idx = np.arange(N)
    U = (idx[:, None] < idx[None, :]).astype(np.float16)   # strict upper
    Ut = U.T.copy()                                        # strict lower
    colorvec = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(colorvec, "cvec"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "s0"),
        numpy_helper.from_array(np.array([10, 10], np.int64), "s10"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([0], np.int64), "s0a"),
        numpy_helper.from_array(np.array([1], np.int64), "s1a"),
        numpy_helper.from_array(np.array([2], np.int64), "s2a"),
        numpy_helper.from_array(U, "U"),
        numpy_helper.from_array(Ut, "Ut"),
        numpy_helper.from_array(np.array(8.0, np.float16), "eight"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64),
                                "pads"),
        numpy_helper.from_array(np.array(-1.0, np.float16), "neg1"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # color-index map (fp32 Conv), crop to live 10x10, then go fp16
        helper.make_node("Conv", ["input", "cvec"], ["Gfull"]),
        helper.make_node("Slice", ["Gfull", "s0", "s10", "ax23"], ["Gf"]),
        helper.make_node("Cast", ["Gf"], ["G"], to=F16),

        # rectangle mask and marker-color map, stacked on channel axis as P
        helper.make_node("Equal", ["G", "eight"], ["Rb"]),
        helper.make_node("Cast", ["Rb"], ["R"], to=F16),
        helper.make_node("Where", ["Rb", "zero", "G"], ["M"]),  # marker colours
        helper.make_node("Concat", ["R", "M"], ["P"], axis=1),  # (1,2,10,10)

        # one cumulative matmul per direction; ch0=rect-before, ch1=marker-before
        helper.make_node("MatMul", ["Ut", "P"], ["cA"]),  # above
        helper.make_node("MatMul", ["U", "P"], ["cB"]),   # below
        helper.make_node("MatMul", ["P", "U"], ["cL"]),   # left
        helper.make_node("MatMul", ["P", "Ut"], ["cR"]),  # right
    ]

    # per direction: write = where(R AND rect-before==0, marker-before, 0)
    for cname, w in [("cA", "wA"), ("cB", "wB"), ("cL", "wL"), ("cR", "wR")]:
        nodes.append(helper.make_node(
            "Slice", [cname, "s0a", "s1a", "ax1"], [cname + "r"]))   # rect-bef
        nodes.append(helper.make_node(
            "Slice", [cname, "s1a", "s2a", "ax1"], [cname + "m"]))   # mark-bef
        nodes.append(helper.make_node("Equal", [cname + "r", "zero"],
                                      [cname + "0"]))
        nodes.append(helper.make_node("And", ["Rb", cname + "0"], [cname + "e"]))
        nodes.append(helper.make_node("Where", [cname + "e", cname + "m",
                                                "zero"], [w]))

    nodes += [
        helper.make_node("Add", ["wA", "wB"], ["wAB"]),
        helper.make_node("Add", ["wL", "wR"], ["wLR"]),
        helper.make_node("Add", ["wAB", "wLR"], ["add"]),
        helper.make_node("Equal", ["add", "zero"], ["nowrite"]),
        helper.make_node("Where", ["nowrite", "G", "add"], ["Gout"]),
        helper.make_node("Pad", ["Gout", "pads", "neg1"], ["Gpad"]),
        helper.make_node("Equal", ["Gpad", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t035_shadow",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
